"""Phase 1 (API Server side): V9-Lazy Sidecar offloading for Qwen4 / Qwen3.5-VL on vLLM v0.34.0.

100% monkey-patched from `vllm_ascend/patch/platform/patch_mm_opt/` — zero edits to `vllm` source!

Flow:
  1. `MediaConnector.fetch_image_async`:
     - HTTP/HTTPS/file URL -> ZMQ PUSH URL to multi-process Sidecar (~0.05ms), return lightweight
       1x1 placeholder MediaWithBytes(placeholder_pil, save_path_bytes) immediately.
     - Base64 data URL -> offload pybase64.b64decode to ThreadPoolExecutor, ZMQ PUSH raw_bytes to
       Sidecar, return placeholder MediaWithBytes immediately.
  2. `Qwen4Renderer.render_messages_async` runs `_apply_chat_template_async` (10k text tokenization)
     CONCURRENTLY while the 24-30 Sidecar processes download, decode, and write flat uint8 `.pv.npy`
     files to `/dev/shm` across idle CPU cores!
  3. `AscendQwen3_5VLProcessor._apply_hf_processor_main`:
     - Waits on Sidecar ZMQ `wait_for_results` (typically ~0ms wait because Sidecar already finished
       during 10k tokenization!), reads `(grid_thw, image_hw, npy_path)`.
     - Emits tiny 1-byte `pixel_values` + `image_grid_thw` + `image_hw` + `sidecar_path_bytes`
       (2.7 KB/req instead of 12.6 MB/req -> 4,600x IPC payload reduction!).
  4. `AscendQwen3_5VLProcessor._get_mm_fields_config`:
     - Registers `sidecar_path_bytes` + `image_hw` (`keep_on_cpu=True`) + 1-byte `pixel_values`.
  5. Worker-side `phase2.py` resolves `sidecar_path_bytes` from `/dev/shm` in parallel right before
     `model.embed_multimodal(...)` — 100% bit-for-bit identical to stock `AscendQwen2VLImageProcessor`!
"""
from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from PIL import Image
from transformers.image_processing_utils import BatchFeature

from . import env_sidecar
from .phase4 import ensure_cleanup_thread
from .sidecar.client import get_sidecar_client

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("patch_mm_opt.phase1")
except Exception:
    logger = logging.getLogger("patch_mm_opt.phase1")

_PATCHED = False

_b64_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="sidecar_b64")
atexit.register(_b64_executor.shutdown, wait=False)


def _make_save_path() -> str:
    return os.path.join(
        env_sidecar._HTTP_TEMP_DIR,
        f"{os.getpid()}_{time.time_ns()}_{secrets.randbelow(1000000):06d}",
    )


def _tag_sidecar_attrs(
    wrapper: Any,
    inner: Any,
    save_path: str,
    image_url: str,
    image_mode: str | None,
) -> None:
    now = time.perf_counter()
    for obj in (wrapper, inner):
        if obj is None:
            continue
        try:
            setattr(obj, "_sidecar_save_path", save_path)
            setattr(obj, "_sidecar_url", image_url)
            setattr(obj, "_sidecar_image_mode", image_mode)
            setattr(obj, "_sidecar_submit_ts", now)
        except Exception:
            pass
        info = getattr(obj, "info", None)
        if isinstance(info, dict):
            info["_sidecar_save_path"] = save_path
            info["_sidecar_url"] = image_url
            info["_sidecar_image_mode"] = image_mode


def _extract_sidecar_attr(item: Any, attr: str) -> Any:
    val = getattr(item, attr, None)
    if val is not None:
        return val
    info = getattr(item, "info", None)
    if isinstance(info, dict) and attr in info:
        return info[attr]
    inner = getattr(item, "media", None)
    if inner is not None:
        val = getattr(inner, attr, None)
        if val is not None:
            return val
        inner_info = getattr(inner, "info", None)
        if isinstance(inner_info, dict) and attr in inner_info:
            return inner_info[attr]
    return None


def _decode_b64_payload(image_url: str) -> bytes:
    import pybase64

    _, sep, data = image_url[5:].partition(",")
    if not sep:
        raise ValueError(f"Invalid data URL: missing ',' separator")
    return pybase64.b64decode(data, validate=True)


def _encode_path_bytes(paths: list[str], width: int = env_sidecar._PATH_BYTES_WIDTH) -> torch.Tensor:
    buf = torch.zeros((len(paths), width), dtype=torch.uint8)
    for i, p in enumerate(paths):
        b = p.encode("utf-8")
        if len(b) > width:
            raise ValueError(f"Sidecar npy path length {len(b)} exceeds width {width}: {p}")
        buf[i, : len(b)] = torch.frombuffer(bytearray(b), dtype=torch.uint8)
    return buf


def _read_meta_fallback(save_path: str, timeout_s: float) -> dict[str, Any] | None:
    meta_path = f"{save_path}.pv.meta.json"
    npy_path = f"{save_path}.pv.npy"
    deadline = time.perf_counter() + timeout_s
    interval = max(0.001, env_sidecar._V9_LAZY_POLL_INTERVAL_MS / 1000.0)
    while True:
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if "grid_thw" in meta and "image_hw" in meta:
                    return {
                        "ok": True,
                        "save_path": save_path,
                        "npy_path": npy_path,
                        "grid_thw": meta["grid_thw"],
                        "image_hw": meta["image_hw"],
                    }
            except Exception:
                pass
        if time.perf_counter() >= deadline:
            return None
        time.sleep(interval)


def _can_use_raw_uint8_path(proc_self: Any, hf_kwargs: dict[str, Any]) -> bool:
    """Mirror AscendQwen2VLImageProcessor._preprocess eligibility checks."""
    try:
        model_cfg = getattr(proc_self.info.ctx, "model_config", None)
        mm_cfg = getattr(model_cfg, "multimodal_config", None) if model_cfg is not None else None
        if mm_cfg is not None and not bool(getattr(mm_cfg, "mm_device_do_normalize", True)):
            return False
    except Exception:
        pass

    # Check if caller explicitly overrode size/resize/resample incompatibly
    img_kw = hf_kwargs.get("images_kwargs") if isinstance(hf_kwargs, dict) else None
    check_dict = dict(hf_kwargs) if isinstance(hf_kwargs, dict) else {}
    if isinstance(img_kw, dict):
        check_dict.update(img_kw)
    if check_dict.get("do_resize") is False:
        return False
    if any(k in check_dict for k in ("size", "min_pixels", "max_pixels", "resample")):
        return False
    return True


def apply_phase1_patch() -> None:
    """Install API-server sidecar hooks (idempotent, zero vllm source edits)."""
    global _PATCHED
    if _PATCHED:
        return

    from vllm.multimodal.media.base import MediaWithBytes
    from vllm.multimodal.media.connector import MediaConnector

    _orig_fetch_image_async = MediaConnector.fetch_image_async

    async def _sidecar_fetch_image_async(
        self,
        image_url: str,
        *,
        image_mode: str | None = "RGB",
    ):
        client = get_sidecar_client()
        if client is None or not client.is_alive() or not env_sidecar._V9_IS_LAZY:
            return await _orig_fetch_image_async(self, image_url, image_mode=image_mode)

        ensure_cleanup_thread()

        is_http = isinstance(image_url, str) and (
            image_url.startswith("http://") or image_url.startswith("https://")
        )
        is_data = isinstance(image_url, str) and image_url.startswith("data:")

        if not (is_http or is_data):
            return await _orig_fetch_image_async(self, image_url, image_mode=image_mode)

        save_path = _make_save_path()
        pushed = False

        if is_http:
            from . import http_pipeline as _hp

            if _hp.is_enabled() and image_url.startswith("http://"):
                if image_mode in (None, "RGB"):
                    claimed = _hp.claim_prefetched(image_url)
                    if claimed is not None:
                        save_path = claimed
                        pushed = True
                if not pushed:
                    pushed = _hp.enqueue_http_image(
                        url=image_url,
                        image_mode=image_mode,
                        save_path=save_path,
                    )
            if not pushed:
                pushed = client.submit_v9_background(
                    url=image_url,
                    image_mode=image_mode,
                    save_path=save_path,
                )
        elif is_data:
            try:
                loop = asyncio.get_running_loop()
                raw_bytes = await loop.run_in_executor(_b64_executor, _decode_b64_payload, image_url)
                pushed = client.submit_v9_background(
                    raw_bytes=raw_bytes,
                    image_mode=image_mode,
                    save_path=save_path,
                )
            except Exception as e:
                logger.warning("[patch_mm_opt.phase1] base64 offload failed, fallback: %s", e)
                return await _orig_fetch_image_async(self, image_url, image_mode=image_mode)

        if not pushed:
            return await _orig_fetch_image_async(self, image_url, image_mode=image_mode)

        # Lightweight 1x1 placeholder PIL image; unique save_path bytes as original_bytes
        # guarantees unique mm_hash per request (zero stale SHM path reuse across requests).
        mode = image_mode if isinstance(image_mode, str) and image_mode else "RGB"
        placeholder = Image.new(mode, (1, 1))
        wrapped = MediaWithBytes(placeholder, save_path.encode("utf-8"))
        _tag_sidecar_attrs(wrapped, placeholder, save_path, image_url, image_mode)
        return wrapped

    if getattr(MediaConnector.fetch_image_async, "__name__", "") != "_sidecar_fetch_image_async":
        MediaConnector.fetch_image_async = _sidecar_fetch_image_async  # type: ignore[assignment]
        logger.info("[patch_mm_opt.phase1] MediaConnector.fetch_image_async patched (V9-Lazy Sidecar)")

    # Install lazy processor hook on BaseRenderer._process_multimodal to avoid importing
    # vllm_ascend.models.* during early platform plugin initialization (prevents circular
    # imports and premature torch_npu initialization before worker fork).
    from vllm.renderers.base import BaseRenderer

    _orig_renderer_process_mm = BaseRenderer._process_multimodal

    def _ensure_processor_class_patched(proc_cls) -> None:
        if getattr(proc_cls._apply_hf_processor_main, "__name__", "") == "_sidecar_apply_hf_processor_main":
            return
        if proc_cls.__name__ != "AscendQwen3_5VLProcessor":
            return

        from vllm.multimodal.inputs import MultiModalFieldConfig

        _orig_apply_hf_main = proc_cls._apply_hf_processor_main
        _orig_get_mm_fields_config = proc_cls._get_mm_fields_config

        def _sidecar_apply_hf_processor_main(self, mm_items, hf_kwargs):
            client = get_sidecar_client()
            if (
                client is None
                or not client.is_alive()
                or not env_sidecar._V9_IS_LAZY
                or "image" not in mm_items
                or len(mm_items) != 1  # Keep mixed video+image on stock path
                or not _can_use_raw_uint8_path(self, hf_kwargs)
            ):
                return _orig_apply_hf_main(self, mm_items, hf_kwargs)

            img_items = mm_items["image"]
            n = len(img_items)
            if n == 0:
                return _orig_apply_hf_main(self, mm_items, hf_kwargs)

            save_paths: list[str] = []
            for i in range(n):
                item = img_items[i]
                sp = _extract_sidecar_attr(item, "_sidecar_save_path")
                if not isinstance(sp, str):
                    # Not produced by sidecar (e.g. dummy profiling image) -> stock path!
                    return _orig_apply_hf_main(self, mm_items, hf_kwargs)
                save_paths.append(sp)

            t_wait0 = time.perf_counter()
            timeout_s = env_sidecar._V9_ZMQ_TIMEOUT_MS / 1000.0
            from . import http_pipeline as _hp

            if _hp.has_pending(save_paths):
                results = _hp.wait_for_results(save_paths, timeout_s=timeout_s)
                missing_sps = [sp for sp in save_paths if sp not in results]
                if missing_sps:
                    results.update(client.wait_for_results(missing_sps, timeout_s=timeout_s))
            else:
                results = client.wait_for_results(save_paths, timeout_s=timeout_s)

            # Disk .pv.meta.json fallback for any path missing from ZMQ reply
            for sp in save_paths:
                if sp not in results:
                    fb = _read_meta_fallback(sp, env_sidecar._V9_LAZY_POLL_TIMEOUT_MS / 1000.0)
                    if fb is not None:
                        results[sp] = fb

            grids: list[list[int]] = []
            hws: list[list[int]] = []
            npy_paths: list[str] = []
            all_ok = True
            for sp in save_paths:
                r = results.get(sp)
                if r is None or not r.get("ok"):
                    logger.warning(
                        "[patch_mm_opt.phase1] Sidecar miss/error for %s: %s",
                        sp,
                        r,
                    )
                    all_ok = False
                    break
                grids.append(r["grid_thw"])
                hws.append(r["image_hw"])
                npy_paths.append(r["npy_path"])

            if not all_ok:
                return _fallback_refetch_and_process(self, img_items, hf_kwargs, _orig_apply_hf_main)

            t_wait1 = time.perf_counter()
            if env_sidecar._PERF_LOG or env_sidecar._DEBUG or not getattr(proc_cls, "_sidecar_p1_logged", False):
                proc_cls._sidecar_p1_logged = True
                logger.info(
                    "[patch_mm_opt.phase1] HIT n=%d sidecar_wait=%.2fms grids[0]=%s hw[0]=%s",
                    n,
                    (t_wait1 - t_wait0) * 1000.0,
                    grids[0],
                    hws[0],
                )

            return BatchFeature(
                data={
                    "pixel_values": torch.zeros(n, dtype=torch.uint8),
                    "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                    "image_hw": torch.tensor(hws, dtype=torch.long),
                    "sidecar_path_bytes": _encode_path_bytes(npy_paths),
                }
            )

        def _sidecar_get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
            if "sidecar_path_bytes" not in hf_inputs:
                return _orig_get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs)
            config = dict(
                super(proc_cls, self)._get_mm_fields_config(
                    hf_inputs, hf_processor_mm_kwargs
                )
            )
            n = int(hf_inputs["image_hw"].shape[0])
            config["pixel_values"] = MultiModalFieldConfig.flat_from_sizes(
                "image", torch.ones(n, dtype=torch.long)
            )
            config["image_hw"] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
            config["sidecar_path_bytes"] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
            return config

        proc_cls._apply_hf_processor_main = _sidecar_apply_hf_processor_main
        proc_cls._get_mm_fields_config = _sidecar_get_mm_fields_config
        logger.info("[patch_mm_opt.phase1] %s patched lazily (zero-copy SHM handoff)", proc_cls.__name__)

    def _sidecar_renderer_process_multimodal(
        self,
        prompt,
        mm_data,
        mm_uuids,
        mm_processor_kwargs,
        media_io_kwargs=None,
        *,
        skip_mm_cache: bool = False,
    ):
        mm_processor = self.get_mm_processor()
        _ensure_processor_class_patched(type(mm_processor))
        return _orig_renderer_process_mm(
            self,
            prompt,
            mm_data,
            mm_uuids,
            mm_processor_kwargs,
            media_io_kwargs=media_io_kwargs,
            skip_mm_cache=skip_mm_cache,
        )

    if getattr(BaseRenderer._process_multimodal, "__name__", "") != "_sidecar_renderer_process_multimodal":
        BaseRenderer._process_multimodal = _sidecar_renderer_process_multimodal  # type: ignore[assignment]
        logger.info("[patch_mm_opt.phase1] BaseRenderer._process_multimodal patched (lazy processor hook)")

    _PATCHED = True


def _fallback_refetch_and_process(proc_self, img_items, hf_kwargs, orig_fn):
    """If Sidecar ever misses/errors on an image, fetch synchronously and run stock processor."""
    from vllm.multimodal.media.connector import MediaConnector

    connector = MediaConnector()
    real_imgs = []
    for i in range(len(img_items)):
        item = img_items[i]
        url = _extract_sidecar_attr(item, "_sidecar_url")
        mode = _extract_sidecar_attr(item, "_sidecar_image_mode") or "RGB"
        if not isinstance(url, str):
            real_imgs.append(item)
        else:
            fetched = connector.fetch_image(url, image_mode=mode)
            real_imgs.append(fetched)
    rebuilt_items = proc_self.info.parse_mm_data({"image": real_imgs}, validate=False)
    return orig_fn(proc_self, rebuilt_items, hf_kwargs)
