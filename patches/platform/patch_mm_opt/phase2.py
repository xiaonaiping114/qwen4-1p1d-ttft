"""Phase 2 (Worker side): V2 EncoderRunner zero-copy /dev/shm .pv.npy loader (with DP-selective loading!).

100% monkey-patched from `vllm_ascend/patch/platform/patch_mm_opt/phase2.py` — zero edits to `vllm` source!

Intercepts `vllm.v1.worker.gpu.mm.encoder_runner.EncoderRunner.execute_mm_encoder`:
  - If `mm_kwargs` items carry `sidecar_path_bytes`, loads flat uint8 `.pv.npy` files from
    `/dev/shm` in parallel across a worker ThreadPoolExecutor, replaces `pixel_values` with
    the real uint8 tensor, removes `sidecar_path_bytes`, and delegates to the original
    `EncoderRunner.execute_mm_encoder`.
  - When `RSI_VIT_DP_SELECTIVE_LOAD=1` and `--mm-encoder-tp-mode data` (tp_size > 1),
    computes `get_load_balance_assignment(patches_per_image, tp_size)` (identical to
    `vision.py:442`) and ONLY reads the owned images (e.g. 4 of 16 per rank!) from `/dev/shm`,
    filling non-owned slots with zero-cost views into a single reusable uint8 buffer (~4x faster!).
"""
from __future__ import annotations
_W7_ACTIVE_LOADED_MAP = None

import atexit
import itertools
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import env_sidecar

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("patch_mm_opt.phase2")
except Exception:
    logger = logging.getLogger("patch_mm_opt.phase2")

_PATCHED = False
_DUMMY_ZERO_BUF: torch.Tensor | None = None

_load_executor = ThreadPoolExecutor(
    max_workers=max(1, env_sidecar._WORKER_LOAD_THREADS),
    thread_name_prefix="sidecar_shm_load",
)
atexit.register(_load_executor.shutdown, wait=False)


def _get_dummy_u8(nbytes: int) -> torch.Tensor:
    global _DUMMY_ZERO_BUF
    if _DUMMY_ZERO_BUF is None or _DUMMY_ZERO_BUF.numel() < nbytes:
        _DUMMY_ZERO_BUF = torch.zeros(max(nbytes, 3 * 512 * 512), dtype=torch.uint8)
    return _DUMMY_ZERO_BUF[:nbytes]


def _decode_path_tensor(t: torch.Tensor) -> str:
    raw = bytes(t.detach().cpu().numpy().reshape(-1).tolist())
    nul = raw.find(b"\x00")
    if nul >= 0:
        raw = raw[:nul]
    return raw.decode("utf-8")


def _load_npy_from_shm(path: str) -> torch.Tensor:
    """Load flat uint8 .pv.npy from /dev/shm with short safety wait & header-only fallback."""
    if not os.path.isfile(path):
        meta_path = path[:-len(".pv.npy")] + ".pv.meta.json" if path.endswith(".pv.npy") else ""
        if meta_path and os.path.isfile(meta_path):
            try:
                import json
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("header_only") or meta.get("skip_npy"):
                    url = meta.get("url", "")
                    mode = meta.get("image_mode", "RGB")
                    if url:
                        from .sidecar.worker import SidecarWorker
                        w = SidecarWorker(worker_id=-1, model_path=env_sidecar._MODEL_PATH)
                        raw = w._fetch_bytes(url)
                        arr_hwc, _, _ = w._decode_to_hwc_uint8(raw, mode)
                        flat_chw = np.ascontiguousarray(arr_hwc.transpose(2, 0, 1)).reshape(-1)
                        return torch.from_numpy(flat_chw)
            except Exception as e:
                logger.warning("[patch_mm_opt.phase2] header_only fallback decode failed for %s: %s", path, e)

        deadline = time.perf_counter() + (env_sidecar._WORKER_POLL_TIMEOUT_MS / 1000.0)
        while not os.path.isfile(path) and time.perf_counter() < deadline:
            time.sleep(0.00005)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"[patch_mm_opt.phase2] Sidecar .pv.npy missing: {path}")
    if path.endswith(".pv.raw"):
        try:
            import ctypes as _ct
            from . import http_pipeline as _hp
            _lib = _hp._get_cpp_lib()
            if _lib is not None and hasattr(_lib, "rsi_read_raw_file"):
                if not hasattr(_lib, "_w5_raw_sig"):
                    _lib.rsi_stat_file_size.argtypes = [_ct.c_char_p]
                    _lib.rsi_stat_file_size.restype = _ct.c_int64
                    _lib.rsi_read_raw_file.argtypes = [_ct.c_char_p, _ct.c_void_p, _ct.c_size_t]
                    _lib.rsi_read_raw_file.restype = _ct.c_int64
                    _lib._w5_raw_sig = True
                pb = path.encode("utf-8")
                sz = int(_lib.rsi_stat_file_size(pb))
                if sz > 0:
                    t = torch.empty(sz, dtype=torch.uint8)
                    nread = int(_lib.rsi_read_raw_file(pb, t.data_ptr(), sz))
                    if nread == sz:
                        return t
        except Exception:
            pass
        arr = np.fromfile(path, dtype=np.uint8)
        return torch.from_numpy(arr)
    arr = np.load(path, allow_pickle=False)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return torch.from_numpy(arr)


def _compute_dp_owned_image_indices(
    runner: Any, mm_kwargs, image_sidecar_positions: list[int]
) -> set[int] | None:
    """Return set of positions in `mm_kwargs` owned by this TP rank under `--mm-encoder-tp-mode data`."""
    if os.environ.get("RSI_VIT_DP_SELECTIVE_LOAD", "0") != "1" or len(image_sidecar_positions) <= 1:
        return None
    try:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.model_executor.models.vision import get_load_balance_assignment

        tp_size = get_tensor_model_parallel_world_size()
        if tp_size <= 1:
            return None

        # Detect data-parallel ViT mode directly from EncoderRunner/model (avoids unset get_current_vllm_config!)
        model = getattr(runner, "model", None)
        is_dp = bool(getattr(model, "use_data_parallel", False))
        if not is_dp:
            mcfg = getattr(runner, "model_config", None) or getattr(getattr(runner, "vllm_config", None), "model_config", None)
            if mcfg is None:
                try:
                    from vllm.config import get_current_vllm_config
                    mcfg = get_current_vllm_config().model_config
                except Exception:
                    mcfg = None
            mm_cfg = getattr(mcfg, "multimodal_config", None) if mcfg is not None else None
            tp_mode = (getattr(mcfg, "mm_encoder_tp_mode", None) if mcfg is not None else None) or (
                getattr(mm_cfg, "mm_encoder_tp_mode", None) if mm_cfg is not None else None
            )
            is_dp = tp_mode == "data"
        if not is_dp:
            return None

        # Only apply when ALL items in mm_kwargs are images with image_grid_thw
        if len(image_sidecar_positions) != len(mm_kwargs):
            return None
        patches_per_img = []
        for idx in image_sidecar_positions:
            _mod, item = mm_kwargs[idx]
            if _mod != "image" or "image_grid_thw" not in item:
                return None
            thw = item["image_grid_thw"].data
            patches_per_img.append(int(math.prod(thw.reshape(-1).tolist())))

        tp_rank = get_tensor_model_parallel_rank()
        img_to_tp, gpu_counts, _ = get_load_balance_assignment(patches_per_img, tp_size)
        cum_counts = [0, *itertools.accumulate(gpu_counts)]
        local_idxs = img_to_tp[cum_counts[tp_rank] : cum_counts[tp_rank + 1]]
        return {image_sidecar_positions[i] for i in local_idxs}
    except Exception:
        return None


def apply_phase2_patch() -> None:
    """Install V2 worker-side EncoderRunner patch (idempotent, zero vllm source edits)."""
    global _PATCHED
    if _PATCHED:
        return

    try:
        from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem
        from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    except ImportError as e:
        logger.warning("[patch_mm_opt.phase2] V2 EncoderRunner import failed: %s", e)
        return

    if getattr(EncoderRunner.execute_mm_encoder, "__name__", "") == "_sidecar_execute_mm_encoder":
        _PATCHED = True
        return

    _orig_execute_mm_encoder = EncoderRunner.execute_mm_encoder

    @torch.inference_mode()
    def _sidecar_execute_mm_encoder(self, mm_kwargs):
        sidecar_indices: list[tuple[int, str]] = []
        for idx, (_mod, item) in enumerate(mm_kwargs):
            if "sidecar_path_bytes" in item:
                path = _decode_path_tensor(item["sidecar_path_bytes"].data)
                sidecar_indices.append((idx, path))

        if not sidecar_indices:
            return _orig_execute_mm_encoder(self, mm_kwargs)

        t0 = time.perf_counter()
        owned_set = _compute_dp_owned_image_indices(self, mm_kwargs, [i for i, _ in sidecar_indices])
        if owned_set is not None:
            to_load = [(idx, p) for idx, p in sidecar_indices if idx in owned_set]
        else:
            to_load = sidecar_indices

        if len(to_load) == 0:
            loaded_map: dict[int, torch.Tensor] = {}
        elif len(to_load) == 1:
            loaded_map = {to_load[0][0]: _load_npy_from_shm(to_load[0][1])}
        else:
            paths = [p for _, p in to_load]
            loaded_tensors = list(_load_executor.map(_load_npy_from_shm, paths))
            loaded_map = {idx: t for (idx, _), t in zip(to_load, loaded_tensors)}

        _w7_zero_cat = (
            os.environ.get("RSI_W7_VIT_ZERO_CAT", "0") == "1"
            and owned_set is not None
            and len(sidecar_indices) == len(mm_kwargs)
            and len(sidecar_indices) > 1
            and all(mm_kwargs[i][0] == "image" for i, _ in sidecar_indices)
        )
        _empty_u8 = torch.empty(0, dtype=torch.uint8) if _w7_zero_cat else None
        resolved_mm_kwargs = list(mm_kwargs)
        for idx, _path in sidecar_indices:
            mod, item = resolved_mm_kwargs[idx]
            orig_pv = item["pixel_values"]
            if _w7_zero_cat:
                pv_tensor = _empty_u8
            elif idx in loaded_map:
                pv_tensor = loaded_map[idx]
            else:
                hw = item["image_hw"].data.reshape(-1).tolist()
                nbytes = 3 * int(hw[0]) * int(hw[1])
                pv_tensor = _get_dummy_u8(nbytes)
            new_dict = {k: v for k, v in item.items() if k != "sidecar_path_bytes"}
            new_dict["pixel_values"] = MultiModalFieldElem(
                data=pv_tensor,
                field=orig_pv.field,
            )
            resolved_mm_kwargs[idx] = (mod, MultiModalKwargsItem(new_dict))

        t1 = time.perf_counter()
        if env_sidecar._PERF_LOG or env_sidecar._DEBUG or not getattr(EncoderRunner, "_sidecar_p2_logged", False):
            EncoderRunner._sidecar_p2_logged = True
            logger.info(
                "[patch_mm_opt.phase2] HIT loaded %d/%d .pv.npy from /dev/shm in %.2fms (dp_selective=%s)",
                len(to_load),
                len(sidecar_indices),
                (t1 - t0) * 1000.0,
                owned_set is not None,
            )

        if _w7_zero_cat:
            global _W7_ACTIVE_LOADED_MAP
            _W7_ACTIVE_LOADED_MAP = (loaded_map, len(sidecar_indices))
            try:
                return _orig_execute_mm_encoder(self, resolved_mm_kwargs)
            finally:
                _W7_ACTIVE_LOADED_MAP = None
        return _orig_execute_mm_encoder(self, resolved_mm_kwargs)

    EncoderRunner.execute_mm_encoder = _sidecar_execute_mm_encoder
    _PATCHED = True
    try:
        from . import http_pipeline as _hp_warm
        _hp_warm._get_cpp_lib()
    except Exception:
        pass
    logger.info("[patch_mm_opt.phase2] V2 EncoderRunner.execute_mm_encoder patched (parallel DP-selective /dev/shm load + C++ prewarmed)")
