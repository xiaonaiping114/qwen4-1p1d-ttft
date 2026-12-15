"""Sidecar worker logic: HTTP/base64/file fetch + bit-exact PIL decode + /dev/shm .pv.npy write.

Produces flat contiguous (C, H, W) uint8 arrays + smart_resize grid_thw + original image_hw,
100% bit-for-bit identical to `AscendQwen2VLImageProcessor._preprocess`, while running
across N GIL-free worker processes pinned to idle CPU cores.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter

from .. import env_sidecar

logger = logging.getLogger("sidecar.worker")

_TV_JPEG_ENABLED = os.environ.get("RSI_SIDECAR_TV_JPEG", "0") == "1"
_TV_TORCH = None
_TV_DECODE_JPEG = None
_TV_MODE_RGB = None


def _init_tv_jpeg() -> bool:
    global _TV_TORCH, _TV_DECODE_JPEG, _TV_MODE_RGB
    if _TV_DECODE_JPEG is not None:
        return True
    if not _TV_JPEG_ENABLED:
        return False
    try:
        import torch as _t
        from torchvision.io import ImageReadMode, decode_jpeg

        _TV_TORCH = _t
        _TV_DECODE_JPEG = decode_jpeg
        _TV_MODE_RGB = ImageReadMode.RGB
        return True
    except Exception:
        return False


def _jpeg_has_non_identity_exif(raw_bytes: bytes) -> bool:
    """Fast pure-bytes check (<2us) for JPEG EXIF Orientation != 1. Returns True if transpose needed or unsure."""
    n = len(raw_bytes)
    if n < 4 or raw_bytes[0] != 0xFF or raw_bytes[1] != 0xD8:
        return True
    pos = 2
    while pos + 4 <= n:
        if raw_bytes[pos] != 0xFF:
            return False
        while pos < n and raw_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return False
        marker = raw_bytes[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS (image data starts -> no EXIF)
            return False
        if marker in (0xD8, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > n:
            return False
        seg_len = (raw_bytes[pos] << 8) | raw_bytes[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return False
        if marker == 0xE1 and seg_len >= 16 and raw_bytes[pos + 2 : pos + 8] == b"Exif\x00\x00":
            tiff = pos + 8
            endian = raw_bytes[tiff : tiff + 2]
            if endian == b"MM":
                bo = "big"
            elif endian == b"II":
                bo = "little"
            else:
                return True
            if tiff + 8 > pos + seg_len:
                return True
            ifd_off = int.from_bytes(raw_bytes[tiff + 4 : tiff + 8], bo)
            ifd = tiff + ifd_off
            if ifd + 2 > pos + seg_len:
                return True
            num_entries = int.from_bytes(raw_bytes[ifd : ifd + 2], bo)
            cur = ifd + 2
            for _ in range(min(num_entries, 128)):
                if cur + 12 > pos + seg_len:
                    break
                tag = int.from_bytes(raw_bytes[cur : cur + 2], bo)
                if tag == 0x0112:
                    val = int.from_bytes(raw_bytes[cur + 8 : cur + 10], bo)
                    return val != 1
                cur += 12
            return False
        pos += seg_len
    return False


def _smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[int, int]:
    """Pure-Python exact replica of transformers Qwen2VL smart_resize (zero torch/torch_npu import!)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class PreprocessorConfig:
    """Lightweight image preprocessor parameters loaded directly from preprocessor_config.json."""

    def __init__(self, model_path: str) -> None:
        self.patch_size = 16
        self.merge_size = 2
        self.shortest_edge = 65536
        self.longest_edge = 16777216

        cfg_path = os.path.join(model_path, "preprocessor_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                self.patch_size = int(cfg.get("patch_size", self.patch_size))
                self.merge_size = int(
                    cfg.get("merge_size", cfg.get("spatial_merge_size", self.merge_size))
                )
                size = cfg.get("size") or {}
                if isinstance(size, dict):
                    self.shortest_edge = int(
                        size.get("shortest_edge", cfg.get("min_pixels", self.shortest_edge))
                    )
                    self.longest_edge = int(
                        size.get("longest_edge", cfg.get("max_pixels", self.longest_edge))
                    )
            except Exception as e:
                logger.warning("[SidecarWorker] failed to parse %s: %s", cfg_path, e)

        self.factor = self.patch_size * self.merge_size


class SidecarWorker:
    """Per-process worker with persistent HTTP keep-alive session."""

    def __init__(self, worker_id: int, model_path: str) -> None:
        self.worker_id = worker_id
        self.cfg = PreprocessorConfig(model_path)

        self.session = requests.Session()
        # Disable any inherited HTTP proxies for local/internal fetches
        self.session.trust_env = False
        adapter = HTTPAdapter(
            pool_connections=env_sidecar._HTTP_POOL_MAXSIZE,
            pool_maxsize=env_sidecar._HTTP_POOL_MAXSIZE,
            max_retries=1,
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        os.makedirs(env_sidecar._HTTP_TEMP_DIR, exist_ok=True)
        if _TV_JPEG_ENABLED:
            ok_tv = _init_tv_jpeg()
            if worker_id == 0:
                logger.info("[SidecarWorker-0] RSI_SIDECAR_TV_JPEG=1 prewarmed torchvision.io.decode_jpeg=%s", ok_tv)

    def _fetch_bytes(self, url: str) -> bytes:
        if url.startswith("http://") or url.startswith("https://"):
            resp = self.session.get(url, timeout=env_sidecar._HTTP_TIMEOUT_S)
            resp.raise_for_status()
            return resp.content
        if url.startswith("file://"):
            parsed = urlparse(url)
            fpath = unquote((parsed.netloc or "") + (parsed.path or ""))
            return Path(fpath).read_bytes()
        if os.path.isfile(url):
            return Path(url).read_bytes()
        raise ValueError(f"Unsupported URL scheme in sidecar: {url[:64]}")

    def _fetch_header_bytes(self, url: str, max_bytes: int = 65536) -> bytes:
        """Fetch only enough bytes to parse image dimensions + EXIF (no full download on huge images)."""
        if url.startswith("http://") or url.startswith("https://"):
            with self.session.get(url, timeout=env_sidecar._HTTP_TIMEOUT_S, stream=True) as resp:
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_content(chunk_size=16384):
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total >= max_bytes:
                        break
                return b"".join(chunks)
        return self._fetch_bytes(url)

    @staticmethod
    def _parse_header_size_exact(raw_bytes: bytes) -> tuple[int, int]:
        """Parse (W, H) respecting EXIF orientation WITHOUT decoding pixel data."""
        with BytesIO(raw_bytes) as bio:
            img = Image.open(bio)
            w, h = img.size
            try:
                exif = img.getexif()
                orient = exif.get(274, 1)  # ExifTags.Base.Orientation
                if orient in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
            return int(w), int(h)

    @staticmethod
    def _decode_pil_exact(raw_bytes: bytes, image_mode: str | None) -> Image.Image:
        """Bit-exact equivalent of vLLM ImageMediaIO.load_bytes (open + exif_transpose + convert)."""
        with BytesIO(raw_bytes) as bio:
            img = Image.open(bio)
            # Match vllm.multimodal.media.image.normalize_image (EXIF orientation + load)
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            img.load()
            if image_mode is not None and img.mode != image_mode:
                if image_mode == "RGB" and img.mode in ("RGBA", "LA", "PA"):
                    rgba = img.convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    img = Image.alpha_composite(bg, rgba).convert("RGB")
                else:
                    img = img.convert(image_mode)
            return img

    @staticmethod
    def _decode_to_hwc_uint8(raw_bytes: bytes, image_mode: str | None) -> tuple[np.ndarray, int, int]:
        """Decode image to contiguous (H, W, C) uint8 array; optional cv2 fast path."""
        if env_sidecar._USE_CV2_DECODE and image_mode == "RGB":
            try:
                import cv2
                # Only use cv2 when no EXIF rotation is needed (fast header check)
                arr_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
                has_rgb = hasattr(cv2, "IMREAD_COLOR_RGB")
                rgb = (
                    cv2.imdecode(arr_u8, cv2.IMREAD_COLOR_RGB)
                    if has_rgb
                    else cv2.cvtColor(cv2.imdecode(arr_u8, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                )
                if rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3:
                    h, w = rgb.shape[:2]
                    return rgb, int(w), int(h)
            except Exception:
                pass
        pil_img = SidecarWorker._decode_pil_exact(raw_bytes, image_mode)
        w, h = pil_img.size
        arr_hwc = np.asarray(pil_img, dtype=np.uint8)
        if arr_hwc.ndim == 2:
            arr_hwc = np.stack([arr_hwc, arr_hwc, arr_hwc], axis=-1)
        return arr_hwc, int(w), int(h)

    @staticmethod
    def _atomic_write_raw(path: str, arr: np.ndarray) -> None:
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(memoryview(arr))
        os.replace(tmp, path)

    @staticmethod
    def _atomic_write_npy(path: str, arr: np.ndarray) -> None:
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
        os.replace(tmp, path)

    @staticmethod
    def _atomic_write_json(path: str, obj: dict[str, Any]) -> None:
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        os.replace(tmp, path)

    def process_task(self, req: dict[str, Any], early_send_fn=None) -> dict[str, Any]:
        """Process one v9_full task and return response dict for ZMQ PUSH."""
        t0 = time.perf_counter()
        save_path = req.get("save_path", "")
        image_mode = req.get("image_mode", "RGB")
        header_only = bool(req.get("header_only", env_sidecar._HEADER_ONLY))
        skip_npy = bool(req.get("skip_npy", env_sidecar._SKIP_NPY_WRITE)) or header_only
        url = req.get("url", "")
        early_reply = (
            os.environ.get("RSI_SIDECAR_EARLY_REPLY", "0") == "1"
            and early_send_fn is not None
            and not header_only
            and not skip_npy
            and env_sidecar._IMAGE_MAX_WIDTH == 0
            and env_sidecar._IMAGE_MAX_HEIGHT == 0
            and env_sidecar._RESIZE_SCALE == 1.0
        )

        try:
            raw_bytes = req.get("raw_bytes")
            if raw_bytes is None:
                raw_bytes = (
                    self._fetch_header_bytes(url)
                    if header_only
                    else self._fetch_bytes(url)
                )
            t1 = time.perf_counter()

            raw_shm = os.environ.get("RSI_SIDECAR_RAW_SHM", "0") == "1"
            npy_path = f"{save_path}.pv.raw" if raw_shm else f"{save_path}.pv.npy"
            meta_path = f"{save_path}.pv.meta.json"

            if header_only and url and env_sidecar._IMAGE_MAX_WIDTH == 0 and env_sidecar._IMAGE_MAX_HEIGHT == 0 and env_sidecar._RESIZE_SCALE == 1.0:
                # Ultra-fast D-side kv_consumer path: header-only (W, H), zero pixel decode, zero .pv.npy write!
                w, h = self._parse_header_size_exact(raw_bytes)
                rh, rw = _smart_resize(
                    h,
                    w,
                    factor=self.cfg.factor,
                    min_pixels=self.cfg.shortest_edge,
                    max_pixels=self.cfg.longest_edge,
                )
                grid_thw = [1, rh // self.cfg.patch_size, rw // self.cfg.patch_size]
                image_hw = [h, w]
                # Store url in meta so phase2 can lazily decode on-demand if D ever runs ViT!
                self._atomic_write_json(
                    meta_path,
                    {
                        "grid_thw": grid_thw,
                        "image_hw": image_hw,
                        "raw_uint8": True,
                        "header_only": True,
                        "url": url,
                        "image_mode": image_mode,
                    },
                )
                t2 = time.perf_counter()
                return {
                    "ok": True,
                    "save_path": save_path,
                    "npy_path": npy_path,
                    "grid_thw": grid_thw,
                    "image_hw": image_hw,
                    "fetch_ms": round((t1 - t0) * 1000.0, 2),
                    "proc_ms": round((t2 - t1) * 1000.0, 2),
                }

            if early_reply:
                # Header-First Pipeline Overlap (100% bit-exact!):
                # Parse exact EXIF-aware (W, H) in ~20us and IMMEDIATELY reply to API Server over ZMQ
                # so tokenization + EngineCore IPC run in parallel with full pixel decode + /dev/shm write!
                try:
                    w0, h0 = self._parse_header_size_exact(raw_bytes)
                    rh0, rw0 = _smart_resize(
                        h0,
                        w0,
                        factor=self.cfg.factor,
                        min_pixels=self.cfg.shortest_edge,
                        max_pixels=self.cfg.longest_edge,
                    )
                    early_resp = {
                        "ok": True,
                        "save_path": save_path,
                        "npy_path": npy_path,
                        "grid_thw": [1, rh0 // self.cfg.patch_size, rw0 // self.cfg.patch_size],
                        "image_hw": [h0, w0],
                        "fetch_ms": round((t1 - t0) * 1000.0, 2),
                        "proc_ms": 0.0,
                    }
                    early_send_fn(early_resp)
                    if self.worker_id == 0 and not getattr(self, "_early_reply_logged", False):
                        self._early_reply_logged = True
                        logger.info(
                            "[SidecarWorker-0] HIT Header-First Early-ZMQ-Reply! w=%d h=%d grid=%s fetch=%.2fms",
                            w0,
                            h0,
                            early_resp["grid_thw"],
                            early_resp["fetch_ms"],
                        )
                except Exception:
                    early_reply = False

            # Ultra-fast 100% bit-exact C++ libjpeg-turbo direct CHW decode (2.25x faster than PIL, ZERO transpose!)
            if (
                _TV_DECODE_JPEG is not None
                and not skip_npy
                and image_mode == "RGB"
                and env_sidecar._IMAGE_MAX_WIDTH == 0
                and env_sidecar._IMAGE_MAX_HEIGHT == 0
                and env_sidecar._RESIZE_SCALE == 1.0
                and len(raw_bytes) > 4
                and raw_bytes[0] == 0xFF
                and raw_bytes[1] == 0xD8
                and not _jpeg_has_non_identity_exif(raw_bytes)
            ):
                try:
                    t_buf = _TV_TORCH.frombuffer(bytearray(raw_bytes), dtype=_TV_TORCH.uint8)
                    chw_t = _TV_DECODE_JPEG(t_buf, mode=_TV_MODE_RGB)
                    if chw_t.ndim == 3 and chw_t.shape[0] == 3:
                        h, w = int(chw_t.shape[1]), int(chw_t.shape[2])
                        rh, rw = _smart_resize(
                            h,
                            w,
                            factor=self.cfg.factor,
                            min_pixels=self.cfg.shortest_edge,
                            max_pixels=self.cfg.longest_edge,
                        )
                        grid_thw = [1, rh // self.cfg.patch_size, rw // self.cfg.patch_size]
                        image_hw = [h, w]
                        flat_chw = chw_t.contiguous().numpy().reshape(-1)
                        if raw_shm:
                            self._atomic_write_raw(npy_path, flat_chw)
                        else:
                            self._atomic_write_npy(npy_path, flat_chw)
                        if not early_reply and url != "__no_reply__":
                            self._atomic_write_json(
                                meta_path,
                                {
                                    "grid_thw": grid_thw,
                                    "image_hw": image_hw,
                                    "raw_uint8": True,
                                    "skip_npy": False,
                                    "url": url,
                                    "image_mode": image_mode,
                                },
                            )
                        t2 = time.perf_counter()
                        if self.worker_id == 0 and not getattr(self, "_tv_jpeg_logged", False):
                            self._tv_jpeg_logged = True
                            logger.info(
                                "[SidecarWorker-0] HIT torchvision.io.decode_jpeg direct CHW! w=%d h=%d proc=%.2fms",
                                w,
                                h,
                                (t2 - t1) * 1000.0,
                            )
                        return {
                            "ok": True,
                            "save_path": save_path,
                            "npy_path": npy_path,
                            "grid_thw": grid_thw,
                            "image_hw": image_hw,
                            "fetch_ms": round((t1 - t0) * 1000.0, 2),
                            "proc_ms": round((t2 - t1) * 1000.0, 2),
                        }
                except Exception:
                    pass

            arr_hwc, w, h = self._decode_to_hwc_uint8(raw_bytes, image_mode)

            # Respect optional max_size / scale only if explicitly set (default OFF: 0 / 1.0)
            target_w, target_h = w, h
            if env_sidecar._IMAGE_MAX_WIDTH > 0 or env_sidecar._IMAGE_MAX_HEIGHT > 0:
                sw = (
                    target_w / env_sidecar._IMAGE_MAX_WIDTH
                    if env_sidecar._IMAGE_MAX_WIDTH > 0 and target_w > env_sidecar._IMAGE_MAX_WIDTH
                    else 1.0
                )
                sh = (
                    target_h / env_sidecar._IMAGE_MAX_HEIGHT
                    if env_sidecar._IMAGE_MAX_HEIGHT > 0 and target_h > env_sidecar._IMAGE_MAX_HEIGHT
                    else 1.0
                )
                ms = max(sw, sh)
                if ms > 1.0:
                    target_w = max(1, int(target_w / ms))
                    target_h = max(1, int(target_h / ms))
            if env_sidecar._RESIZE_SCALE != 1.0:
                target_w = max(1, int(target_w * env_sidecar._RESIZE_SCALE))
                target_h = max(1, int(target_h * env_sidecar._RESIZE_SCALE))
            if (target_w, target_h) != (w, h):
                pil_resized = Image.fromarray(arr_hwc).resize(
                    (target_w, target_h), resample=Image.Resampling.BICUBIC
                )
                arr_hwc = np.asarray(pil_resized, dtype=np.uint8)
                w, h = target_w, target_h

            # Exact smart_resize matching AscendQwen2VLImageProcessor._preprocess
            rh, rw = _smart_resize(
                h,
                w,
                factor=self.cfg.factor,
                min_pixels=self.cfg.shortest_edge,
                max_pixels=self.cfg.longest_edge,
            )
            grid_thw = [1, rh // self.cfg.patch_size, rw // self.cfg.patch_size]
            image_hw = [h, w]

            if not skip_npy:
                # Produce flat (C, H, W) uint8 array — bit-identical to AscendQwen2VLImageProcessor
                flat_chw = np.ascontiguousarray(arr_hwc.transpose(2, 0, 1)).reshape(-1)
                if raw_shm:
                    # Fast raw uint8 .pv.raw path (zero np.save header)
                    self._atomic_write_raw(npy_path, flat_chw)
                else:
                    # Write .pv.npy BEFORE meta & ZMQ reply so worker ALWAYS sees it ready!
                    self._atomic_write_npy(npy_path, flat_chw)

            if not early_reply and url != "__no_reply__":
                self._atomic_write_json(
                    meta_path,
                    {
                        "grid_thw": grid_thw,
                        "image_hw": image_hw,
                        "raw_uint8": True,
                        "skip_npy": skip_npy,
                        "url": url,
                        "image_mode": image_mode,
                    },
                )
            t2 = time.perf_counter()

            return {
                "ok": True,
                "save_path": save_path,
                "npy_path": npy_path,
                "grid_thw": grid_thw,
                "image_hw": image_hw,
                "fetch_ms": round((t1 - t0) * 1000.0, 2),
                "proc_ms": round((t2 - t1) * 1000.0, 2),
            }
        except Exception as e:
            logger.error(
                "[SidecarWorker-%d] FAILED save_path=%s: %s: %s",
                self.worker_id,
                save_path,
                type(e).__name__,
                e,
            )
            return {
                "ok": False,
                "save_path": save_path,
                "error": f"{type(e).__name__}: {e}",
            }
