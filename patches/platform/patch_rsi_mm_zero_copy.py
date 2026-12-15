"""RSI Platform Patch: Zero-copy PIL Hashing (ported from mallm/patch_zero_copy.py for vLLM v0.34.0).

Strictly inside `vllm_ascend/patch/platform/` — ZERO edits to `vllm` source!

In stock vLLM `MultiModalHasher.serialize_item`:
  `data = {"mode": obj.mode, "data": np.asarray(obj)}` copies the entire PIL pixel buffer
  into a new numpy array. Replacing `np.asarray(obj)` with `obj.tobytes()` reads PIL's
  internal buffer directly (zero intermediate numpy allocation).
  Only activates when `RSI_ENABLE_ZERO_COPY=1`.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("patch_rsi_mm_zero_copy")

_ENABLED = os.environ.get("RSI_ENABLE_ZERO_COPY", "0") == "1"
_PATCHED = False


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return

    try:
        from PIL import Image as _PILImage
        from vllm.multimodal import hasher as _vllm_hasher

        if getattr(_vllm_hasher.MultiModalHasher, "_rsi_zero_copy_hash_applied", False):
            _PATCHED = True
            return

        _orig_serialize_item = _vllm_hasher.MultiModalHasher.serialize_item.__func__

        @classmethod
        def _rsi_serialize_item(cls, obj):
            if isinstance(obj, _PILImage.Image):
                image_id = _vllm_hasher._get_image_id_bytes(obj)
                if image_id is not None:
                    return _vllm_hasher._framed(image_id)
                data = {"mode": obj.mode, "data": obj.tobytes()}
                palette = obj.palette
                if palette is not None:
                    data["palette"] = palette.palette
                    if palette.rawmode is not None:
                        data["palette_rawmode"] = palette.rawmode
                return cls.iter_item_to_bytes("image", data)
            return _orig_serialize_item(cls, obj)

        _vllm_hasher.MultiModalHasher.serialize_item = _rsi_serialize_item  # type: ignore[assignment]
        _vllm_hasher.MultiModalHasher._rsi_zero_copy_hash_applied = True
        _PATCHED = True
        logger.info("[patch_rsi_mm_zero_copy] Applied zero-copy PIL hashing on MultiModalHasher")
    except Exception as e:
        logger.warning("[patch_rsi_mm_zero_copy] Failed to apply zero-copy hash patch: %s", e)


apply()
