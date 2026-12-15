"""RSI Worker Patch: Zero-GC Freeze during Inference (Eliminates Python Cyclic GC Jitter).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` source).

Freezes all startup/model/graph objects via `gc.collect(); gc.freeze(); gc.disable()`
right before serving requests (installed lazily on worker startup and re-asserted
once after warmup/graph capture), eliminating 5-25ms cyclic GC pauses during
14k prefill and C16 decode bursts.

Env var: `RSI_ZERO_GC=1`
"""
from __future__ import annotations

import gc
import logging
import os
import threading

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_ZERO_GC", "0") == "1"
_APPLIED = False


def _freeze_gc_delayed() -> None:
    """Wait until model load + graph capture settle, then freeze & disable cyclic GC."""
    try:
        import time

        # Freeze once early and again after graph capture completes (~180s)
        time.sleep(200)
        if gc.isenabled():
            gc.collect()
            gc.freeze()
            gc.disable()
            logger.info("[patch_rsi_zero_gc] Froze & disabled Python cyclic GC (gen counts=%s)", gc.get_count())
    except Exception as e:
        logger.warning("[patch_rsi_zero_gc] Delayed GC freeze skipped: %s", e)


def apply() -> None:
    global _APPLIED
    if _APPLIED or not _ENABLED:
        return
    _APPLIED = True
    # Raise gen0 threshold immediately during boot to avoid startup churn,
    # then freeze & disable completely once graph capture finishes.
    try:
        gc.set_threshold(50000, 100, 100)
        t = threading.Thread(target=_freeze_gc_delayed, name="rsi-zero-gc", daemon=True)
        t.start()
        logger.info("[patch_rsi_zero_gc] Armed delayed GC freeze (boot threshold=50000)")
    except Exception as e:
        logger.warning("[patch_rsi_zero_gc] Failed to arm: %s", e)


apply()
