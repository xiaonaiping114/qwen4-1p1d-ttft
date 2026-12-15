"""General vLLM performance patches (migrated from mallm/patch_mm_opt/perf.py).

Gracefully no-ops if `AsyncMicrobatchTokenizer` was already removed in vLLM v0.34.0.
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial

logger = logging.getLogger("patch_mm_opt.perf")

_PERF_PATCHED = False
_TOKEN_EXECUTOR: ThreadPoolExecutor | None = None


def apply_perf_patches() -> None:
    global _PERF_PATCHED, _TOKEN_EXECUTOR
    if _PERF_PATCHED:
        return

    try:
        from vllm.utils.async_utils import AsyncMicrobatchTokenizer
    except ImportError:
        _PERF_PATCHED = True
        return

    if getattr(AsyncMicrobatchTokenizer.encode, "__name__", "") == "_fast_direct_encode":
        _PERF_PATCHED = True
        return

    _TOKEN_EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="vllm_fast_tokenizer")

    async def _fast_direct_encode(self, prompt, **kwargs):
        fn = partial(self.tokenizer.encode, prompt, **kwargs)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_TOKEN_EXECUTOR, fn)

    AsyncMicrobatchTokenizer.encode = _fast_direct_encode
    _PERF_PATCHED = True
    logger.info("[patch_mm_opt.perf] fast tokenizer dispatch installed")
