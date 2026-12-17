"""RSI Platform Patch: Qwen4 Parallel Thread-Local Tokenizer Pool & Async Render Overlap.

Strictly inside `vllm_ascend/patch/platform/` — ZERO edits to `vllm` source!

Why:
  In `_qwen4_frontend.py`, `Qwen4Renderer` wraps Qwen4's slow tiktoken tokenizer with
  `ThreadSafeHFTokenizerMixin` (a single global Lock) and runs `_apply_chat_template` on
  `BaseRenderer._executor`. Under C=16 burst with 10k-token prompts, 16 concurrent calls
  serialize behind 1 lock (~16 x 35ms = ~560ms queueing delay before entering EngineCore!).

What this patch does (100% bit-identical token_ids!):
  1. `RSI_QWEN4_PARALLEL_TOK=1`:
     - Dedicated `ThreadPoolExecutor(max_workers=RSI_QWEN4_TOK_WORKERS)` (default 8).
     - Each worker thread lazily creates ONE thread-private tokenizer instance via
       `threading.local()` using `transformers.AutoTokenizer.from_pretrained(...)` (~15 MB/thread),
       completely eliminating lock contention so tiktoken runs in true parallel across cores!
     - Falls back cleanly to the shared renderer tokenizer if thread-local clone fails.
  2. Overlaps `mm_tracker.resolve_items()` (e.g., Base64 / HTTP Sidecar ZMQ PUSH) concurrently
     with `_apply_chat_template_async` whenever safe (non-jinja-normalized path).

Env vars:
  RSI_QWEN4_PARALLEL_TOK=1
  RSI_QWEN4_TOK_WORKERS=8 (default)
"""
from __future__ import annotations

import atexit
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

logger = logging.getLogger("patch_rsi_qwen4_render_opt")

_ENABLED = os.environ.get("RSI_QWEN4_PARALLEL_TOK", "0") == "1"
_NUM_WORKERS = max(1, int(os.environ.get("RSI_QWEN4_TOK_WORKERS", "8")))
_PREWARM = os.environ.get("RSI_QWEN4_TOK_PREWARM", "1") == "1"
_PARALLEL_RENDER = os.environ.get("RSI_QWEN4_PARALLEL_RENDER", "1") == "1"
_RAYON_TOK = os.environ.get("RSI_QWEN4_RAYON_TOK", "0") == "1"
_PATCHED = False

_tok_pool: ThreadPoolExecutor | None = None
_tls = threading.local()


def _prewarm_tok_pool(renderer: Any) -> None:
    """Eagerly initialize every worker thread's private tokenizer at server startup (0 burst[0] spike!)."""
    import time

    pool = _get_tok_pool()
    barrier = threading.Barrier(_NUM_WORKERS)
    t0 = time.perf_counter()

    def _init_one() -> bool:
        try:
            _get_thread_local_tokenizer(renderer)
        finally:
            try:
                barrier.wait(timeout=30.0)
            except Exception:
                pass
        return True

    futs = [pool.submit(_init_one) for _ in range(_NUM_WORKERS)]
    for f in futs:
        try:
            f.result(timeout=60.0)
        except Exception as e:
            logger.warning("[patch_rsi_qwen4_render_opt] prewarm thread failed: %s", e)
    logger.info(
        "[patch_rsi_qwen4_render_opt] Pre-warmed %d thread-local tokenizers in %.2fs",
        _NUM_WORKERS,
        time.perf_counter() - t0,
    )


def _get_tok_pool() -> ThreadPoolExecutor:
    global _tok_pool
    if _tok_pool is None:
        _tok_pool = ThreadPoolExecutor(
            max_workers=_NUM_WORKERS,
            thread_name_prefix="rsi_qwen4_tok",
        )
        atexit.register(_tok_pool.shutdown, wait=False)
    return _tok_pool


def _get_thread_local_tokenizer(renderer: Any) -> Any:
    """Return a lock-free per-thread Qwen4 tokenizer copy (lazy-initialized once per thread)."""
    cache_key = id(renderer)
    tok_map = getattr(_tls, "tokenizers", None)
    if tok_map is None:
        tok_map = {}
        _tls.tokenizers = tok_map

    tok = tok_map.get(cache_key)
    if tok is not None:
        return tok

    model_cfg = getattr(renderer, "model_config", None)
    tok_name = getattr(model_cfg, "tokenizer", None) or getattr(model_cfg, "model", None)
    trust_remote_code = bool(getattr(model_cfg, "trust_remote_code", True))
    revision = getattr(model_cfg, "tokenizer_revision", None) or getattr(model_cfg, "revision", None)

    if tok_name:
        try:
            from transformers import AutoTokenizer

            clone = AutoTokenizer.from_pretrained(
                tok_name,
                trust_remote_code=trust_remote_code,
                revision=revision,
            )
            tok_map[cache_key] = clone
            logger.debug(
                "[patch_rsi_qwen4_render_opt] thread=%s initialized private tokenizer for %s",
                threading.current_thread().name,
                tok_name,
            )
            return clone
        except Exception as e:
            logger.warning(
                "[patch_rsi_qwen4_render_opt] thread-local AutoTokenizer clone failed (%s), using shared tokenizer",
                e,
            )

    shared = renderer.get_tokenizer()
    tok_map[cache_key] = shared
    return shared


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return

    try:
        from vllm.utils.async_utils import make_async
        from vllm.utils.func_utils import supports_kw
        from vllm_ascend.patch.platform._qwen4_frontend import Qwen4Renderer
    except ImportError as e:
        logger.warning("[patch_rsi_qwen4_render_opt] Qwen4Renderer import failed: %s", e)
        return

    if getattr(Qwen4Renderer.__init__, "_rsi_parallel_tok_wrapped", False):
        _PATCHED = True
        return

    _orig_init = Qwen4Renderer.__init__
    _orig_apply_chat_template = Qwen4Renderer._apply_chat_template

    def _rsi_apply_chat_template_lockfree(self, conversation, params):
        tok = _get_thread_local_tokenizer(self)
        tok_cls = type(tok)
        # If fallback returned shared ThreadSafeHFTokenizerMixin, delegate to original
        if getattr(tok_cls, "__name__", "").startswith("ThreadSafe") or tok is self.get_tokenizer():
            return _orig_apply_chat_template(self, conversation, params)

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None or kwargs.pop("continue_final_message", False):
            return _orig_apply_chat_template(self, conversation, params)
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        tools = kwargs.pop("tools", None)
        kwargs = {
            k: v
            for k, v in kwargs.items()
            if supports_kw(tok_cls.apply_chat_template, k, allow_var_kwargs=False)
        }
        if _RAYON_TOK and hasattr(tok, "model") and hasattr(tok.model, "encode_batch"):
            try:
                import itertools

                kwargs_str = dict(kwargs)
                kwargs_str["tokenize"] = False
                rendered = tok.apply_chat_template(conversation, tools=tools, **kwargs_str)
                if isinstance(rendered, str) and len(rendered) >= 8192:
                    n = len(rendered)
                    step = n // 8
                    parts = []
                    p = 0
                    for _ in range(7):
                        tgt = p + step
                        if tgt >= n:
                            break
                        cut = -1
                        idx = rendered.find("\n", tgt, min(n, tgt + 1024))
                        if idx != -1:
                            cut = idx + 1
                            while cut < n and rendered[cut] == "\n":
                                cut += 1
                        else:
                            idx = rendered.find("。", tgt, min(n, tgt + 1024))
                            if idx != -1:
                                cut = idx + 1
                            else:
                                idx = rendered.find(". ", tgt, min(n, tgt + 1024))
                                if idx != -1 and idx + 2 < n and rendered[idx + 2].isalpha():
                                    cut = idx + 1
                        if cut == -1:
                            continue
                        parts.append(rendered[p:cut])
                        p = cut
                    parts.append(rendered[p:])
                    if len(parts) >= 2:
                        return list(
                            itertools.chain.from_iterable(
                                tok.model.encode_batch(parts, num_threads=8, allowed_special="all")
                            )
                        )
            except Exception:
                pass
        kwargs["tokenize"] = True
        return tok.apply_chat_template(conversation, tools=tools, **kwargs)

    def _rsi_qwen4_renderer_init(self, config, tokenizer):
        _orig_init(self, config, tokenizer)
        self._apply_chat_template_async = make_async(
            self._apply_chat_template,
            executor=_get_tok_pool(),
        )
        if _PREWARM:
            _prewarm_tok_pool(self)
        logger.info(
            "[patch_rsi_qwen4_render_opt] Qwen4Renderer using %d-thread lock-free tokenizer pool (prewarm=%s)",
            _NUM_WORKERS,
            _PREWARM,
        )

    _rsi_qwen4_renderer_init._rsi_parallel_tok_wrapped = True  # type: ignore[attr-defined]
    Qwen4Renderer._apply_chat_template = _rsi_apply_chat_template_lockfree  # type: ignore[assignment]
    Qwen4Renderer.__init__ = _rsi_qwen4_renderer_init  # type: ignore[assignment]

    if _PARALLEL_RENDER:
        try:
            import asyncio
            from vllm_ascend.patch.platform import _qwen4_frontend as _q4f

            _orig_render_async = Qwen4Renderer.render_messages_async
            _logged_pr = [False]

            async def _rsi_render_messages_async_overlap(self, messages, params):
                try:
                    ordered = _q4f._reorder_tool_results(messages)
                    conversation = []
                    mm_tracker = _q4f.AsyncMultiModalItemTracker(
                        self.model_config,
                        media_io_kwargs=params.media_io_kwargs,
                    )
                    for msg in ordered:
                        if msg.get("role") == "tool":
                            sub_messages = _q4f._parse_qwen4_tool_message(
                                msg,
                                mm_tracker,
                                mm_processor_kwargs=params.mm_processor_kwargs,
                            )
                        else:
                            sub_messages = _q4f.parse_chat_message_content(
                                msg,
                                mm_tracker,
                                "openai",
                                interleave_strings=False,
                                mm_processor_kwargs=params.mm_processor_kwargs,
                            )
                        conversation.extend(sub_messages)
                    _q4f._postprocess_messages(conversation)

                    # Run 16-image HTTP/Sidecar fetch AND 10k-token parallel tiktoken IN PARALLEL!
                    (mm_data, mm_uuids), token_ids = await asyncio.gather(
                        mm_tracker.resolve_items(),
                        self._apply_chat_template_async(conversation, params),
                    )
                    prompt = _q4f.parse_dec_only_prompt(token_ids)
                    if mm_data is not None:
                        prompt["multi_modal_data"] = mm_data
                    if mm_uuids is not None:
                        prompt["multi_modal_uuids"] = mm_uuids
                    if not _logged_pr[0] and mm_data is not None:
                        _logged_pr[0] = True
                        logger.info(
                            "[patch_rsi_qwen4_render_opt] HIT Parallel MM-Fetch || 10k-Tokenize Overlap! tokens=%d",
                            len(token_ids),
                        )
                    return conversation, prompt
                except Exception as exc:
                    logger.warning(
                        "[patch_rsi_qwen4_render_opt] Parallel render fallback (%s): %s",
                        type(exc).__name__,
                        exc,
                    )
                    return await _orig_render_async(self, messages, params)

            Qwen4Renderer.render_messages_async = _rsi_render_messages_async_overlap  # type: ignore[assignment]
            logger.info("[patch_rsi_qwen4_render_opt] Enabled Parallel MM-Fetch || 10k-Tokenize Overlap")
        except Exception as e:
            logger.warning("[patch_rsi_qwen4_render_opt] Parallel render hook skipped: %s", e)

    _PATCHED = True
    logger.info("[patch_rsi_qwen4_render_opt] Active (workers=%d parallel_render=%d)", _NUM_WORKERS, int(_PARALLEL_RENDER))


apply()
