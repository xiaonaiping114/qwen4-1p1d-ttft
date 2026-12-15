"""RSI Platform Patch: PD First-Token Reuse & Early Streaming (Zero-Handoff TTFT).

Strictly inside `vllm_ascend/patch/platform/` (ZERO edits to `vllm` source).
Inspired by Ascend A3 `ASCEND_VLLM_REUSE_PREFILLED_TOKENS`, engineered cleanly
for vLLM v0.34.0 + MooncakeConnectorV2 + C++17 `rsi_pd_proxy --reuse-prefilled-tokens`.

How it eliminates D-side `d_first_chunk_ms` (~120-177 ms) 100% losslessly in 1P1D:
  1. Prefill (P):
     - `MooncakeBaseConnectorScheduler._truncate_request_for_prefill`: when
       `kv_transfer_params.get("reuse_prefilled_tokens")` is True, skips dropping
       the last prompt token on P so P computes ALL `N` prompt tokens `[x_0..x_{N-1}]`
       (writing KV `[0..N-1]` + GDN state `S_{N-1}`) and samples the REAL 1st
       response token `y_0`.
     - `OpenAIServingChat.chat_completion_full_generator`: packages
       `prefilled_token_id`, `prefilled_finish_reason`, `prefilled_content`,
       `prefilled_reasoning`, and `prompt_token_ids` (length `N`) into
       `response.kv_transfer_params`.
  2. C++17 Proxy (`rsi_pd_proxy --reuse-prefilled-tokens`):
     - For `stream=True`: IMMEDIATELY streams `y_0` SSE chunk to client at `t = p_ms`
       (TTFT clock stops immediately!), decrements `max_tokens` by 1, and forwards
       `kv_transfer_params` to D to stream `y_1 .. y_{M-1}`.
     - For `stream=False` (e.g. MME): decrements `max_tokens` / `max_completion_tokens`
       by 1 and forwards `kv_transfer_params` to D; D prepends `y_0` to its response.
  3. Decode (D):
     - `online_renderer._reused_prompt_token_ids`: reuses `prompt_token_ids + [y_0]`
       (length `N + 1`, ZERO re-tokenization!).
     - `MooncakeBaseConnectorScheduler` keeps `need_truncate=True` on D, so
       `_state_prefill_token_count(N + 1) = N` -> pulls exact KV `[0..N-1]` +
       GDN state `S_{N-1}` from P, runs `y_0` ONCE (zero double-update!), and
       generates `y_1 .. y_{M-1}` with full MTP acceptance.
     - `chat_completion_stream_generator` / `chat_completion_full_generator` adjust
       `usage.prompt_tokens -= 1` and `usage.completion_tokens += 1` (and prepend
       `y_0` text for non-streaming), keeping 100% bit-exact output & usage.

Env var: `RSI_REUSE_PREFILLED_TOKENS=1` (enable on BOTH P and D!)
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_REUSE_PREFILLED_TOKENS", "0") == "1"
_B64_PROMPT_IDS = os.environ.get("RSI_B64_PROMPT_IDS", "0") == "1"
_PATCHED = False


def _encode_ids_b64(token_ids: Any) -> str:
    import numpy as np
    import pybase64

    return pybase64.b64encode(np.asarray(token_ids, dtype=np.uint32).tobytes()).decode("ascii")


def _materialize_ids(kv: dict[str, Any]) -> Any:
    ids = kv.get("prompt_token_ids")
    if ids:
        return ids
    b64 = kv.get("prompt_token_ids_b64")
    if isinstance(b64, str) and b64:
        import numpy as np
        import pybase64

        ids = np.frombuffer(pybase64.b64decode(b64), dtype=np.uint32).tolist()
        kv["prompt_token_ids"] = ids
        kv.pop("prompt_token_ids_b64", None)
        return ids
    return None


def _install_mooncake_p_no_truncate_hook() -> None:
    """Allow per-request bypass of P-side last-token truncation when reuse_prefilled_tokens=True."""
    try:
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
            MooncakeBaseConnectorScheduler,
        )

        orig_trunc = MooncakeBaseConnectorScheduler._truncate_request_for_prefill
        if getattr(orig_trunc, "_rsi_reuse_tok_wrapped", False):
            return

        def _rsi_truncate_request_for_prefill(self: Any, request: Any) -> None:
            params = getattr(request, "kv_transfer_params", None)
            if isinstance(params, dict) and params.get("reuse_prefilled_tokens"):
                if not getattr(_rsi_truncate_request_for_prefill, "_logged_hit", False):
                    _rsi_truncate_request_for_prefill._logged_hit = True  # type: ignore[attr-defined]
                    logger.info(
                        "[patch_rsi_first_token_reuse] HIT P-side no-truncate (computing full N prompt tokens + real y_0)"
                    )
                return
            return orig_trunc(self, request)

        _rsi_truncate_request_for_prefill._rsi_reuse_tok_wrapped = True  # type: ignore[attr-defined]
        MooncakeBaseConnectorScheduler._truncate_request_for_prefill = (  # type: ignore[method-assign]
            _rsi_truncate_request_for_prefill
        )
        logger.info("[patch_rsi_first_token_reuse] Hooked MooncakeBaseConnectorScheduler._truncate_request_for_prefill")
    except Exception as e:
        logger.warning("[patch_rsi_first_token_reuse] Could not hook MooncakeBaseConnectorScheduler: %s", e)


def _adjust_sse_usage_chunk(chunk_str: str) -> str:
    """Adjust usage.prompt_tokens (-1) and usage.completion_tokens (+1) in D's trailing SSE usage chunk."""
    if '"usage"' not in chunk_str or not chunk_str.startswith("data: {"):
        return chunk_str
    try:
        body = chunk_str[6:].strip()
        obj = json.loads(body)
        usage = obj.get("usage")
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if isinstance(pt, int) and pt > 0:
                usage["prompt_tokens"] = pt - 1
            if isinstance(ct, int):
                usage["completion_tokens"] = ct + 1
            if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            return f"data: {json.dumps(obj, ensure_ascii=False, separators=(',', ':'))}\n\n"
    except Exception:
        pass
    return chunk_str


def _install_serving_and_renderer_hooks() -> None:
    """Hook OpenAIServingChat (P packaging + D usage/prepend) and online_renderer._reused_prompt_token_ids."""
    try:
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

        orig_full_gen = OpenAIServingChat.chat_completion_full_generator
        if not getattr(orig_full_gen, "_rsi_reuse_tok_wrapped", False):

            async def _rsi_chat_full_gen(self: Any, request: Any, result_generator: Any, *args: Any, **kwargs: Any):
                captured_first_tok: list[Any] = [None, None]  # [token_id, finish_reason]

                async def _wrapped_gen():
                    async for res in result_generator:
                        if getattr(res, "finished", False):
                            kvp = getattr(res, "kv_transfer_params", None)
                            req_kvp = getattr(request, "kv_transfer_params", None)
                            if (
                                isinstance(kvp, dict)
                                and isinstance(req_kvp, dict)
                                and req_kvp.get("do_remote_decode")
                                and req_kvp.get("reuse_prefilled_tokens")
                            ):
                                if (
                                    getattr(res, "prompt_token_ids", None) is not None
                                    and "prompt_token_ids" not in kvp
                                    and "prompt_token_ids_b64" not in kvp
                                ):
                                    if _B64_PROMPT_IDS:
                                        kvp["prompt_token_ids_b64"] = _encode_ids_b64(res.prompt_token_ids)
                                    else:
                                        kvp["prompt_token_ids"] = list(res.prompt_token_ids)
                                outputs = getattr(res, "outputs", None)
                                if outputs and getattr(outputs[0], "token_ids", None):
                                    tok0 = int(outputs[0].token_ids[0])
                                    fr0 = getattr(outputs[0], "finish_reason", None)
                                    kvp["prefilled_token_id"] = tok0
                                    kvp["prefilled_finish_reason"] = fr0
                                    kvp["reuse_prefilled_tokens"] = True
                                    captured_first_tok[0] = tok0
                                    captured_first_tok[1] = fr0
                        yield res

                resp = await orig_full_gen(self, request, _wrapped_gen(), *args, **kwargs)

                # P-side: also stash rendered reasoning/content text of y_0 into kv_transfer_params
                # so non-streaming D (e.g., MME) can prepend exact y_0 cleanly.
                if captured_first_tok[0] is not None:
                    resp_kvp = getattr(resp, "kv_transfer_params", None)
                    choices = getattr(resp, "choices", None)
                    if isinstance(resp_kvp, dict) and choices:
                        msg = getattr(choices[0], "message", None)
                        if msg is not None:
                            c0 = getattr(msg, "content", None) or ""
                            r0 = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
                            resp_kvp["prefilled_content"] = c0
                            resp_kvp["prefilled_reasoning"] = r0

                # D-side (non-streaming): prepend y_0 text and adjust usage counts
                info = getattr(request, "_rsi_prefilled_info", None)
                if isinstance(info, dict):
                    choices = getattr(resp, "choices", None)
                    if choices:
                        msg = getattr(choices[0], "message", None)
                        if msg is not None:
                            p_c = info.get("prefilled_content") or ""
                            p_r = info.get("prefilled_reasoning") or ""
                            if p_c:
                                msg.content = p_c + (getattr(msg, "content", None) or "")
                            if p_r:
                                if hasattr(msg, "reasoning") and msg.reasoning is not None:
                                    msg.reasoning = p_r + msg.reasoning
                                elif hasattr(msg, "reasoning_content") and msg.reasoning_content is not None:
                                    msg.reasoning_content = p_r + msg.reasoning_content
                                elif hasattr(msg, "reasoning"):
                                    msg.reasoning = p_r
                    usage = getattr(resp, "usage", None)
                    if usage is not None:
                        if isinstance(getattr(usage, "prompt_tokens", None), int) and usage.prompt_tokens > 0:
                            usage.prompt_tokens -= 1
                        if isinstance(getattr(usage, "completion_tokens", None), int):
                            usage.completion_tokens += 1
                        if isinstance(getattr(usage, "prompt_tokens", None), int) and isinstance(
                            getattr(usage, "completion_tokens", None), int
                        ):
                            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
                return resp

            _rsi_chat_full_gen._rsi_reuse_tok_wrapped = True  # type: ignore[attr-defined]
            OpenAIServingChat.chat_completion_full_generator = _rsi_chat_full_gen  # type: ignore[assignment]
            logger.info("[patch_rsi_first_token_reuse] Hooked OpenAIServingChat.chat_completion_full_generator")

        orig_stream_gen = OpenAIServingChat.chat_completion_stream_generator
        if not getattr(orig_stream_gen, "_rsi_reuse_tok_wrapped", False):

            async def _rsi_chat_stream_gen(self: Any, request: Any, *args: Any, **kwargs: Any):
                gen = orig_stream_gen(self, request, *args, **kwargs)
                info = getattr(request, "_rsi_prefilled_info", None)
                if not isinstance(info, dict):
                    async for chunk in gen:
                        yield chunk
                    return

                async for chunk in gen:
                    if isinstance(chunk, str) and '"usage"' in chunk:
                        yield _adjust_sse_usage_chunk(chunk)
                    else:
                        yield chunk

            _rsi_chat_stream_gen._rsi_reuse_tok_wrapped = True  # type: ignore[attr-defined]
            OpenAIServingChat.chat_completion_stream_generator = _rsi_chat_stream_gen  # type: ignore[assignment]
            logger.info("[patch_rsi_first_token_reuse] Hooked OpenAIServingChat.chat_completion_stream_generator")
    except Exception as e:
        logger.warning("[patch_rsi_first_token_reuse] Could not hook OpenAIServingChat: %s", e)

    try:
        import vllm.renderers.online_renderer as _or_mod

        prev_reused = getattr(_or_mod, "_reused_prompt_token_ids", None)
        if prev_reused is not None and not getattr(prev_reused, "_rsi_reuse_tok_wrapped", False):

            def _rsi_reused_with_prefilled_tok(request: Any, renderer: Any, messages: Any = None):
                kv = getattr(request, "kv_transfer_params", None)
                prefilled_tok = None
                if (
                    isinstance(kv, dict)
                    and kv.get("do_remote_prefill")
                    and kv.get("reuse_prefilled_tokens")
                    and "prefilled_token_id" in kv
                    and _materialize_ids(kv)
                ):
                    prefilled_tok = int(kv.pop("prefilled_token_id"))
                    p_content = kv.pop("prefilled_content", "")
                    p_reasoning = kv.pop("prefilled_reasoning", "")
                    kv.pop("prefilled_finish_reason", None)
                    # Record on request so stream/full generator adjusts usage (and prepends for non-stream)
                    try:
                        request._rsi_prefilled_info = {
                            "prefilled_token_id": prefilled_tok,
                            "prefilled_content": p_content,
                            "prefilled_reasoning": p_reasoning,
                        }
                    except Exception:
                        pass
                    # If text-only or MM (with pd_mm_features), let prev_reused pop prompt_token_ids cleanly
                    # Passing messages=None when pd_mm_features absent still skips tokenize if text-only.
                    ids = prev_reused(request, renderer, None if kv.get("pd_mm_features") else messages)
                    if ids is not None:
                        ids = list(ids) + [prefilled_tok]
                        if not getattr(_rsi_reused_with_prefilled_tok, "_logged_hit", False):
                            _rsi_reused_with_prefilled_tok._logged_hit = True  # type: ignore[attr-defined]
                            logger.info(
                                "[patch_rsi_first_token_reuse] HIT D-side prompt_token_ids + [y_0=%d] -> len=%d",
                                prefilled_tok,
                                len(ids),
                            )
                        return ids
                return prev_reused(request, renderer, messages)

            _rsi_reused_with_prefilled_tok._rsi_reuse_tok_wrapped = True  # type: ignore[attr-defined]
            _or_mod._reused_prompt_token_ids = _rsi_reused_with_prefilled_tok  # type: ignore[assignment]
            logger.info("[patch_rsi_first_token_reuse] Hooked online_renderer._reused_prompt_token_ids")
    except Exception as e:
        logger.warning("[patch_rsi_first_token_reuse] Could not hook online_renderer: %s", e)


def _install_input_processor_cleanup_hook() -> None:
    """Clean transient reuse keys from kv_transfer_params on D before engine execution."""
    try:
        from vllm.v1.engine.input_processor import InputProcessor

        prev_pi = InputProcessor.process_inputs
        if getattr(prev_pi, "_rsi_reuse_tok_wrapped", False):
            return

        def _rsi_pi_cleanup(self: Any, *args: Any, **kwargs: Any):
            req = prev_pi(self, *args, **kwargs)
            sp = getattr(req, "sampling_params", None)
            extra = getattr(sp, "extra_args", None) if sp is not None else None
            kvp = extra.get("kv_transfer_params") if isinstance(extra, dict) else None
            if isinstance(kvp, dict) and kvp.get("do_remote_prefill"):
                kvp.pop("prefilled_token_id", None)
                kvp.pop("prefilled_content", None)
                kvp.pop("prefilled_reasoning", None)
                kvp.pop("prefilled_finish_reason", None)
            return req

        _rsi_pi_cleanup._rsi_reuse_tok_wrapped = True  # type: ignore[attr-defined]
        InputProcessor.process_inputs = _rsi_pi_cleanup  # type: ignore[assignment]
        logger.info("[patch_rsi_first_token_reuse] Hooked InputProcessor.process_inputs cleanup")
    except Exception as e:
        logger.warning("[patch_rsi_first_token_reuse] Could not hook InputProcessor: %s", e)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    _install_mooncake_p_no_truncate_hook()
    _install_serving_and_renderer_hooks()
    _install_input_processor_cleanup_hook()
    _PATCHED = True
    logger.info("[patch_rsi_first_token_reuse] Active (PD first-token reuse & early streaming)")


apply()
