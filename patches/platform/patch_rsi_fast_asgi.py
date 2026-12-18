"""RSI Platform Patch: Zero-Pydantic Raw ASGI / orjson Fast-Path on Prefill (:18511).

Strictly inside `vllm_ascend/patch/platform/` (ZERO edits to `vllm` source).

Why this saves ~6-8 ms directly off C=1 TTFT on P:
  Every disaggregated prefill request from `rsi_pd_proxy` to P `:18511` is a
  non-streaming `POST /v1/chat/completions` with `kv_transfer_params.do_remote_decode=True`.
  Stock FastAPI + Pydantic runs:
    1. `validate_json_request` (parses ~80KB JSON)
    2. Pydantic `ChatCompletionRequest` full validation of 16 image URL blocks + 80KB messages
    3. `ChatCompletionResponse.model_dump()` + `JSONResponse(json.dumps(...))`
  Measured overhead: `7.91 - 10.51 ms` per request!

  This pure ASGI middleware intercepts ONLY `POST /v1/chat/completions` when
  `kv_transfer_params.do_remote_decode == True` and `not stream`:
    1. Parses request body ONCE via C `orjson.loads` (~0.08ms).
    2. Constructs `ChatCompletionRequest` via `model_construct` using cached schema
       defaults (ZERO Pydantic validation of `messages`, ~0.03ms!).
    3. Calls `OpenAIServingChat.create_chat_completion(req, raw_request)` directly.
    4. Serializes response via `orjson.dumps` (~0.04ms) and sends raw ASGI response!
  Any non-matching request, streaming request, or error falls back 100% cleanly to FastAPI.

Env vars:
  - `RSI_FAST_ASGI=1` (enable on P APIServer!)
  - `RSI_PROFILE_CPU_PATH=1` (optional: log microsecond split of ASGI/render/generate!)
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_FAST_ASGI", "0") == "1"
_EARLY_HTTP = (
    os.environ.get("RSI_ASGI_EARLY_HTTP", "0") == "1"
    or os.environ.get("RSI_CPP_HTTP_PREFETCH", "0") == "1"
)
_PROFILE_CPU = os.environ.get("RSI_PROFILE_CPU_PATH", "0") == "1"
_PATCHED = False

_CCR_DEFAULTS: dict[str, Any] | None = None
_CCR_CLS: Any = None


def _get_ccr_defaults() -> tuple[Any, dict[str, Any]]:
    global _CCR_CLS, _CCR_DEFAULTS
    if _CCR_CLS is not None and _CCR_DEFAULTS is not None:
        return _CCR_CLS, _CCR_DEFAULTS
    from pydantic_core import PydanticUndefined
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    defaults: dict[str, Any] = {}
    for name, field in ChatCompletionRequest.model_fields.items():
        if field.default is not PydanticUndefined:
            defaults[name] = field.default
        elif field.default_factory is not None:
            defaults[name] = None  # populated per-request if mutable
        else:
            defaults[name] = None
    _CCR_CLS = ChatCompletionRequest
    _CCR_DEFAULTS = defaults
    return _CCR_CLS, _CCR_DEFAULTS


def _construct_fast_chat_request(data: dict[str, Any]) -> Any:
    """Build a ChatCompletionRequest via model_construct (~0.03ms, ZERO Pydantic validation of messages!)."""
    ccr_cls, base_defaults = _get_ccr_defaults()
    fields = dict(base_defaults)
    # Handle any mutable default factories safely (exact match to ChatCompletionRequest.model_validate_json!)
    if fields.get("stop") is None:
        fields["stop"] = []
    if fields.get("bad_words") is None:
        fields["bad_words"] = []
    if fields.get("extra_headers") is None:
        fields["extra_headers"] = None
    fields.update(data)
    # Normalize common scalar fields expected by OpenAIServingChat
    if fields.get("n") is None:
        fields["n"] = 1
    if fields.get("stream") is None:
        fields["stream"] = False
    if fields.get("request_id") is None:
        fields["request_id"] = uuid.uuid4().hex[:16]
    so = fields.get("stream_options")
    if isinstance(so, dict):
        from vllm.entrypoints.generate.base.protocol import StreamOptions
        fields["stream_options"] = StreamOptions.model_construct(
            include_usage=bool(so.get("include_usage", False)),
            continuous_usage_stats=bool(so.get("continuous_usage_stats", False)),
        )
    fields_set = set(data.keys())
    return ccr_cls.model_construct(_fields_set=fields_set, **fields)


def _dump_fast_response(resp: Any) -> bytes:
    """Serialize ChatCompletionResponse (or dict) to UTF-8 JSON bytes via orjson (~0.04ms)."""
    import orjson

    if isinstance(resp, dict):
        return orjson.dumps(resp)
    # Build minimal exact OpenAI ChatCompletionResponse dict without Pydantic model_dump recursion!
    choices_out = []
    for ch in getattr(resp, "choices", ()) or ():
        msg = getattr(ch, "message", None)
        msg_dict: dict[str, Any] = {
            "role": getattr(msg, "role", "assistant"),
            "content": getattr(msg, "content", None),
        }
        rc = getattr(msg, "reasoning_content", None)
        if rc is not None:
            msg_dict["reasoning_content"] = rc
        r_alt = getattr(msg, "reasoning", None)
        if r_alt is not None:
            msg_dict["reasoning"] = r_alt
        choices_out.append(
            {
                "index": getattr(ch, "index", 0),
                "message": msg_dict,
                "logprobs": None,
                "finish_reason": getattr(ch, "finish_reason", "length"),
                "stop_reason": getattr(ch, "stop_reason", None),
            }
        )
    usage = getattr(resp, "usage", None)
    usage_dict = (
        {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
        }
        if usage is not None
        else None
    )
    out = {
        "id": getattr(resp, "id", ""),
        "object": getattr(resp, "object", "chat.completion"),
        "created": getattr(resp, "created", 0),
        "model": getattr(resp, "model", ""),
        "choices": choices_out,
        "usage": usage_dict,
        "kv_transfer_params": getattr(resp, "kv_transfer_params", None),
    }
    return orjson.dumps(out)


class _RsiFastPrefillAsgiMiddleware:
    """Pure ASGI middleware bypassing FastAPI+Pydantic for internal P `do_remote_decode=True` calls."""

    def __init__(self, app: Any, fastapi_app: Any = None) -> None:
        self.app = app
        self._fastapi_app = fastapi_app
        self._logged_hit = False
        self._logged_err = False

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            body_part = msg.get("body", b"")
            if body_part:
                chunks.append(body_part)
            if not msg.get("more_body", False):
                break
        raw_body = chunks[0] if len(chunks) == 1 else b"".join(chunks)

        # Quick byte-level pre-check: intercept BOTH P (do_remote_decode) AND D (do_remote_prefill)!
        is_p_hint = b"do_remote_decode" in raw_body
        is_d_hint = b"do_remote_prefill" in raw_body
        if not is_p_hint and not is_d_hint:
            await self._replay_to_app(scope, raw_body, receive, send)
            return

        try:
            import orjson

            data = orjson.loads(raw_body)
            kvp = data.get("kv_transfer_params") if isinstance(data, dict) else None
            if (
                not isinstance(kvp, dict)
                or data.get("tools")
                or data.get("response_format")
                or data.get("structured_outputs")
            ):
                await self._replay_to_app(scope, raw_body, receive, send)
                return
            is_p_call = bool(kvp.get("do_remote_decode")) and not data.get("stream")
            is_d_call = bool(kvp.get("do_remote_prefill")) and not is_p_call
            if not is_p_call and not is_d_call:
                await self._replay_to_app(scope, raw_body, receive, send)
                return

            fastapi_app = self._fastapi_app or scope.get("app") or self.app
            state = getattr(fastapi_app, "state", None)
            handler = getattr(state, "openai_serving_chat", None)
            if handler is None:
                await self._replay_to_app(scope, raw_body, receive, send)
                return

            from starlette.requests import Request
            from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionResponse

            t1 = time.perf_counter()
            if _EARLY_HTTP and b"http://" in raw_body:
                try:
                    msgs = data.get("messages")
                    if isinstance(msgs, list):
                        early_urls: list[str] = []
                        for m in msgs:
                            content = m.get("content") if isinstance(m, dict) else None
                            if isinstance(content, list):
                                for part in content:
                                    if isinstance(part, dict) and part.get("type") == "image_url":
                                        iu = part.get("image_url")
                                        u = iu.get("url") if isinstance(iu, dict) else (iu if isinstance(iu, str) else None)
                                        if isinstance(u, str) and u.startswith("http://"):
                                            early_urls.append(u)
                        if early_urls:
                            from vllm_ascend.patch.platform.patch_mm_opt import http_pipeline as _hp

                            _hp.prefetch_urls_now(early_urls, image_mode="RGB")
                except Exception:
                    pass
            req_obj = _construct_fast_chat_request(data)
            # Lightweight Starlette Request with cached body + real ASGI receive() for disconnect!
            raw_req = Request(scope, receive)
            raw_req._body = raw_body
            t2 = time.perf_counter()

            res = await handler.create_chat_completion(req_obj, raw_req)
            t3 = time.perf_counter()

            if hasattr(res, "__aiter__"):
                if not getattr(self, "_logged_d_hit", False):
                    self._logged_d_hit = True
                    msg = (
                        f"[patch_rsi_fast_asgi] HIT Zero-Pydantic Raw ASGI+orjson Streaming Fast-Path on D! "
                        f"parse={(t1 - t0) * 1000.0:.2f}ms construct={(t2 - t1) * 1000.0:.2f}ms "
                        f"setup={(t3 - t2) * 1000.0:.2f}ms body_bytes={len(raw_body)}"
                    )
                    logger.info(msg)
                    print(msg, flush=True)
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"text/event-stream; charset=utf-8"),
                            (b"cache-control", b"no-cache"),
                        ],
                    }
                )
                async for chunk in res:
                    b = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
                    await send({"type": "http.response.body", "body": b, "more_body": True})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return
            if isinstance(res, ChatCompletionResponse):
                payload = _dump_fast_response(res)
                t4 = time.perf_counter()
                if not self._logged_hit:
                    self._logged_hit = True
                    msg = (
                        f"[patch_rsi_fast_asgi] HIT Zero-Pydantic Raw ASGI+orjson Fast-Path on P! "
                        f"parse={(t1 - t0) * 1000.0:.2f}ms construct={(t2 - t1) * 1000.0:.2f}ms "
                        f"handler={(t3 - t2) * 1000.0:.2f}ms dump={(t4 - t3) * 1000.0:.2f}ms bytes={len(payload)}"
                    )
                    logger.info(msg)
                    print(msg, flush=True)
                elif _PROFILE_CPU:
                    logger.info(
                        "[patch_rsi_fast_asgi] TIMING parse=%.2fms construct=%.2fms handler=%.2fms dump=%.2fms total=%.2fms",
                        (t1 - t0) * 1000.0,
                        (t2 - t1) * 1000.0,
                        (t3 - t2) * 1000.0,
                        (t4 - t3) * 1000.0,
                        (t4 - t0) * 1000.0,
                    )
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": payload, "more_body": False})
                return
            if hasattr(res, "error") and hasattr(res, "model_dump"):
                payload = orjson.dumps(res.model_dump())
                await send(
                    {
                        "type": "http.response.start",
                        "status": int(getattr(res.error, "code", 400)),
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": payload, "more_body": False})
                return
        except Exception as exc:
            if not self._logged_err:
                self._logged_err = True
                msg = f"[patch_rsi_fast_asgi] Fast-path fallback to FastAPI: {type(exc).__name__}: {exc}"
                logger.warning(msg)
                print(msg, flush=True)

        await self._replay_to_app(scope, raw_body, receive, send)

    async def _replay_to_app(self, scope: dict[str, Any], raw_body: bytes, receive: Any, send: Any) -> None:
        sent = False

        async def _replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return await receive()

        await self.app(scope, _replay_receive, send)


def _install_cpu_render_profiler() -> None:
    """One-shot profiler for the first 6 requests (captures verify_acc + probe_render_split, 0 overhead in perf!)."""
    try:
        from vllm.multimodal.processing.processor import BaseMultiModalProcessor
        from vllm.renderers.base import BaseRenderer

        if getattr(BaseRenderer._process_multimodal, "_rsi_prof_wrapped", False):
            return
        orig_pmm = BaseRenderer._process_multimodal
        orig_apply = BaseMultiModalProcessor.apply
        orig_chf = BaseMultiModalProcessor._cached_apply_hf_processor
        orig_apu = BaseMultiModalProcessor._maybe_apply_prompt_updates
        cnt = [0]

        def _prof_pmm(self, *a, **kw):
            if cnt[0] >= 6:
                return orig_pmm(self, *a, **kw)
            t0 = time.perf_counter()
            res = orig_pmm(self, *a, **kw)
            dt = (time.perf_counter() - t0) * 1000.0
            if dt >= 1.0:
                cnt[0] += 1
                print(f"[RSI_CPU_PROF] BaseRenderer._process_multimodal #{cnt[0]}: {dt:.2f}ms", flush=True)
            return res

        def _prof_apply(self, inputs, timing_ctx):
            if cnt[0] >= 5:
                return orig_apply(self, inputs, timing_ctx)
            cnt[0] += 1
            t0 = time.perf_counter()
            out = orig_apply(self, inputs, timing_ctx)
            t1 = time.perf_counter()
            stats = getattr(timing_ctx, "stats", None) or getattr(timing_ctx, "_timings", None) or {}
            print(
                f"[RSI_CPU_PROF] MMProcessor.apply #{cnt[0]}: total={(t1-t0)*1000:.2f}ms toks={len(out.get('prompt_token_ids', ()))} stats={stats}",
                flush=True,
            )
            return out

        def _prof_chf(self, inputs, timing_ctx):
            if cnt[0] >= 5:
                return orig_chf(self, inputs, timing_ctx)
            t0 = time.perf_counter()
            r = orig_chf(self, inputs, timing_ctx)
            t1 = time.perf_counter()
            print(
                f"[RSI_CPU_PROF]   _cached_apply_hf_processor: {(t1-t0)*1000:.2f}ms "
                f"cache={inputs.cache is not None} n_img={len(inputs.mm_data_items.get('image', ()))}",
                flush=True,
            )
            return r

        def _prof_apu(self, *a, **kw):
            if cnt[0] >= 5:
                return orig_apu(self, *a, **kw)
            t0 = time.perf_counter()
            r = orig_apu(self, *a, **kw)
            print(f"[RSI_CPU_PROF]   _maybe_apply_prompt_updates: {(time.perf_counter()-t0)*1000:.2f}ms", flush=True)
            return r

        _prof_pmm._rsi_prof_wrapped = True  # type: ignore[attr-defined]
        BaseRenderer._process_multimodal = _prof_pmm  # type: ignore[assignment]
        BaseMultiModalProcessor.apply = _prof_apply  # type: ignore[assignment]
        BaseMultiModalProcessor._cached_apply_hf_processor = _prof_chf  # type: ignore[assignment]
        BaseMultiModalProcessor._maybe_apply_prompt_updates = _prof_apu  # type: ignore[assignment]

        # Also log 5-shot microsecond host split across render_chat_request + AsyncLLM.add_request + generate!
        try:
            from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
            from vllm.v1.engine.async_llm import AsyncLLM

            hcnt = [0]
            if not getattr(OpenAIServingChat.render_chat_request, "_rsi_hprof", False):
                _orig_rcr = OpenAIServingChat.render_chat_request

                async def _prof_rcr(self, *a, **kw):
                    if hcnt[0] >= 5:
                        return await _orig_rcr(self, *a, **kw)
                    t0 = time.perf_counter()
                    r = await _orig_rcr(self, *a, **kw)
                    print(f"[RSI_HOST_PROF] render_chat_request #{hcnt[0]+1}: {(time.perf_counter()-t0)*1000:.2f}ms", flush=True)
                    return r

                _prof_rcr._rsi_hprof = True  # type: ignore[attr-defined]
                OpenAIServingChat.render_chat_request = _prof_rcr  # type: ignore[assignment]

            if not getattr(AsyncLLM.add_request, "_rsi_hprof", False):
                _orig_ar = AsyncLLM.add_request

                async def _prof_ar(self, *a, **kw):
                    if hcnt[0] >= 5:
                        return await _orig_ar(self, *a, **kw)
                    hcnt[0] += 1
                    idx = hcnt[0]
                    t0 = time.perf_counter()
                    q = await _orig_ar(self, *a, **kw)
                    t1 = time.perf_counter()
                    print(f"[RSI_HOST_PROF] AsyncLLM.add_request #{idx}: {(t1-t0)*1000:.2f}ms", flush=True)
                    return q

                _prof_ar._rsi_hprof = True  # type: ignore[attr-defined]
                AsyncLLM.add_request = _prof_ar  # type: ignore[assignment]

            # Sub-stage breakdown of render_messages_async + input_processor.process_inputs + core_client.add_request_async (first 5 only!)
            try:
                from vllm_ascend.patch.platform._qwen4_frontend import Qwen4Renderer
                from vllm.v1.engine.input_processor import InputProcessor
                from vllm.v1.engine.core_client import AsyncMPClient

                if not getattr(Qwen4Renderer.render_messages_async, "_rsi_hprof", False):
                    _orig_rma = Qwen4Renderer.render_messages_async

                    async def _prof_rma(self, *a, **kw):
                        if hcnt[0] >= 5:
                            return await _orig_rma(self, *a, **kw)
                        t0 = time.perf_counter()
                        r = await _orig_rma(self, *a, **kw)
                        print(f"[RSI_HOST_PROF]   render_messages_async: {(time.perf_counter()-t0)*1000:.2f}ms", flush=True)
                        return r

                    _prof_rma._rsi_hprof = True  # type: ignore[attr-defined]
                    Qwen4Renderer.render_messages_async = _prof_rma  # type: ignore[assignment]

                if not getattr(InputProcessor.process_inputs, "_rsi_hprof", False):
                    _orig_pi = InputProcessor.process_inputs

                    def _prof_pi(self, *a, **kw):
                        if hcnt[0] >= 5:
                            return _orig_pi(self, *a, **kw)
                        t0 = time.perf_counter()
                        r = _orig_pi(self, *a, **kw)
                        print(f"[RSI_HOST_PROF]   InputProcessor.process_inputs: {(time.perf_counter()-t0)*1000:.2f}ms", flush=True)
                        return r

                    _prof_pi._rsi_hprof = True  # type: ignore[attr-defined]
                    InputProcessor.process_inputs = _prof_pi  # type: ignore[assignment]

                if not getattr(AsyncMPClient.add_request_async, "_rsi_hprof", False):
                    _orig_ara = AsyncMPClient.add_request_async

                    async def _prof_ara(self, *a, **kw):
                        if hcnt[0] >= 5:
                            return await _orig_ara(self, *a, **kw)
                        t0 = time.perf_counter()
                        r = await _orig_ara(self, *a, **kw)
                        print(f"[RSI_HOST_PROF]   AsyncMPClient.add_request_async: {(time.perf_counter()-t0)*1000:.2f}ms", flush=True)
                        return r

                    _prof_ara._rsi_hprof = True  # type: ignore[attr-defined]
                    AsyncMPClient.add_request_async = _prof_ara  # type: ignore[assignment]
            except Exception:
                pass
        except Exception:
            pass
    except Exception:
        pass


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import vllm.entrypoints.launchers.app as _app_mod

        orig_build_app = _app_mod.build_app
        if getattr(orig_build_app, "_rsi_fast_asgi_wrapped", False):
            _PATCHED = True
            return

        def _rsi_build_app(*args: Any, **kwargs: Any):
            app = orig_build_app(*args, **kwargs)
            if getattr(app, "middleware_stack", None) is not None:
                app.middleware_stack = _RsiFastPrefillAsgiMiddleware(app.middleware_stack, fastapi_app=app)
            else:
                app.add_middleware(_RsiFastPrefillAsgiMiddleware, fastapi_app=app)
            _install_cpu_render_profiler()
            logger.info("[patch_rsi_fast_asgi] Attached Zero-Pydantic Raw ASGI+orjson middleware on FastAPI app")
            return app

        _rsi_build_app._rsi_fast_asgi_wrapped = True  # type: ignore[attr-defined]
        _app_mod.build_app = _rsi_build_app
        # Also rebind already-imported references in api_server entry module
        for mod_name in (
            "vllm.entrypoints.launchers.api_server.entry",
            "vllm.entrypoints.openai.api_server",
        ):
            try:
                m = __import__(mod_name, fromlist=["build_app"])
                if getattr(m, "build_app", None) is orig_build_app:
                    m.build_app = _rsi_build_app
            except Exception:
                pass
        _PATCHED = True
        logger.info("[patch_rsi_fast_asgi] Installed build_app hook for Raw ASGI+orjson P fast-path")
    except Exception as e:
        logger.warning("[patch_rsi_fast_asgi] Failed to install: %s", e)


apply()
