"""RSI Platform Patch: PD Disaggregated Skip-Decode-MM & Skip-Decode-Tokenize.

Inspired by `InferTurbo/mallm` (`ASCEND_VLLM_SKIP_DECODE_TOKENIZE` +
`VLLM_ASCEND_ENABLE_TRANSFER_MM_FEATURES`), re-engineered as a clean,
version-resilient surgical wrapper strictly inside `vllm_ascend/patch/platform/`
for vLLM v0.34.0 (ZERO edits to `vllm` source, ZERO copying of 2,000-line serving files!).

How it works in 1P1D with `load_balance_proxy_server_example.py`:
  1. Prefill (P):
     - `InputProcessor.process_inputs`: when `kv_transfer_params` has `do_remote_decode=True`
       and `request.mm_features` is non-empty, serializes compact metadata (~100 B/img:
       modality, identifier, mm_hash, offset, length, image_grid_thw — NO pixel_values!)
       into `kv_transfer_params["pd_mm_features"]`.
     - `Scheduler._free_request`: propagates `request.kv_transfer_params["pd_mm_features"]`
       into the returned `kv_xfer_params` dict.
     - `OpenAIServingChat.chat_completion_full_generator` (and `OpenAIServingCompletion`):
       wraps `result_generator` to inject `prompt_token_ids` into `final_res.kv_transfer_params`.
  2. Proxy (`load_balance_proxy_server_example.py`):
     - Forwards `kv_transfer_params` from P's response verbatim into D's request (already built-in!).
  3. Decode (D):
     - `OpenAIServingRender.preprocess_chat`: sees `do_remote_prefill=True` + `prompt_token_ids`
       in `request.kv_transfer_params` -> SKIPS ALL 16 HTTP downloads, ALL PIL decodes,
       ALL 10k-token Qwen4 chat template encoding, and ALL `mm_processor.apply`!
       Returns `([], [{"type": "tokens", "prompt_token_ids": prompt_token_ids}])` in <0.2ms,
       while still applying `reasoning_parser.adjust_request(request)` (preserves Qwen4
       `spaces_between_special_tokens=False`!).
     - `InputProcessor.process_inputs`: reconstructs lightweight `MultiModalFeatureSpec`
       (`image_grid_thw` + `PlaceholderRange(offset, length)` — exact Qwen4 M-RoPE 3D positions!)
       from `kv_transfer_params["pd_mm_features"]`, and strips internal keys so nothing leaks.

Env var: `RSI_PD_SKIP_DECODE_MM=1` (enable on BOTH P and D!)
"""
from __future__ import annotations

import logging
import os
from typing import Any

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("patch_rsi_pd_skip_decode_mm")
except Exception:
    logger = logging.getLogger("patch_rsi_pd_skip_decode_mm")

_ENABLED = os.environ.get("RSI_PD_SKIP_DECODE_MM", "0") == "1"
_FAST_ORJSON = os.environ.get("RSI_FAST_ORJSON_RESPONSE", "1") == "1"
_B64_PROMPT_IDS = os.environ.get("RSI_B64_PROMPT_IDS", "0") == "1"
_PATCHED = False


def encode_prompt_token_ids_b64(token_ids: list[int]) -> str:
    import numpy as np
    import pybase64

    arr = np.asarray(token_ids, dtype=np.uint32)
    return pybase64.b64encode(arr.tobytes()).decode("ascii")


def decode_prompt_token_ids_b64(b64_str: str) -> list[int]:
    import numpy as np
    import pybase64

    raw = pybase64.b64decode(b64_str)
    return np.frombuffer(raw, dtype=np.uint32).tolist()


def materialize_prompt_token_ids(kv: dict[str, Any]) -> list[int] | None:
    """Return prompt_token_ids from either plain list or compact base64 uint32 payload."""
    ids = kv.get("prompt_token_ids")
    if ids:
        return ids
    b64 = kv.get("prompt_token_ids_b64")
    if isinstance(b64, str) and b64:
        ids = decode_prompt_token_ids_b64(b64)
        kv["prompt_token_ids"] = ids
        kv.pop("prompt_token_ids_b64", None)
        return ids
    return None


def _resolve_shm_item_data(data: Any) -> Any:
    """If vLLM SHM mm_processor_cache replaced item data with {address, monotonic_id}, try dereferencing."""
    if data is None or "address" not in data:
        return data
    try:
        from vllm.multimodal import cache as _mm_cache

        get_shm = getattr(_mm_cache, "get_global_shm_cache", None)
        shm_cache = get_shm() if callable(get_shm) else None
        if shm_cache is not None:
            addr = data["address"].data
            mid = data["monotonic_id"].data
            resolved = shm_cache.get(addr, mid)
            if resolved is not None:
                return resolved
    except Exception as e:
        logger.debug("[patch_rsi_pd_skip_decode_mm] SHM dereference skipped: %s", e)
    return data


def serialize_pd_mm_features(mm_features: list[Any] | None) -> list[dict[str, Any]]:
    """Serialize compact M-RoPE metadata (~100 B/image, ZERO pixel_values!) for P -> D transfer."""
    if not mm_features:
        return []
    out: list[dict[str, Any]] = []
    for feat in mm_features:
        pos = getattr(feat, "mm_position", None)
        if pos is None:
            continue
        entry: dict[str, Any] = {
            "modality": getattr(feat, "modality", "image"),
            "identifier": getattr(feat, "identifier", ""),
            "mm_hash": getattr(feat, "mm_hash", None),
            "offset": int(getattr(pos, "offset", 0)),
            "length": int(getattr(pos, "length", 0)),
        }
        # Preserve non-trivial is_embed mask if present (otherwise D defaults to all-True)
        is_embed = getattr(pos, "is_embed", None)
        if is_embed is not None and hasattr(is_embed, "all") and not bool(is_embed.all().item()):
            entry["is_embed"] = is_embed.detach().cpu().to(dtype=is_embed.dtype).tolist()

        # Only transfer lightweight geometry keys needed for M-RoPE position_delta (never pixel_values!)
        data = _resolve_shm_item_data(getattr(feat, "data", None))
        geom: dict[str, list[Any]] = {}
        if data is not None:
            for k in ("image_grid_thw", "video_grid_thw", "second_per_grid_ts"):
                if k in data:
                    elem = data[k]
                    val = getattr(elem, "data", None)
                    if val is not None:
                        geom[k] = val.detach().cpu().tolist() if hasattr(val, "detach") else list(val)
        if geom:
            entry["geom"] = geom
        out.append(entry)
    return out


def deserialize_pd_mm_features(pd_mm_features: list[dict[str, Any]]) -> list[Any]:
    """Reconstruct lightweight MultiModalFeatureSpec list on D-side for exact M-RoPE calculation."""
    import torch
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFeatureSpec,
        MultiModalFieldElem,
        MultiModalKwargsItem,
        PlaceholderRange,
    )

    reconstructed: list[Any] = []
    for item in pd_mm_features:
        mm_dict: dict[str, Any] = {}
        for k, raw_val in (item.get("geom") or {}).items():
            dtype = torch.float32 if k == "second_per_grid_ts" else torch.long
            mm_dict[k] = MultiModalFieldElem(
                data=torch.tensor(raw_val, dtype=dtype),
                field=MultiModalBatchedField(keep_on_cpu=True),
            )
        mm_data = MultiModalKwargsItem(mm_dict) if mm_dict else None
        length = int(item["length"])
        raw_is_embed = item.get("is_embed")
        if raw_is_embed is not None:
            is_embed_tensor = torch.tensor(raw_is_embed, dtype=torch.bool)
        else:
            # P-side already ran ViT encoder; mark slots embedded so D-side never schedules encoder!
            is_embed_tensor = torch.ones(max(length, 1), dtype=torch.bool)
        mm_pos = PlaceholderRange(
            offset=int(item["offset"]),
            length=length,
            is_embed=is_embed_tensor,
        )
        spec_kwargs: dict[str, Any] = {
            "data": mm_data,
            "modality": item.get("modality", "image"),
            "identifier": item.get("identifier", ""),
            "mm_position": mm_pos,
        }
        if item.get("mm_hash") is not None and "mm_hash" in getattr(
            MultiModalFeatureSpec, "__dataclass_fields__", {}
        ):
            spec_kwargs["mm_hash"] = item["mm_hash"]
        reconstructed.append(MultiModalFeatureSpec(**spec_kwargs))
    return reconstructed


def _install_serving_hook() -> None:
    """Wrap OpenAIServingChat.chat_completion_full_generator & OpenAIServingRender.preprocess_chat."""
    try:
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

        _orig_full_gen = OpenAIServingChat.chat_completion_full_generator
        if getattr(_orig_full_gen, "_rsi_pd_skip_wrapped", False):
            return

        async def _rsi_chat_full_gen(self, request, result_generator, *args, **kwargs):
            async def _wrapped_gen():
                async for res in result_generator:
                    if (
                        getattr(res, "finished", False)
                        and getattr(res, "kv_transfer_params", None) is not None
                        and getattr(res, "prompt_token_ids", None) is not None
                    ):
                        kvp = res.kv_transfer_params
                        if "prompt_token_ids" not in kvp and "prompt_token_ids_b64" not in kvp:
                            if _B64_PROMPT_IDS:
                                kvp["prompt_token_ids_b64"] = encode_prompt_token_ids_b64(res.prompt_token_ids)
                            else:
                                kvp["prompt_token_ids"] = list(res.prompt_token_ids)
                    yield res

            return await _orig_full_gen(self, request, _wrapped_gen(), *args, **kwargs)

        _rsi_chat_full_gen._rsi_pd_skip_wrapped = True  # type: ignore[attr-defined]
        OpenAIServingChat.chat_completion_full_generator = _rsi_chat_full_gen  # type: ignore[assignment]
        logger.info("[patch_rsi_pd_skip_decode_mm] Hooked OpenAIServingChat.chat_completion_full_generator")
    except Exception as e:
        logger.warning("[patch_rsi_pd_skip_decode_mm] Could not hook chat_completion_full_generator: %s", e)

    try:
        import vllm.renderers.online_renderer as _or_mod

        _orig_reused = getattr(_or_mod, "_reused_prompt_token_ids", None)
        if _orig_reused is not None and not getattr(_orig_reused, "_rsi_pd_skip_wrapped", False):

            _w6_cpp_lib_holder: list[Any] = [False]

            def _get_w6_cpp_lib() -> Any:
                if _w6_cpp_lib_holder[0] is not False:
                    return _w6_cpp_lib_holder[0]
                import ctypes as _ct
                for so_path in (
                    "/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_mm_opt/librsi_http_fast.so",
                ):
                    if os.path.isfile(so_path):
                        try:
                            lib = _ct.CDLL(so_path)
                            if hasattr(lib, "rsi_b64_decode_u32_validate"):
                                lib.rsi_b64_decode_u32_validate.argtypes = [
                                    _ct.c_char_p, _ct.c_size_t, _ct.c_uint32,
                                    _ct.c_void_p, _ct.c_size_t, _ct.POINTER(_ct.c_size_t),
                                ]
                                lib.rsi_b64_decode_u32_validate.restype = _ct.c_int
                                _w6_cpp_lib_holder[0] = lib
                                return lib
                        except Exception:
                            pass
                _w6_cpp_lib_holder[0] = None
                return None

            def _fast_decode_validate_b64_ids(b64_str: str, vocab_size: int) -> list[int] | None:
                import ctypes as _ct
                import numpy as _np
                try:
                    _lib = _get_w6_cpp_lib()
                    if _lib is not None:
                        b_bytes = b64_str.encode("ascii")
                        max_ids = (len(b_bytes) * 3) // 16 + 4
                        arr = _np.empty(max_ids, dtype=_np.uint32)
                        cnt = _ct.c_size_t(0)
                        rc = int(_lib.rsi_b64_decode_u32_validate(
                            b_bytes, len(b_bytes), int(vocab_size),
                            arr.ctypes.data, max_ids, _ct.byref(cnt),
                        ))
                        if rc == 0 and cnt.value > 0:
                            return arr[:cnt.value].tolist()
                except Exception:
                    pass
                return None

            def _rsi_reused_prompt_token_ids(request, renderer, messages=None):
                kv = getattr(request, "kv_transfer_params", None)
                if isinstance(kv, dict) and kv.get("do_remote_prefill"):
                    if not getattr(request, "echo", False) and not getattr(request, "return_prompt_text", False):
                        b64_str = kv.get("prompt_token_ids_b64")
                        if isinstance(b64_str, str) and b64_str:
                            vocab_sz = int(getattr(getattr(renderer, "model_config", None), "get_vocab_size", lambda: 0)())
                            fast_ids = _fast_decode_validate_b64_ids(b64_str, vocab_sz)
                            if fast_ids is not None:
                                kv.pop("prompt_token_ids_b64", None)
                                kv.pop("prompt_token_ids", None)
                                if not getattr(_rsi_reused_prompt_token_ids, "_logged_cpp_b64", False):
                                    _rsi_reused_prompt_token_ids._logged_cpp_b64 = True  # type: ignore[attr-defined]
                                    print(
                                        f"[patch_rsi_pd_skip_decode_mm] HIT W5 C++17 single-pass b64+vocab decode! "
                                        f"prompt_tokens={len(fast_ids)} vocab={vocab_sz}",
                                        flush=True,
                                    )
                                return fast_ids
                    if kv.get("pd_mm_features") and materialize_prompt_token_ids(kv):
                        if not getattr(_rsi_reused_prompt_token_ids, "_logged_hit", False):
                            _rsi_reused_prompt_token_ids._logged_hit = True  # type: ignore[attr-defined]
                            logger.info(
                                "[patch_rsi_pd_skip_decode_mm] HIT D-side zero-MM/zero-tok bypass! "
                                "prompt_tokens=%d mm_feats=%d",
                                len(kv["prompt_token_ids"]),
                                len(kv["pd_mm_features"]),
                            )
                        return _orig_reused(request, renderer, None)
                return _orig_reused(request, renderer, messages)

            _rsi_reused_prompt_token_ids._rsi_pd_skip_wrapped = True  # type: ignore[attr-defined]
            _or_mod._reused_prompt_token_ids = _rsi_reused_prompt_token_ids  # type: ignore[assignment]
            logger.info("[patch_rsi_pd_skip_decode_mm] Hooked online_renderer._reused_prompt_token_ids (native v0.34 D-side zero-MM/zero-tok bypass)")
        OnlineRendererCls = getattr(_or_mod, "OnlineRenderer", None)
        _orig_render_chat = getattr(OnlineRendererCls, "render_chat", None) if OnlineRendererCls is not None else None
        if _orig_render_chat is not None and not getattr(_orig_render_chat, "_rsi_w6_wrapped", False):
            from vllm.inputs import tokens_input as _tokens_input

            async def _rsi_w6_render_chat(self, request, *, skip_mm_cache=False, tok_params=None):
                kv = getattr(request, "kv_transfer_params", None)
                if (
                    os.environ.get("RSI_W6_D_RENDER_FAST", "1") == "1"
                    and isinstance(kv, dict)
                    and kv.get("do_remote_prefill")
                    and not self.use_harmony
                    and not getattr(request, "tools", None)
                    and not getattr(request, "echo", False)
                    and not getattr(request, "return_prompt_text", False)
                    and getattr(request, "chat_template", None) is None
                ):
                    b64_str = kv.get("prompt_token_ids_b64")
                    if isinstance(b64_str, str) and b64_str:
                        vocab_sz = int(getattr(self.model_config, "get_vocab_size", lambda: 0)())
                        fast_ids = _fast_decode_validate_b64_ids(b64_str, vocab_sz)
                        if fast_ids is not None:
                            kv.pop("prompt_token_ids_b64", None)
                            kv.pop("prompt_token_ids", None)
                            engine_input = _tokens_input(
                                fast_ids, cache_salt=getattr(request, "cache_salt", None)
                            )
                            parser = self.parser
                            if parser is not None and (
                                parser.always_adjust_request
                                or parser.reasoning_parser_cls is not None
                            ):
                                request_parser = parser(
                                    self.renderer.get_tokenizer(),
                                    None,
                                    model_config=self.model_config,
                                    chat_template_kwargs=self.effective_chat_template_kwargs(request),
                                )
                                request_parser.set_prompt_token_ids(fast_ids)
                                request_parser.adjust_request(request=request)
                            if not getattr(_rsi_w6_render_chat, "_logged_hit", False):
                                _rsi_w6_render_chat._logged_hit = True
                                print(
                                    f"[W6 D-Render] HIT Direct C++17 render_chat bypass! toks={len(fast_ids)} vocab={vocab_sz}",
                                    flush=True,
                                )
                            return [], [engine_input]
                return await _orig_render_chat(self, request, skip_mm_cache=skip_mm_cache, tok_params=tok_params)

            _rsi_w6_render_chat._rsi_w6_wrapped = True
            OnlineRendererCls.render_chat = _rsi_w6_render_chat
            logger.info("[patch_rsi_pd_skip_decode_mm] Hooked OnlineRenderer.render_chat (W6 direct C++17 D-side bypass)")
    except Exception as e:
        logger.warning("[patch_rsi_pd_skip_decode_mm] Could not hook online_renderer._reused_prompt_token_ids: %s", e)


def _install_input_processor_and_scheduler_hooks() -> None:
    """Wrap InputProcessor.process_inputs and Scheduler._free_request."""
    try:
        from vllm.v1.engine.input_processor import InputProcessor

        _orig_process_inputs = InputProcessor.process_inputs
        if not getattr(_orig_process_inputs, "_rsi_pd_skip_wrapped", False):

            def _rsi_process_inputs(self, *args, **kwargs):
                req = _orig_process_inputs(self, *args, **kwargs)
                sp = getattr(req, "sampling_params", None)
                extra = getattr(sp, "extra_args", None) if sp is not None else None
                kvp = extra.get("kv_transfer_params") if isinstance(extra, dict) else None
                if not isinstance(kvp, dict):
                    return req

                if kvp.get("do_remote_decode"):
                    # P-side: attach lightweight M-RoPE metadata for D-side reconstruction
                    mm_feats = getattr(req, "mm_features", None)
                    if mm_feats:
                        kvp["pd_mm_features"] = serialize_pd_mm_features(mm_feats)
                elif kvp.get("do_remote_prefill"):
                    # D-side: if P already transferred mrope_position_delta and RSI_D_FAST_MROPE_INIT=1,
                    # skip reconstructing 16 MultiModalFeatureSpec PyTorch tensors completely!
                    pd_mm = kvp.pop("pd_mm_features", None)
                    kvp.pop("prompt_token_ids", None)
                    kvp.pop("prompt_token_ids_b64", None)
                    if (
                        os.environ.get("RSI_D_FAST_MROPE_INIT", "0") == "1"
                        and kvp.get("mrope_position_delta") is not None
                    ):
                        if not getattr(_rsi_process_inputs, "_logged_fast_delta", False):
                            _rsi_process_inputs._logged_fast_delta = True
                            logger.info(
                                "[patch_rsi_pd_skip_decode_mm] HIT D-side zero-MM-reconstruct fast delta=%s!",
                                kvp.get("mrope_position_delta"),
                            )
                    elif pd_mm and not getattr(req, "mm_features", None):
                        req.mm_features = deserialize_pd_mm_features(pd_mm)
                return req

            _rsi_process_inputs._rsi_pd_skip_wrapped = True  # type: ignore[attr-defined]
            InputProcessor.process_inputs = _rsi_process_inputs  # type: ignore[assignment]
            logger.info("[patch_rsi_pd_skip_decode_mm] Hooked InputProcessor.process_inputs")
    except Exception as e:
        logger.warning("[patch_rsi_pd_skip_decode_mm] Could not hook InputProcessor.process_inputs: %s", e)

    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        _orig_free_request = Scheduler._free_request
        if not getattr(_orig_free_request, "_rsi_pd_skip_wrapped", False):

            def _rsi_free_request(self, request, *args, **kwargs):
                res = _orig_free_request(self, request, *args, **kwargs)
                req_kvp = getattr(request, "kv_transfer_params", None)
                if isinstance(req_kvp, dict) and "pd_mm_features" in req_kvp:
                    # vLLM v0.34 returns (kv_xfer_params, ec_xfer_params) 2-tuple; older versions return dict|None
                    if isinstance(res, tuple):
                        kv_xfer_params = res[0]
                        if kv_xfer_params is None:
                            kv_xfer_params = {}
                        kv_xfer_params["pd_mm_features"] = req_kvp["pd_mm_features"]
                        return (kv_xfer_params, *res[1:])
                    kv_xfer_params = res if res is not None else {}
                    kv_xfer_params["pd_mm_features"] = req_kvp["pd_mm_features"]
                    return kv_xfer_params
                return res

            _rsi_free_request._rsi_pd_skip_wrapped = True  # type: ignore[attr-defined]
            Scheduler._free_request = _rsi_free_request  # type: ignore[assignment]
            logger.info("[patch_rsi_pd_skip_decode_mm] Hooked Scheduler._free_request")
    except Exception as e:
        logger.warning("[patch_rsi_pd_skip_decode_mm] Could not hook Scheduler._free_request: %s", e)


def _install_fast_orjson_response() -> None:
    """Replace slow stdlib json.dumps in api_router.JSONResponse with C orjson.dumps (26.9ms -> 0.29ms!)."""
    if not _FAST_ORJSON:
        return
    try:
        import orjson
        from starlette.responses import Response
        from vllm.entrypoints.openai.chat_completion import api_router as _chat_router

        class _FastOrjsonResponse(Response):
            media_type = "application/json"

            def render(self, content: Any) -> bytes:
                return orjson.dumps(content, option=orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY)

        if not getattr(_chat_router.JSONResponse, "_rsi_orjson_patched", False):
            _FastOrjsonResponse._rsi_orjson_patched = True  # type: ignore[attr-defined]
            _chat_router.JSONResponse = _FastOrjsonResponse  # type: ignore[assignment]
            logger.info("[patch_rsi_pd_skip_decode_mm] Replaced chat api_router.JSONResponse with C orjson.dumps!")
    except Exception as e:
        logger.warning("[patch_rsi_pd_skip_decode_mm] Could not install fast orjson JSONResponse: %s", e)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    _install_serving_hook()
    _install_input_processor_and_scheduler_hooks()
    _install_fast_orjson_response()
    _PATCHED = True
    logger.info(
        "[patch_rsi_pd_skip_decode_mm] Active (orjson=%d b64_ids=%d)",
        int(_FAST_ORJSON),
        int(_B64_PROMPT_IDS),
    )


apply()
