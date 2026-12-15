"""RSI Worker Patch: Prefill MTP Cache-Only + Async Prefill MTP Stream (Scheme G).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` source).

On a disaggregated Prefill node (`is_kv_producer and not is_kv_consumer`), P never
verifies draft tokens — only MTP Layer 41's KV cache needs to be populated for
Mooncake RDMA transfer to D.

1. `RSI_PREFILL_MTP_CACHE_ONLY=1`:
   Passes `num_speculative_tokens=0` to `AscendTargetDependentARSpeculator.propose()`:
   - Runs `_prefill(..., skip_sample=True)` (populates MTP KV cache while skipping
     MTP `lm_head` + sampling!)
   - Skips `_run_multi_step_decode` (skips draft steps 2..K completely!)

2. `RSI_ASYNC_PREFILL_MTP=1` (Scheme G, requires `RSI_PREFILL_MTP_CACHE_ONLY=1`):
   - For long prefills (`num_tokens >= RSI_ASYNC_MTP_MIN_TOKENS`, default 1024),
     launches the 1-pass `propose(..., num_speculative_tokens=0)` on a dedicated
     background `torch.npu.Stream` after recording `main_ready` on the default stream.
   - Immediately returns pre-allocated `-1` draft tokens on the main stream so `y_0`
     D2H copy & HTTP SSE flush happen WITHOUT waiting ~16-22ms for MTP Layer 41!
   - Synchronizes `_mtp_done_event` at the start of the NEXT `execute_model` step
     on the main stream so back-to-back C=16 requests never race on shared buffers
     or HCCL, while Layer 41 finishes ~20-40ms BEFORE D pulls Layer 41 over Mooncake.

Env vars:
  - `RSI_PREFILL_MTP_CACHE_ONLY=1` (enable on P-only!)
  - `RSI_ASYNC_PREFILL_MTP=1` (enable async MTP stream on P-only!)
  - `RSI_ASYNC_MTP_MIN_TOKENS=1024`
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any

import torch
import torch.distributed as dist

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_PREFILL_MTP_CACHE_ONLY", "0") == "1"
_ASYNC_ENABLED = os.environ.get("RSI_ASYNC_PREFILL_MTP", "0") == "1"
_KV_STORE_ONLY_ENABLED = os.environ.get("RSI_MTP_KV_STORE_ONLY", "0") == "1"
_L39_ASYNC_AG_ENABLED = os.environ.get("RSI_L39_ASYNC_MTP_AG", "0") == "1"
_ASYNC_MIN_TOKENS = int(os.environ.get("RSI_ASYNC_MTP_MIN_TOKENS", "1024"))
_PATCHED = False

_ASYNC_MTP_STREAM: Any = None
_PENDING_MTP_EVENT: Any = None
_TLS = threading.local()

_L39_MTP_SP_BUF: torch.Tensor | None = None
_L39_REAL_MTP_BUF: torch.Tensor | None = None
_L39_MTP_SP_ROWS: int = 0
_L39_MTP_LOGGED: bool = False


def _set_p2p_async_mtp(active: bool) -> None:
    try:
        from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import set_async_mtp_active

        set_async_mtp_active(active)
    except Exception:
        pass


def _materialize_l39_mtp_buffer(num_tokens: int) -> None:
    """Gather saved Layer 39 SP-sharded multi_hidden [sp_rows, 8192] into real _mtp_hidden_buffer
    on _ASYNC_MTP_STREAM (completely off critical-path TTFT, 100% bit-exact!)."""
    global _L39_MTP_LOGGED
    if (
        not _L39_ASYNC_AG_ENABLED
        or _L39_MTP_SP_BUF is None
        or _L39_REAL_MTP_BUF is None
        or _L39_MTP_SP_ROWS <= 0
        or num_tokens <= 0
    ):
        return
    from vllm.distributed import get_tp_group
    from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather

    ws = int(get_tp_group().world_size)
    if _L39_MTP_SP_ROWS * ws < num_tokens:
        return
    gathered = sp_all_gather(_L39_MTP_SP_BUF[:_L39_MTP_SP_ROWS])[:num_tokens]
    _L39_REAL_MTP_BUF[:num_tokens].copy_(gathered)
    if not _L39_MTP_LOGGED:
        _L39_MTP_LOGGED = True
        logger.info(
            "[patch_rsi_prefill_mtp_cache_only] HIT Layer-39 Async multi_hidden AG! sp_rows=%d ws=%d num_tokens=%d (-4.6ms off TTFT!)",
            _L39_MTP_SP_ROWS,
            ws,
            num_tokens,
        )


def _install_l39_async_mtp_ag_hooks() -> None:
    """Defer Layer 39's 290MB [3584, 8192] multi_hidden AllGather + 5x TensorMove from BEFORE lm_head
    to _ASYNC_MTP_STREAM AFTER lm_head + y_0! 100% bit-exact, -4.6ms directly off critical-path TTFT."""
    if not _L39_ASYNC_AG_ENABLED:
        return
    try:
        from vllm.config.compilation import CompilationConfig
        from vllm.models.qwen4_exp.amd import model as upstream_model
        from vllm.utils.torch_utils import direct_register_custom_op

        op_full = "vllm::rsi_save_l39_mtp_sp"
        if op_full not in CompilationConfig._attention_ops:
            CompilationConfig._attention_ops.append(op_full)

        if not hasattr(torch.ops.vllm, "rsi_save_l39_mtp_sp"):
            def rsi_save_l39_mtp_sp(multi_hidden: torch.Tensor) -> None:
                global _L39_MTP_SP_BUF, _L39_MTP_SP_ROWS
                if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
                    return
                rows = int(multi_hidden.shape[0])
                cols = int(multi_hidden.shape[-1])
                if (
                    _L39_MTP_SP_BUF is None
                    or _L39_MTP_SP_BUF.shape[0] < rows
                    or _L39_MTP_SP_BUF.shape[1] != cols
                    or _L39_MTP_SP_BUF.dtype != multi_hidden.dtype
                    or _L39_MTP_SP_BUF.device != multi_hidden.device
                ):
                    _L39_MTP_SP_BUF = torch.empty(
                        (max(rows, 4096), cols),
                        dtype=multi_hidden.dtype,
                        device=multi_hidden.device,
                    )
                _L39_MTP_SP_BUF[:rows].copy_(multi_hidden)
                _L39_MTP_SP_ROWS = rows

            def rsi_save_l39_mtp_sp_fake(multi_hidden: torch.Tensor) -> None:
                return None

            direct_register_custom_op(
                op_name="rsi_save_l39_mtp_sp",
                op_func=rsi_save_l39_mtp_sp,
                fake_impl=rsi_save_l39_mtp_sp_fake,
            )

        ModelCls = upstream_model.Qwen4ExpModel
        CausalCls = upstream_model.Qwen4ExpForCausalLM
        orig_model_init = ModelCls.__init__
        if not getattr(orig_model_init, "_rsi_l39_async_wrapped", False):
            def _rsi_model_init(self: Any, *args: Any, **kwargs: Any) -> None:
                global _L39_REAL_MTP_BUF
                orig_model_init(self, *args, **kwargs)
                vllm_cfg = kwargs.get("vllm_config") or (args[0] if args else None)
                kv_cfg = getattr(vllm_cfg, "kv_transfer_config", None)
                is_pure_producer = bool(
                    kv_cfg is not None
                    and getattr(kv_cfg, "is_kv_producer", False)
                    and not getattr(kv_cfg, "is_kv_consumer", False)
                )
                if (
                    is_pure_producer
                    and getattr(self, "use_hc_sequence_parallel", False)
                    and getattr(self, "_mtp_hidden_buffer", None) is not None
                    and getattr(self, "hyper_connection_mixer", None) is not None
                ):
                    _L39_REAL_MTP_BUF = self._mtp_hidden_buffer
                    self._rsi_real_mtp_hidden_buffer = self._mtp_hidden_buffer
                    # Hide buffer from Qwen4ExpModel.forward so it ONLY all-gathers sample_hidden_states [T/4, 2048]!
                    self._mtp_hidden_buffer = None
                    final_mixer = self.hyper_connection_mixer
                    orig_cam = final_mixer.combine_and_mix

                    def _rsi_final_combine_and_mix(h, bo, inj):
                        multi_h, sample_h, out_inj = orig_cam(h, bo, inj)
                        torch.ops.vllm.rsi_save_l39_mtp_sp(multi_h)
                        return multi_h, sample_h, out_inj

                    final_mixer.combine_and_mix = _rsi_final_combine_and_mix
                    logger.info(
                        "[patch_rsi_prefill_mtp_cache_only] ARMED Layer-39 Async multi_hidden AG! (deferred [T/4,8192] AG to _ASYNC_MTP_STREAM)"
                    )

            _rsi_model_init._rsi_l39_async_wrapped = True  # type: ignore[attr-defined]
            ModelCls.__init__ = _rsi_model_init  # type: ignore[method-assign]

        orig_get_mtp = CausalCls.get_mtp_target_hidden_states
        if not getattr(orig_get_mtp, "_rsi_l39_async_wrapped", False):
            def _rsi_get_mtp_target_hidden_states(self: Any):
                real_buf = getattr(self.model, "_rsi_real_mtp_hidden_buffer", None)
                if real_buf is not None:
                    return real_buf
                return orig_get_mtp(self)

            _rsi_get_mtp_target_hidden_states._rsi_l39_async_wrapped = True  # type: ignore[attr-defined]
            CausalCls.get_mtp_target_hidden_states = _rsi_get_mtp_target_hidden_states  # type: ignore[method-assign]
    except Exception as e:
        logger.warning("[patch_rsi_prefill_mtp_cache_only] Failed to install L39 async MTP AG hooks: %s", e)


def _wait_pending_mtp() -> None:
    global _PENDING_MTP_EVENT
    evt = _PENDING_MTP_EVENT
    if evt is not None:
        _PENDING_MTP_EVENT = None
        # Host-sync BEFORE next execute_model overwrites shared static input_batch/slot_mapping/hidden_states
        # buffers on CPU (zero cost on C=1 since evt finished seconds ago; fixes C=16 buffer race & MTP=49.5%!).
        evt.synchronize()


def _install_execute_model_sync_hook() -> None:
    if not _ASYNC_ENABLED:
        return
    hooked_classes: set[type] = set()
    for mod_name, cls_name in (
        ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner"),
        ("vllm_ascend.worker.v2.model_runner", "AscendModelRunner"),
        ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None or cls in hooked_classes:
                continue
            orig_exec = getattr(cls, "execute_model", None)
            if orig_exec is None or getattr(orig_exec, "_rsi_async_mtp_sync_wrapped", False):
                continue

            def _make_wrapped(orig_fn):
                def _rsi_execute_model(self: Any, *args: Any, **kwargs: Any):
                    _wait_pending_mtp()
                    return orig_fn(self, *args, **kwargs)

                _rsi_execute_model._rsi_async_mtp_sync_wrapped = True  # type: ignore[attr-defined]
                return _rsi_execute_model

            cls.execute_model = _make_wrapped(orig_exec)
            hooked_classes.add(cls)
            logger.info("[patch_rsi_prefill_mtp_cache_only] Hooked %s.execute_model for async MTP sync", cls_name)
        except Exception as e:
            logger.debug("[patch_rsi_prefill_mtp_cache_only] Skip hook %s.%s: %s", mod_name, cls_name, e)


def _install_mtp_kv_store_only_hooks() -> None:
    """When `RSI_MTP_KV_STORE_ONLY=1` on pure Prefill (`skip_sample=True`):
    1. MTP `eh_proj` uses single packed `all_to_all_single` SP-sharding (`-3.6ms`, bit-exact!)
    2. MTP Layer 41 QSA stores ALL KV caches (`compressed_key_cache`, `raw_key_cache`,
       `rope_position_cache`, `main_key_cache`, `main_value_cache`) and saves to Mooncake,
       then SKIPS dead `LightningIndexerV2` + `GBSA` + `MTP MoE` + final `all_gather(10240)`
       (`-16.5ms`, 100% bit-exact KV cache for Decode!).
    """
    if not _KV_STORE_ONLY_ENABLED:
        return
    try:
        import vllm_ascend.models.qwen4_exp.mtp as _mtp_mod
        import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod
        from vllm.distributed import get_pp_group, get_tp_group
        from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

        # 1. Skip LightningIndexerV2 + Index AG when MTP KV-store-only is active
        orig_select = _qsa_mod.AscendQSAIndexer._select
        if not getattr(orig_select, "_rsi_mtp_kv_only_wrapped", False):
            def _rsi_select_mtp_kv_only(self: Any, query: torch.Tensor, metadata: Any, out: torch.Tensor | None, *args: Any, **kwargs: Any):
                if getattr(_TLS, "mtp_kv_store_only", False) and out is not None:
                    return out
                return orig_select(self, query, metadata, out, *args, **kwargs)

            _rsi_select_mtp_kv_only._rsi_mtp_kv_only_wrapped = True  # type: ignore[attr-defined]
            _qsa_mod.AscendQSAIndexer._select = _rsi_select_mtp_kv_only  # type: ignore[method-assign]

        # 2. Skip QSP + QsaUnionInputs + GBSA when MTP KV-store-only is active
        # (do_kv_cache_update ALREADY ran before impl.forward; maybe_save_kv_layer_to_connector runs right after!)
        orig_impl_fwd = _qsa_mod.AscendQSAImpl.forward
        if not getattr(orig_impl_fwd, "_rsi_mtp_kv_only_wrapped", False):
            def _rsi_impl_fwd_mtp_kv_only(self: Any, layer: Any, query: Any, kv_cache: Any, attn_metadata: Any, output: torch.Tensor, *args: Any, **kwargs: Any):
                if getattr(_TLS, "mtp_kv_store_only", False):
                    return output
                return orig_impl_fwd(self, layer, query, kv_cache, attn_metadata, output, *args, **kwargs)

            _rsi_impl_fwd_mtp_kv_only._rsi_mtp_kv_only_wrapped = True  # type: ignore[attr-defined]
            _qsa_mod.AscendQSAImpl.forward = _rsi_impl_fwd_mtp_kv_only  # type: ignore[method-assign]

        # 3. MTP KV-store-only forward helper (invoked DIRECTLY from _rsi_run_model_kv_only —
        #    NEVER mutates @support_torch_compile PredCls.forward so AOT compile stays clean
        #    and compiled FX graph can NEVER bypass our early exit!)
        logged_mtp_early = [False]

        def _rsi_mtp_fwd_kv_only(
            self: Any,
            input_ids: torch.Tensor | None,
            positions: torch.Tensor,
            hidden_states: torch.Tensor | None = None,
            intermediate_tensors: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            spec_step_idx: int = 0,
        ):
            hc_count = self.hc_count
            hidden_size = self.hidden_size
            if positions.ndim > 1:
                positions = positions[0]
            num_tokens = int(hidden_states.shape[0])
            current_step_idx = spec_step_idx % self.num_mtp_layers
            layer = self.layers[current_step_idx]

            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            inputs_embeds_norm = self.pre_fc_norm_embedding(inputs_embeds)
            h_norm = self.pre_fc_norm_hidden(hidden_states.view(num_tokens, hc_count, hidden_size).flatten(-2))

            tp_grp = get_tp_group()
            ws = tp_grp.world_size
            use_a2a_eh = (
                self.use_hc_sequence_parallel
                and ws > 1
                and num_tokens >= 64
                and hasattr(self.fc_embedding, "quant_method")
                and hasattr(self.fc_hidden, "quant_method")
                and getattr(self.fc_embedding, "gather_output", False)
                and getattr(self.fc_hidden, "gather_output", False)
            )

            if use_a2a_eh:
                # Single packed all_to_all_single for fc_embedding + fc_hidden: 4x smaller HCCL volume!
                local_e = self.fc_embedding.quant_method.apply(self.fc_embedding, inputs_embeds_norm, bias=None)
                local_h = self.fc_hidden.quant_method.apply(
                    self.fc_hidden, h_norm.view(num_tokens * hc_count, hidden_size), bias=None
                )
                col_part = int(local_e.shape[-1])
                padded_t = ((num_tokens + ws - 1) // ws) * ws
                local_t = padded_t // ws
                send_buf = torch.empty((padded_t, hc_count + 1, col_part), dtype=local_e.dtype, device=local_e.device)
                send_buf[:num_tokens, 0].copy_(local_e)
                send_buf[:num_tokens, 1:].copy_(local_h.view(num_tokens, hc_count, col_part))
                if padded_t > num_tokens:
                    send_buf[num_tokens:].zero_()
                recv_buf = torch.empty((ws, local_t, hc_count + 1, col_part), dtype=local_e.dtype, device=local_e.device)
                dist.all_to_all_single(recv_buf, send_buf.view(ws, local_t, hc_count + 1, col_part), group=tp_grp.device_group)
                merged = recv_buf.permute(1, 2, 0, 3).reshape(local_t, hc_count + 1, hidden_size)
                hidden_sp = (merged[:, :1, :] + merged[:, 1:, :]).reshape(local_t, hc_count * hidden_size)
            else:
                emb_proj = self.fc_embedding(inputs_embeds_norm)
                h_proj = self.fc_hidden(h_norm.view(num_tokens * hc_count, hidden_size)).view(
                    num_tokens, hc_count, hidden_size
                )
                hidden_full = (emb_proj.unsqueeze(-2) + h_proj).flatten(-2)
                hidden_sp = sp_shard(hidden_full) if self.use_hc_sequence_parallel else hidden_full

            if not logged_mtp_early[0]:
                logged_mtp_early[0] = True
                logger.info(
                    "[patch_rsi_prefill_mtp_cache_only] HIT DIRECT MTP KV-Store-Only Early Exit! T=%d a2a_eh=%s (skips Indexer/GBSA/MoE/FinalAG -17.7ms!)",
                    num_tokens,
                    use_a2a_eh,
                )

            # Run ONLY Layer 41 attn HC mix + self_attn (writes & saves ALL MTP KV caches!)
            _, block_input, _ = layer.attn_hyper_connection.mix(hidden_sp)
            if layer.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            layer.self_attn(hidden_states=block_input, positions=positions)
            # Return lightweight dummy tensors — skip_sample=True immediately discards them!
            return hidden_sp[:1, :hidden_size], hidden_sp[:1]

        # 4. Hook _prefill and _run_model to execute _rsi_mtp_fwd_kv_only DIRECTLY inside set_forward_context!
        from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
            AscendTargetDependentARSpeculator,
        )

        orig_prefill = AscendTargetDependentARSpeculator._prefill
        if not getattr(orig_prefill, "_rsi_mtp_kv_only_wrapped", False):
            def _rsi_prefill_kv_only(
                self: Any,
                num_reqs: int,
                num_tokens: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any,
                cudagraph_runtime_mode: Any = None,
                mm_inputs: Any = None,
                skip_sample: bool = False,
            ):
                if getattr(_TLS, "mtp_kv_store_only", False) and not torch.npu.is_current_stream_capturing():
                    from vllm.config import CUDAGraphMode

                    cudagraph_runtime_mode = CUDAGraphMode.NONE
                return orig_prefill(
                    self,
                    num_reqs,
                    num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp,
                    cudagraph_runtime_mode,
                    mm_inputs,
                    skip_sample,
                )

            _rsi_prefill_kv_only._rsi_mtp_kv_only_wrapped = True  # type: ignore[attr-defined]
            AscendTargetDependentARSpeculator._prefill = _rsi_prefill_kv_only  # type: ignore[method-assign]

        orig_run_model = AscendTargetDependentARSpeculator._run_model
        if not getattr(orig_run_model, "_rsi_mtp_kv_only_wrapped", False):
            def _rsi_run_model_kv_only(
                self: Any,
                num_tokens: int,
                attn_metadata: Any,
                slot_mappings: Any,
                num_tokens_across_dp: Any,
                cudagraph_runtime_mode: Any = None,
                mm_inputs: Any = None,
            ):
                inner_mtp = getattr(self.model, "model", None)
                if (
                    getattr(_TLS, "mtp_kv_store_only", False)
                    and not torch.npu.is_current_stream_capturing()
                    and inner_mtp is not None
                    and hasattr(inner_mtp, "fc_embedding")
                    and hasattr(inner_mtp, "fc_hidden")
                    and hasattr(inner_mtp, "layers")
                    and get_pp_group().is_last_rank
                ):
                    from vllm.config import CUDAGraphMode
                    from vllm.forward_context import BatchDescriptor, set_forward_context

                    input_buffers = self.input_buffers
                    is_padding = None
                    if self.pcp_manager is not None:
                        input_buffers, is_padding = self.pcp_manager.get_draft_input_buffers(
                            self.input_buffers, num_tokens
                        )
                    batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
                    with set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        num_tokens_across_dp=num_tokens_across_dp,
                        slot_mapping=slot_mappings,
                        batch_descriptor=batch_descriptor,
                        is_padding=is_padding,
                    ):
                        inputs_embeds = None
                        if self.supports_mm_inputs and self.inputs_embeds is not None:
                            mm_embeds, is_mm_embed = mm_inputs or (None, None)
                            num_input_tokens = (
                                is_mm_embed.shape[0] if is_mm_embed is not None else num_tokens
                            )
                            self.inputs_embeds[:num_input_tokens] = self.model.embed_input_ids(
                                input_buffers.input_ids[:num_input_tokens],
                                multimodal_embeddings=mm_embeds,
                                is_multimodal=is_mm_embed,
                            )
                            inputs_embeds = self.inputs_embeds[:num_tokens]
                        return _rsi_mtp_fwd_kv_only(
                            inner_mtp,
                            input_buffers.input_ids[:num_tokens],
                            input_buffers.positions[:num_tokens],
                            hidden_states=self.hidden_states[:num_tokens],
                            inputs_embeds=inputs_embeds,
                        )
                if cudagraph_runtime_mode is None:
                    return orig_run_model(
                        self,
                        num_tokens,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp=num_tokens_across_dp,
                        mm_inputs=mm_inputs,
                    )
                return orig_run_model(
                    self,
                    num_tokens,
                    attn_metadata,
                    slot_mappings,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    mm_inputs=mm_inputs,
                )

            _rsi_run_model_kv_only._rsi_mtp_kv_only_wrapped = True  # type: ignore[attr-defined]
            AscendTargetDependentARSpeculator._run_model = _rsi_run_model_kv_only  # type: ignore[method-assign]

        logger.info("[patch_rsi_prefill_mtp_cache_only] Installed MTP KV-Store-Only Early Exit + _run_model PIECEWISE bypass + packed all_to_all eh_proj hooks")
    except Exception as e:
        logger.warning("[patch_rsi_prefill_mtp_cache_only] Failed to install MTP KV-Store-Only hooks: %s", e)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
            AscendTargetDependentARSpeculator,
        )

        orig_propose = AscendTargetDependentARSpeculator.propose
        if getattr(orig_propose, "_rsi_mtp_cache_only_wrapped", False):
            return

        _install_execute_model_sync_hook()
        _install_mtp_kv_store_only_hooks()
        _install_l39_async_mtp_ag_hooks()

        logged_hit = [False]
        logged_async_hit = [False]

        def _rsi_propose_cache_only(self: Any, *args: Any, **kwargs: Any):
            global _ASYNC_MTP_STREAM, _PENDING_MTP_EVENT
            dummy_run = kwargs.get("dummy_run", False)
            is_profile = kwargs.get("is_profile", False)
            if not dummy_run and not is_profile:
                kv_cfg = getattr(getattr(self, "vllm_config", None), "kv_transfer_config", None)
                is_pure_producer = bool(
                    kv_cfg is not None
                    and getattr(kv_cfg, "is_kv_producer", False)
                    and not getattr(kv_cfg, "is_kv_consumer", False)
                )
                if is_pure_producer:
                    if not logged_hit[0]:
                        logged_hit[0] = True
                        logger.info(
                            "[patch_rsi_prefill_mtp_cache_only] HIT pure-producer MTP cache-only "
                            "(num_speculative_tokens=0 -> skip_sample=True, skip multi-step decode, async=%s)",
                            _ASYNC_ENABLED,
                        )
                    kwargs["num_speculative_tokens"] = 0

                    # Scheme G: Launch long-prefill MTP Layer 41 on dedicated background NPU stream!
                    input_batch = args[0] if args else kwargs.get("input_batch")
                    num_tokens = int(getattr(input_batch, "num_tokens", 0) or 0)
                    num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
                    if (
                        _ASYNC_ENABLED
                        and num_tokens >= _ASYNC_MIN_TOKENS
                        and num_reqs > 0
                        and not torch.npu.is_current_stream_capturing()
                    ):
                        if _ASYNC_MTP_STREAM is None:
                            _ASYNC_MTP_STREAM = torch.npu.Stream(device=self.device)
                        if not logged_async_hit[0]:
                            logged_async_hit[0] = True
                            logger.info(
                                "[patch_rsi_prefill_mtp_cache_only] HIT Async Prefill MTP Stream! num_tokens=%d num_reqs=%d",
                                num_tokens,
                                num_reqs,
                            )
                        main_stream = torch.npu.current_stream()
                        main_ready = main_stream.record_event()
                        with torch.npu.stream(_ASYNC_MTP_STREAM):
                            _ASYNC_MTP_STREAM.wait_event(main_ready)
                            prev_kv_only = getattr(_TLS, "mtp_kv_store_only", False)
                            _TLS.mtp_kv_store_only = _KV_STORE_ONLY_ENABLED
                            _set_p2p_async_mtp(True)
                            try:
                                _materialize_l39_mtp_buffer(num_tokens)
                                orig_propose(self, *args, **kwargs)
                            finally:
                                _set_p2p_async_mtp(False)
                                _TLS.mtp_kv_store_only = prev_kv_only
                            _PENDING_MTP_EVENT = _ASYNC_MTP_STREAM.record_event()
                        # Return pre-allocated -1 draft tensor on main stream immediately (no wait for MTP!)
                        # Match self.req_states.draft_tokens dtype (int64 in vLLM v0.34!)
                        target_dtype = getattr(getattr(self, "draft_tokens", None), "dtype", torch.int64)
                        neg1 = getattr(self, "_rsi_neg1_draft", None)
                        num_steps = int(getattr(self, "num_speculative_steps", 3) or 3)
                        if neg1 is None or neg1.shape[0] < num_reqs or neg1.shape[1] != num_steps or neg1.dtype != target_dtype:
                            neg1 = torch.full(
                                (max(num_reqs, 32), num_steps),
                                -1,
                                dtype=target_dtype,
                                device=self.device,
                            )
                            self._rsi_neg1_draft = neg1
                        return neg1[:num_reqs]

                    prev_kv_only = getattr(_TLS, "mtp_kv_store_only", False)
                    _TLS.mtp_kv_store_only = _KV_STORE_ONLY_ENABLED
                    try:
                        _materialize_l39_mtp_buffer(num_tokens)
                        return orig_propose(self, *args, **kwargs)
                    finally:
                        _TLS.mtp_kv_store_only = prev_kv_only

            return orig_propose(self, *args, **kwargs)

        _rsi_propose_cache_only._rsi_mtp_cache_only_wrapped = True  # type: ignore[attr-defined]
        AscendTargetDependentARSpeculator.propose = _rsi_propose_cache_only  # type: ignore[method-assign]
        _PATCHED = True
        logger.info("[patch_rsi_prefill_mtp_cache_only] Installed P-side MTP cache-only patch (async=%s)", _ASYNC_ENABLED)
    except Exception as e:
        logger.warning("[patch_rsi_prefill_mtp_cache_only] Failed to install: %s", e)


apply()
