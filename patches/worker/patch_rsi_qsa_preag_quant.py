"""RSI Worker Patch: 100%-Lossless QSA Pre-AG Dynamic Quant + Shared PreparedLinearInput.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Why this delivers a pure, 100%-lossless speedup across all 10 QSA layers on Ascend 910B1 TP=4:
  In Qwen4-35B-A3B-w4a8, EVERY consumer of `hidden_states` inside QSA attention is W8A8_DYNAMIC:
    - `self_attn.qkv_proj` (q_proj, k_proj, v_proj): W8A8_DYNAMIC
    - `self_attn.indexer.index_qk_proj`: W8A8_DYNAMIC
  Previously (with FlashComm1 + INT8 AG):
    1. `sp_all_gather(block_input_local [3584, 2048])` ran:
       LpNormV2 + dist.all_reduce(MAX) + npu_quantize + AG(INT8) + npu_anti_quant(14336 rows -> 58 MB!)
    2. `qkv_proj` immediately ran `npu_dynamic_quant(14336 rows)` (58 MB read + 29 MB write!)
    3. `index_qk_proj` immediately ran `npu_dynamic_quant(14336 rows)` A SECOND TIME (58 MB + 29 MB!)
  With this patch:
    1. Quantize ONCE on 1/4 sharded `block_input_local [3584, 2048]` via `npu_dynamic_quant`.
    2. 4KB-aligned `sp_all_gather(q_local)` + tiny `sp_all_gather(scale_local)` (56 KB).
    3. Feed `PreparedLinearInput(q_act, s_act, bf16)` DIRECTLY into BOTH `qkv_proj` (inside
       PIECEWISE ACLGraph!) AND `index_qk_proj` (via `rsi_qsa_prepare_prepared_with_output`)!
  Result per 14k prefill:
    - Eliminates 10x LpNormV2, 10x all_reduce(MAX), 10x npu_quantize, 10x full npu_anti_quant (580 MB),
      AND 10x + 3/4 of 10x full npu_dynamic_quant (~1.0 GB)!
    - Mathematically BIT-EXACT identical to BF16 AllGather + W8A8_DYNAMIC (higher precision than INT8 AG!).
    - Keeps `qkv_proj` and `o_proj` cleanly inside PIECEWISE ACLGraph (unlike QSA_HOTPATH).

Env vars:
  - `RSI_QSA_PREAG_QUANT=1`: enable QSA Pre-AG Dynamic Quant + Shared PreparedLinearInput
  - `RSI_QSA_ASCENDC_SIGMOID_MUL=1`: also replace `out * sigmoid(gate)` with AscendC `qsa_gate_sigmoid_mul`
"""
from __future__ import annotations

import logging
import os
from typing import Any

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_QSA_PREAG_QUANT", "0") == "1"
_ASCENDC_SIGMUL = os.environ.get("RSI_QSA_ASCENDC_SIGMOID_MUL", "0") == "1"
_HC_MIX_QUANT = os.environ.get("RSI_HC_MIX_QUANT", "0") == "1"
_FUSE_RS_HC = os.environ.get("RSI_FUSE_RS_HC", "0") == "1"
_GDN_W8A8 = os.environ.get("RSI_GDN_W8A8", "0") == "1"
_P2P_HCCS = os.environ.get("RSI_P2P_HCCS", "0") == "1"
_FUSE_HC_AG = os.environ.get("RSI_FUSE_HC_AG", "0") == "1"
_FUSE_MOE_RS_HC = os.environ.get("RSI_FUSE_MOE_RS_HC", "0") == "1"
_OVERLAP_SHARED_EXPERT = os.environ.get("RSI_OVERLAP_SHARED_EXPERT", "0") == "1"
_QSA_OVERLAP_QKV_INDEXER = os.environ.get("RSI_QSA_OVERLAP_QKV_INDEXER", "0") == "1"
_MERGED_SE_ROUTER = os.environ.get("RSI_MERGED_SE_ROUTER_GEMM", "0") == "1"
_PATCHED = False

_MOE_FUSED_REGISTRY: dict[str, tuple[Any, Any, torch.Tensor, float, int]] = {}
_SE_AUX_STREAM: Any = None
_SE_EVENTS: dict[str, tuple[Any, Any]] = {}
_QSA_AUX_STREAM: Any = None
_QSA_EVENTS: dict[str, tuple[Any, Any]] = {}


def _get_se_aux_stream():
    global _SE_AUX_STREAM
    if _SE_AUX_STREAM is None:
        _SE_AUX_STREAM = torch.npu.Stream()
    return _SE_AUX_STREAM


def _get_se_events(key: str):
    ev = _SE_EVENTS.get(key)
    if ev is None:
        ev = (torch.npu.Event(), torch.npu.Event())
        _SE_EVENTS[key] = ev
    return ev


def _get_qsa_aux_stream():
    global _QSA_AUX_STREAM
    if _QSA_AUX_STREAM is None:
        _QSA_AUX_STREAM = torch.npu.Stream()
    return _QSA_AUX_STREAM


def _get_qsa_events(key: str):
    ev = _QSA_EVENTS.get(key)
    if ev is None:
        ev = (torch.npu.Event(), torch.npu.Event())
        _QSA_EVENTS[key] = ev
    return ev


def _register_custom_op() -> None:
    from vllm.config.compilation import CompilationConfig
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm.models.qwen4_exp.amd.qsa import _resolve_layer_name
    from vllm_ascend.quantization.methods.base import PreparedLinearInput

    for op_full in ("vllm::rsi_qsa_prepare_prepared_with_output",):
        if op_full not in CompilationConfig._attention_ops:
            CompilationConfig._attention_ops.append(op_full)

    if not hasattr(torch.ops.vllm, "rsi_qsa_prepare_prepared_with_output"):
        logged_qsa_ov = [False]

        def rsi_qsa_prepare_prepared_with_output(
            q_int8: torch.Tensor,
            s_fp32: torch.Tensor,
            positions: torch.Tensor,
            qkv: torch.Tensor,
            output: torch.Tensor,
            gate: torch.Tensor,
            layer_name: str,
        ) -> None:
            resolved = _resolve_layer_name(layer_name)
            fc = get_forward_context()
            layer = fc.no_compile_layers[resolved]
            prepared = PreparedLinearInput(q_int8, s_fp32, output.dtype)

            # 2-Stream QSA Overlap mode (triggered when qkv is 1D sentinel from _QSA_OVERLAP_QKV_INDEXER=1)
            if _QSA_OVERLAP_QKV_INDEXER and qkv.ndim == 1:
                metadata = fc.attn_metadata
                if isinstance(metadata, list):
                    metadata = metadata[0]
                if not isinstance(metadata, dict):
                    output.zero_()
                    gate.zero_()
                    return

                main_metadata = metadata[layer.layer_name]
                side_metadata = metadata[layer.indexer.raw_key_cache.prefix]
                num_tokens = int(main_metadata.num_actual_tokens)

                mtp_skip = False
                try:
                    from vllm_ascend.patch.worker import patch_rsi_prefill_mtp_cache_only as _pmtp

                    mtp_skip = bool(getattr(_pmtp._TLS, "mtp_kv_store_only", False))
                except Exception:
                    pass

                pcp_context = getattr(side_metadata, "pcp_context", None)
                if (
                    num_tokens >= 1024
                    and pcp_context is None
                    and not mtp_skip
                    and not torch.npu.is_current_stream_capturing()
                ):
                    from vllm_ascend.models.qwen4_exp.qsa import (
                        attention_transfer_window,
                        maybe_save_kv_layer_to_connector,
                        wait_for_kv_layer_from_connector,
                    )

                    wait_for_kv_layer_from_connector(layer.layer_name)
                    if side_metadata.num_actual_tokens != num_tokens:
                        raise RuntimeError("QSA main and side metadata token counts disagree")

                    main_s = torch.npu.current_stream()
                    aux_s = _get_qsa_aux_stream()
                    ev_fork, ev_join = _get_qsa_events(resolved)
                    slot_map = main_metadata.slot_mapping

                    ev_fork.record(main_s)
                    q_int8.record_stream(aux_s)
                    s_fp32.record_stream(aux_s)

                    # Branch A on aux_stream: PURE AICube qkv_proj ONLY (ZERO AIVector -> ZERO AIV||AIV contention!)
                    with torch.npu.stream(aux_s):
                        aux_s.wait_event(ev_fork)
                        qkv_real = layer.qkv_proj.quant_method.apply(layer.qkv_proj, prepared)
                        ev_join.record(aux_s)

                    # Branch B on main_stream: full Indexer (idx_proj + RoPE + LightningIndexerV2 + Zigzag AG + QsaUnionInputs)
                    selected = layer.indexer(
                        q_int8,
                        positions,
                        layer.topk_indices_buffer[:num_tokens],
                        attn=layer,  # type: ignore[call-arg]
                        prepared_input=prepared,
                        main_key=None,
                        main_value=None,
                        main_key_cache=None,
                        main_value_cache=None,
                        main_slot_mapping=None,
                        main_source_row_map=None,
                        projected_index_query=None,
                        projected_index_key=None,
                        indexer_pcp_payload=None,
                    )[0]
                    if selected.shape != (num_tokens, layer.indexer.output_width):
                        raise RuntimeError("QSA indexer returned an invalid selection shape")

                    main_s.wait_event(ev_join)
                    qkv_real.record_stream(main_s)

                    # Now run AIVector split_qkv_rmsnorm_mrope_gate + main KV store + GBSA cleanly on main_stream!
                    q, k, v, _ = layer._project_qkv_gate(qkv_real, positions, gate_out=gate)
                    query = q.view(-1, layer.num_heads, layer.head_dim)
                    key = k.view(-1, layer.num_kv_heads, layer.head_dim)
                    value = v.view(-1, layer.num_kv_heads, layer.head_dim)
                    layer.impl.do_kv_cache_update(layer, key, value, layer.kv_cache, slot_map)

                    with attention_transfer_window():
                        layer.impl.forward(
                            layer,
                            query,
                            layer.kv_cache,
                            main_metadata,
                            output,
                            token_to_req=side_metadata.token_to_req,
                            logical_positions=side_metadata.logical_positions,
                            seq_lens=side_metadata.seq_lens,
                        )
                    maybe_save_kv_layer_to_connector(layer.layer_name, list(layer.kv_cache))
                    if not logged_qsa_ov[0]:
                        logged_qsa_ov[0] = True
                        logger.info(
                            "[patch_rsi_qsa_preag_quant] HIT Pure-Cube 2-Stream QSA Overlap (qkv_proj Cube || Indexer)! T=%d layer=%s",
                            num_tokens,
                            resolved,
                        )
                    return

                qkv = layer.qkv_proj.quant_method.apply(layer.qkv_proj, prepared)

            layer._run_qsa(
                q_int8,
                positions,
                None,
                None,
                None,
                output,
                qkv=qkv,
                gate=gate,
                prepared_input=prepared,
            )

        direct_register_custom_op(
            op_name="rsi_qsa_prepare_prepared_with_output",
            op_func=rsi_qsa_prepare_prepared_with_output,
            mutates_args=["output", "gate"],
        )

    # NOTE: Intentionally NOT added to CompilationConfig._attention_ops (just like ascend_moe_forward_shared_sp)!
    # Dynamo treats it as ONE opaque node (zero _EXTRA_CTX/zmq guard tracing), and PIECEWISE ACLGraph
    # captures ALL 36 layers natively with ZERO extra graph breaks and ZERO Python eager IDLE bubbles!
    if not hasattr(torch.ops.vllm, "rsi_moe_fused_rs_hc"):
        from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones

        logged_moe_fused = [False]
        logged_se_ov = [False]
        logged_merged_se = [False]

        def rsi_moe_fused_rs_hc(
            block_input: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            comb_out: torch.Tensor,
            norm_out: torch.Tensor,
            layer_key: str,
        ) -> None:
            exp, re_obj, gamma_p1, eps_v, hc_cnt = _MOE_FUSED_REGISTRY[layer_key]
            with exp._sequence_parallel_context():
                ev_join = None
                mw = getattr(exp, "_rsi_merged_se_w_nz", None) if _MERGED_SE_ROUTER else None
                if (
                    mw is not None
                    and not _OVERLAP_SHARED_EXPERT
                    and block_input.dtype == torch.bfloat16
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "se_swiglu_gate_split")
                ):
                    inter_d = int(exp._rsi_merged_se_inter)
                    r_dim = int(exp._rsi_merged_se_rdim)
                    g_col = int(exp._rsi_merged_se_gcol)
                    mg = torch.nn.functional.linear(block_input, mw)
                    ga_out, rt_out = torch.ops.rsi_ascendc.se_swiglu_gate_split(mg, inter_d, r_dim, g_col)
                    shared_out, _ = exp.ascend_shared_experts.layer.down_proj(ga_out)
                    if r_dim > 0:
                        router_logits = rt_out
                    else:
                        router_logits = (
                            exp._compute_router_logits(block_input, block_input)
                            if exp.is_internal_router
                            else block_input
                        )
                    if not logged_merged_se[0]:
                        logged_merged_se[0] = True
                        logger.info(
                            "[patch_rsi_qsa_preag_quant] HIT 1-Stream Merged FRACTAL_NZ SharedExpert+Router GEMM + AscendC se_swiglu_gate_split! key=%s r_dim=%d shape=%s",
                            layer_key,
                            r_dim,
                            tuple(block_input.shape),
                        )
                elif _OVERLAP_SHARED_EXPERT:
                    main_s = torch.npu.current_stream()
                    aux_s = _get_se_aux_stream()
                    ev_fork, ev_join = _get_se_events(layer_key)
                    capturing = torch.npu.is_current_stream_capturing()
                    ev_fork.record(main_s)
                    if not capturing:
                        block_input.record_stream(aux_s)
                    with torch.npu.stream(aux_s):
                        aux_s.wait_event(ev_fork)
                        prepared_shared = exp.ascend_shared_experts.prepare_input_before_routed(block_input)
                        shared_out = exp.ascend_shared_experts.forward(
                            prepared_shared,
                            RoutedMoEMilestones(),
                            defer_output_wait=False,
                            routed_output=None,
                        )
                        ev_join.record(aux_s)
                    if not capturing:
                        shared_out.record_stream(main_s)
                    router_logits = (
                        exp._compute_router_logits(block_input, block_input)
                        if exp.is_internal_router
                        else block_input
                    )
                    if not logged_se_ov[0]:
                        logged_se_ov[0] = True
                        logger.info(
                            "[patch_rsi_qsa_preag_quant] HIT 2-Stream ACLGraph SharedExpert || RoutedMoE Overlap! key=%s capturing=%s",
                            layer_key,
                            capturing,
                        )
                else:
                    router_logits = (
                        exp._compute_router_logits(block_input, block_input)
                        if exp.is_internal_router
                        else block_input
                    )
                    prepared_shared = exp.ascend_shared_experts.prepare_input_before_routed(block_input)
                    shared_out = exp.ascend_shared_experts.forward(
                        prepared_shared,
                        RoutedMoEMilestones(),
                        defer_output_wait=False,
                        routed_output=None,
                    )
                consumed = [False]
                fused_ctx = (
                    shared_out,
                    hidden_states,
                    injection,
                    gamma_p1,
                    eps_v,
                    hc_cnt,
                    comb_out,
                    norm_out,
                    consumed,
                    ev_join,
                )
                routed_res = re_obj.forward_impl(
                    hidden_states=block_input,
                    router_logits=router_logits,
                    input_ids=None,
                    _rsi_fused_rs_ctx=fused_ctx,
                )
                if not consumed[0]:
                    if ev_join is not None:
                        torch.npu.current_stream().wait_event(ev_join)
                    routed_t = routed_res[0] if isinstance(routed_res, tuple) else routed_res
                    c_t, n_t = torch.ops.rsi_ascendc.hc_combine_norm(
                        hidden_states,
                        routed_t + shared_out,
                        injection,
                        gamma_p1,
                        float(eps_v),
                        int(hc_cnt),
                        True,
                    )
                    comb_out.copy_(c_t)
                    norm_out.copy_(n_t)
                elif not logged_moe_fused[0]:
                    logged_moe_fused[0] = True
                    logger.info(
                        "[patch_rsi_qsa_preag_quant] HIT ACLGraph-Native Cross-Layer MoE RS+SharedAdd+NextHC! key=%s local=%s capturing=%s",
                        layer_key,
                        tuple(block_input.shape),
                        torch.npu.is_current_stream_capturing(),
                    )

        direct_register_custom_op(
            op_name="rsi_moe_fused_rs_hc",
            op_func=rsi_moe_fused_rs_hc,
            mutates_args=["comb_out", "norm_out"],
        )


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import torch_npu
        from vllm.models.qwen4_exp.amd import model as upstream_model
        from vllm.models.qwen4_exp.amd.qsa import _encode_layer_name
        from vllm.platforms import current_platform
        from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard
        from vllm_ascend.models.qwen4_exp.qsa import can_reuse_qsa_dynamic_quant
        from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
        from vllm_ascend.quantization.methods.base import PreparedLinearInput

        _register_custom_op()

        LayerCls = upstream_model.Qwen4ExpDecoderLayer
        orig_init = LayerCls.__init__
        orig_forward = LayerCls.forward
        if getattr(orig_forward, "_rsi_qsa_preag_wrapped", False):
            _PATCHED = True
            return

        _QSA_LAYER_TYPES = upstream_model._QSA_LAYER_TYPES
        logged_init = [False]

        def _rsi_decoder_layer_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            ok = False
            gdn_ok = False
            try:
                if (
                    self.use_hc_sequence_parallel
                    and self.layer_type in _QSA_LAYER_TYPES
                    and getattr(self, "self_attn", None) is not None
                    and getattr(self.self_attn, "use_fused_qsa_prepare", False)
                    and getattr(self.self_attn, "attn_output_gate", False)
                    and not getattr(self.self_attn, "fuse_indexer_projection", False)
                    and can_reuse_qsa_dynamic_quant(
                        self.self_attn.qkv_proj,
                        self.self_attn.indexer.index_qk_proj,
                    )
                ):
                    ok = True
                elif (
                    self.use_hc_sequence_parallel
                    and self.layer_type == "linear_attention"
                    and (_HC_MIX_QUANT or _FUSE_RS_HC or _GDN_W8A8)
                    and getattr(self, "linear_attn", None) is not None
                ):
                    gdn_ok = True
            except Exception:
                ok = False
                gdn_ok = False
            self._rsi_qsa_preag_ok = ok
            self._rsi_gdn_fuse_ok = gdn_ok
            self._rsi_qsa_encoded_name = _encode_layer_name(self.self_attn.layer_name) if ok else ""
            if ok and not logged_init[0]:
                logged_init[0] = True
                logger.info(
                    "[patch_rsi_qsa_preag_quant] ARMED 100%%-lossless QSA Pre-AG Dynamic Quant (layer=%s, ascendc_sigmul=%d, mix_quant=%d, fuse_rs_hc=%d)",
                    getattr(self.self_attn, "layer_name", "?"),
                    int(_ASCENDC_SIGMUL),
                    int(_HC_MIX_QUANT),
                    int(_FUSE_RS_HC),
                )

        def _run_mlp_maybe_fused(self: Any, hidden_states: torch.Tensor, block_input: torch.Tensor, injection: torch.Tensor | None):
            layer_key = getattr(self, "_rsi_moe_fused_key", "")
            if (
                _FUSE_MOE_RS_HC
                and _P2P_HCCS
                and layer_key
                and self.use_sequence_parallel
                and injection is not None
                and hasattr(torch.ops.vllm, "rsi_moe_fused_rs_hc")
                and hasattr(torch.ops.vllm, "rsi_sp_rs_add_hc_combine_norm")
            ):
                comb_out = torch.empty_like(hidden_states)
                norm_out = torch.empty_like(hidden_states)
                torch.ops.vllm.rsi_moe_fused_rs_hc(
                    block_input,
                    hidden_states,
                    injection,
                    comb_out,
                    norm_out,
                    layer_key,
                )
                return comb_out, norm_out, None
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
            return hidden_states, mlp_out, injection

        def _rsi_decoder_layer_forward(
            self: Any,
            hidden_states: torch.Tensor,
            prev_block_output: torch.Tensor | None,
            prev_injection: torch.Tensor | None,
            positions: torch.Tensor,
            *,
            input_ids: torch.Tensor | None,
            query_start_loc: torch.Tensor | None,
            ngram_context: Any,
        ):
            if not self._rsi_qsa_preag_ok:
                if not getattr(self, "_rsi_gdn_fuse_ok", False):
                    return orig_forward(
                        self,
                        hidden_states,
                        prev_block_output,
                        prev_injection,
                        positions,
                        input_ids=input_ids,
                        query_start_loc=query_start_loc,
                        ngram_context=ngram_context,
                    )
                # GDN (30 layers) Zero-Bounce Fusion: hc_gate_mix_quant + dequant_sum_hc_combine_norm!
                attn_hc = self.attn_hyper_connection
                if self.ple is not None:
                    if prev_block_output is not None and prev_injection is not None:
                        hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                        prev_block_output = prev_injection = None
                    if input_ids is None or query_start_loc is None or ngram_context is None:
                        raise RuntimeError("PLE inputs were not prepared")
                    hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)

                num_tokens = positions.shape[-1]
                if (
                    _GDN_W8A8
                    and getattr(self.linear_attn, "_rsi_gdn_w8a8_in_ready", False)
                    and hasattr(self.linear_attn, "_rsi_forward_prepared")
                ):
                    if (
                        _FUSE_HC_AG
                        and _P2P_HCCS
                        and getattr(attn_hc, "_rsi_tgr_ready", False)
                        and hasattr(attn_hc, "combine_and_mix_p2p_ag")
                        and hasattr(torch.ops.vllm, "rsi_sp_hc_gate_mix_ag_int8_quant")
                    ):
                        from vllm.distributed.parallel_state import get_tp_group

                        tp_ws = int(get_tp_group().world_size)
                        hidden_states, q_full, s_full, injection = attn_hc.combine_and_mix_p2p_ag(
                            hidden_states, prev_block_output, prev_injection, tp_ws
                        )
                        q_full = q_full[:num_tokens]
                        s_full = s_full[:num_tokens]
                        attn_out = self.linear_attn._rsi_forward_prepared(q_full, s_full, hidden_states.dtype)
                    else:
                        if prev_block_output is not None and prev_injection is not None:
                            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                                hidden_states, prev_block_output, prev_injection
                            )
                        else:
                            hidden_states, block_input, injection = attn_hc.mix(hidden_states)
                        if _P2P_HCCS and hasattr(torch.ops.vllm, "rsi_sp_ag_int8_quant"):
                            from vllm.distributed.parallel_state import get_tp_group

                            tp_ws = int(get_tp_group().world_size)
                            bi_c = block_input.contiguous()
                            full_rows = bi_c.shape[0] * tp_ws
                            q_full = bi_c.new_empty((full_rows, bi_c.shape[-1]), dtype=torch.int8)
                            s_full = bi_c.new_empty((full_rows,), dtype=torch.float32)
                            torch.ops.vllm.rsi_sp_ag_int8_quant(bi_c, q_full, s_full, tp_ws)
                            q_full = q_full[:num_tokens]
                            s_full = s_full[:num_tokens]
                        else:
                            q_local, s_local = torch_npu.npu_dynamic_quant(block_input.contiguous())
                            q_full = sp_all_gather(q_local)[:num_tokens]
                            s_full = sp_all_gather(s_local.to(torch.float32).unsqueeze(-1)).squeeze(-1)[:num_tokens]
                        attn_out = self.linear_attn._rsi_forward_prepared(q_full, s_full, block_input.dtype)
                elif (
                    _HC_MIX_QUANT
                    and hasattr(attn_hc, "combine_and_mix_quant")
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "dequant_per_row")
                ):
                    if prev_block_output is not None and prev_injection is not None:
                        hidden_states, _, q_local, s_local, injection = attn_hc.combine_and_mix_quant(
                            hidden_states, prev_block_output, prev_injection, write_bf16=False
                        )
                    else:
                        hidden_states, _, q_local, s_local, injection = attn_hc.mix_quant(
                            hidden_states, write_bf16=False
                        )
                    q_full = sp_all_gather(q_local)[:num_tokens]
                    s_full = sp_all_gather(s_local.to(torch.float32).unsqueeze(-1)).squeeze(-1)[:num_tokens]
                    block_input = torch.ops.rsi_ascendc.dequant_per_row(q_full, s_full)
                    attn_out = self.linear_attn(hidden_states=block_input)
                else:
                    if prev_block_output is not None and prev_injection is not None:
                        hidden_states, block_input, injection = attn_hc.combine_and_mix(
                            hidden_states, prev_block_output, prev_injection
                        )
                    else:
                        hidden_states, block_input, injection = attn_hc.mix(hidden_states)
                    block_input = upstream_model.sp_all_gather(block_input)[:num_tokens]
                    attn_out = self.linear_attn(hidden_states=block_input)

                mlp_hc = self.mlp_hyper_connection
                if _FUSE_RS_HC and hasattr(mlp_hc, "rs_combine_and_mix"):
                    hidden_states, block_input, injection = mlp_hc.rs_combine_and_mix(
                        hidden_states, attn_out, injection
                    )
                else:
                    attn_out = upstream_model.sp_reduce_scatter(attn_out)
                    hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                        hidden_states, attn_out, injection
                    )
                if self.use_sequence_parallel:
                    return _run_mlp_maybe_fused(self, hidden_states, block_input, injection)
                else:
                    block_input = upstream_model.sp_all_gather(block_input)[:num_tokens]
                    mlp_out = self.mlp(block_input)
                    reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                    mlp_out = (
                        upstream_model.sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                    )
                return hidden_states, mlp_out, injection

            attn_hc = self.attn_hyper_connection
            if self.ple is not None:
                if prev_block_output is not None and prev_injection is not None:
                    hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                    prev_block_output = prev_injection = None
                if input_ids is None or query_start_loc is None or ngram_context is None:
                    raise RuntimeError("PLE inputs were not prepared")
                hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)

            # Pre-AG 1/4-row dynamic quant (fused directly inside p2p_hccs_hc_gate_mix_ag_int8_quant when enabled!)
            num_tokens = positions.shape[-1]
            if (
                _FUSE_HC_AG
                and _P2P_HCCS
                and getattr(attn_hc, "_rsi_tgr_ready", False)
                and hasattr(attn_hc, "combine_and_mix_p2p_ag")
                and hasattr(torch.ops.vllm, "rsi_sp_hc_gate_mix_ag_int8_quant")
            ):
                from vllm.distributed.parallel_state import get_tp_group

                tp_ws = int(get_tp_group().world_size)
                hidden_states, q_full, s_full, injection = attn_hc.combine_and_mix_p2p_ag(
                    hidden_states, prev_block_output, prev_injection, tp_ws
                )
                act_dtype = hidden_states.dtype
            elif _HC_MIX_QUANT and hasattr(attn_hc, "combine_and_mix_quant"):
                if prev_block_output is not None and prev_injection is not None:
                    hidden_states, _, q_local, s_local, injection = attn_hc.combine_and_mix_quant(
                        hidden_states, prev_block_output, prev_injection, write_bf16=False
                    )
                else:
                    hidden_states, _, q_local, s_local, injection = attn_hc.mix_quant(
                        hidden_states, write_bf16=False
                    )
                act_dtype = hidden_states.dtype
                q_full = sp_all_gather(q_local)
                s_full = sp_all_gather(s_local.to(torch.float32).unsqueeze(-1)).squeeze(-1)
            else:
                if prev_block_output is not None and prev_injection is not None:
                    hidden_states, block_input, injection = attn_hc.combine_and_mix(
                        hidden_states, prev_block_output, prev_injection
                    )
                else:
                    hidden_states, block_input, injection = attn_hc.mix(hidden_states)
                if _P2P_HCCS and hasattr(torch.ops.vllm, "rsi_sp_ag_int8_quant"):
                    from vllm.distributed.parallel_state import get_tp_group

                    tp_ws = int(get_tp_group().world_size)
                    bi_c = block_input.contiguous()
                    full_rows = bi_c.shape[0] * tp_ws
                    q_full = bi_c.new_empty((full_rows, bi_c.shape[-1]), dtype=torch.int8)
                    s_full = bi_c.new_empty((full_rows,), dtype=torch.float32)
                    torch.ops.vllm.rsi_sp_ag_int8_quant(bi_c, q_full, s_full, tp_ws)
                    act_dtype = block_input.dtype
                else:
                    q_local, s_local = torch_npu.npu_dynamic_quant(block_input.contiguous())
                    act_dtype = block_input.dtype
                    q_full = sp_all_gather(q_local)
                    s_full = sp_all_gather(s_local.to(torch.float32).unsqueeze(-1)).squeeze(-1)
            q_act = q_full[:num_tokens]
            s_act = s_full[:num_tokens]

            attn = self.self_attn
            encoded_layer_name = self._rsi_qsa_encoded_name
            if _QSA_OVERLAP_QKV_INDEXER and current_platform.opaque_attention_op():
                attn_output = q_act.new_empty((num_tokens, attn.num_heads, attn.head_dim), dtype=act_dtype)
                gate = torch.empty_like(attn_output)
                qkv_sentinel = q_act.new_empty((1,), dtype=act_dtype)
                torch.ops.vllm.rsi_qsa_prepare_prepared_with_output(
                    q_act,
                    s_act,
                    positions,
                    qkv_sentinel,
                    attn_output,
                    gate,
                    encoded_layer_name,
                )
            else:
                prepared = PreparedLinearInput(q_act, s_act, act_dtype)
                qkv = attn.qkv_proj.quant_method.apply(attn.qkv_proj, prepared)

                attn_output = qkv.new_empty(num_tokens, attn.num_heads, attn.head_dim)
                gate = torch.empty_like(attn_output)
                if current_platform.opaque_attention_op():
                    torch.ops.vllm.rsi_qsa_prepare_prepared_with_output(
                        q_act,
                        s_act,
                        positions,
                        qkv,
                        attn_output,
                        gate,
                        encoded_layer_name,
                    )
                else:
                    attn._run_qsa(
                        q_act,
                        positions,
                        None,
                        None,
                        None,
                        attn_output,
                        qkv=qkv,
                        gate=gate,
                        prepared_input=prepared,
                    )

            flat_output = attn_output.view(num_tokens, -1)
            flat_gate = gate.view(num_tokens, -1)
            if _ASCENDC_SIGMUL:
                flat_output = torch.ops.rsi_ascendc.qsa_gate_sigmoid_mul(flat_output, flat_gate)
            else:
                flat_output = flat_output * torch.sigmoid(flat_gate)
            attn_out, _ = attn.o_proj(flat_output)

            mlp_hc = self.mlp_hyper_connection
            if _FUSE_RS_HC and hasattr(mlp_hc, "rs_combine_and_mix"):
                hidden_states, block_input, injection = mlp_hc.rs_combine_and_mix(
                    hidden_states, attn_out, injection
                )
            else:
                attn_out = upstream_model.sp_reduce_scatter(attn_out)
                hidden_states, block_input, injection = mlp_hc.combine_and_mix(
                    hidden_states, attn_out, injection
                )
            if self.use_sequence_parallel:
                return _run_mlp_maybe_fused(self, hidden_states, block_input, injection)
            else:
                block_input = upstream_model.sp_all_gather(block_input)[:num_tokens]
                mlp_out = self.mlp(block_input)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                mlp_out = (
                    upstream_model.sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
            return hidden_states, mlp_out, injection

        # Link consecutive non-PLE layers AFTER load_model() (so norm weights are loaded & ZERO cross-layer module refs!)
        if _FUSE_MOE_RS_HC and _P2P_HCCS:
            import vllm_ascend.worker.v2.model_runner as _mr

            MRCls = getattr(_mr, "NPUModelRunner", None)
            if MRCls is not None and not getattr(MRCls.load_model, "_rsi_link_next_hc_wrapped", False):
                orig_mr_load = MRCls.load_model

                def _rsi_mr_link_load(self: Any, *args: Any, **kwargs: Any):
                    ret = orig_mr_load(self, *args, **kwargs)
                    try:
                        from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertParallelMode

                        model = getattr(self, "model", None)
                        ModelCls = getattr(upstream_model, "Qwen4ExpModel", None)
                        if model is None or ModelCls is None:
                            return ret
                        linked = 0
                        total_l = 0
                        for m in model.modules():
                            if not isinstance(m, ModelCls):
                                continue
                            layers = getattr(m, "layers", None)
                            if layers is None:
                                continue
                            total_l = len(layers)
                            for idx in range(len(layers) - 1):
                                if idx < 3:
                                    continue  # Layers 0..2 can inject Deepstack visual embeds after MoE!
                                cur_l = layers[idx]
                                nxt_l = layers[idx + 1]
                                exp = getattr(getattr(cur_l, "mlp", None), "experts", None)
                                shared_exp = getattr(exp, "ascend_shared_experts", None)
                                nxt_hc = getattr(nxt_l, "attn_hyper_connection", None)
                                if (
                                    getattr(nxt_l, "ple", None) is None
                                    and nxt_hc is not None
                                    and exp is not None
                                    and hasattr(exp, "routed_experts")
                                    and shared_exp is not None
                                    and shared_exp.parallel_mode() is SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP
                                    and getattr(exp, "routed_input_transform", None) is None
                                    and getattr(exp, "routed_output_transform", None) is None
                                    and getattr(exp, "zero_expert", None) is None
                                    and float(getattr(exp, "routed_scaling_factor", 1.0)) == 1.0
                                    and (getattr(nxt_l, "_rsi_qsa_preag_ok", False) or getattr(nxt_l, "_rsi_gdn_fuse_ok", False))
                                ):
                                    gamma_p1 = getattr(nxt_hc, "_rsi_gamma_plus_1", None)
                                    if gamma_p1 is None:
                                        norm_m = getattr(nxt_hc, "norm", None)
                                        nw = getattr(norm_m, "weight", None)
                                        if nw is None:
                                            continue
                                        gamma_p1 = (nw.detach().float() + 1.0).contiguous()
                                    eps_v = float(
                                        getattr(
                                            nxt_hc,
                                            "_rsi_tgr_eps",
                                            getattr(getattr(nxt_hc, "norm", None), "variance_epsilon", 1e-6),
                                        )
                                    )
                                    hc_cnt = int(getattr(nxt_hc, "_rsi_tgr_hc", getattr(nxt_hc, "hc_count", 4)))
                                    l_key = f"rsi_moe_l{idx}"
                                    _MOE_FUSED_REGISTRY[l_key] = (exp, exp.routed_experts, gamma_p1, eps_v, hc_cnt)
                                    cur_l._rsi_moe_fused_key = l_key
                                    linked += 1
                        if linked > 0:
                            logger.info(
                                "[patch_rsi_qsa_preag_quant] ARMED ZERO-SPLIT ACLGraph Inline MoE RS+SharedAdd+NextHC on %d/%d layers!",
                                linked,
                                total_l,
                            )
                    except Exception as exc:
                        logger.warning("[patch_rsi_qsa_preag_quant] Cross-layer inline link failed: %s", exc)
                    return ret

                _rsi_mr_link_load._rsi_link_next_hc_wrapped = True  # type: ignore[attr-defined]
                MRCls.load_model = _rsi_mr_link_load

        _rsi_decoder_layer_forward._rsi_qsa_preag_wrapped = True  # type: ignore[attr-defined]
        LayerCls.__init__ = _rsi_decoder_layer_init  # type: ignore[method-assign]
        LayerCls.forward = _rsi_decoder_layer_forward  # type: ignore[method-assign]
        _PATCHED = True
        logger.info("[patch_rsi_qsa_preag_quant] Installed QSA Pre-AG Dynamic Quant patch (ascendc_sigmul=%d)", int(_ASCENDC_SIGMUL))
    except Exception as e:
        logger.warning("[patch_rsi_qsa_preag_quant] Failed to install: %s", e)


apply()
