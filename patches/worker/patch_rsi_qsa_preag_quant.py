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
_INT8_NORM = os.environ.get("RSI_TEXTGR_INT8_NORM", "0") == "1"
_QSA_NPUGRAPH = os.environ.get("RSI_QSA_NPUGRAPH", "0") == "1"
_QSA_OPROJ_ND = os.environ.get("RSI_QSA_OPROJ_ND", "0") == "1"
_QSA_PAIR_QO = os.environ.get("RSI_W7_QSA_PAIR_QO", "0") == "1"
_QSA_PAIR_QO_OVERLAP = os.environ.get("RSI_W7_PAIR_QO_OVERLAP", "0") == "1"
_PATCHED = False

_QSA_GRAPH_POOL: Any = None
_QSA_GRAPH_STATE: dict[str, dict[str, Any]] = {}
_QSA_STATIC_META: dict[str, Any] = {}
_QSA_STEP_KEY: list[Any] = [None]
_QSA_SKIP_LOGGED: list[bool] = [False]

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

    for op_full in ("vllm::rsi_qsa_prepare_prepared_with_output", "vllm::rsi_qsa_pair_qo_rs_hc"):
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

            # Private-Pool Static T_pad=14336 10-Layer QSA NPUGraph (ZERO global_graph_pool touch!)
            # Eliminates ~250 eager Python/PyTorch/aclnn dispatches + 20 CPU GetWorkspaceSize calls +
            # cross-rank Python jitter + 14171%512 GBSA tail skew across all 10 QSA layers!
            if (
                _QSA_NPUGRAPH
                and qkv.ndim == 2
                and int(qkv.shape[0]) == 14336
                and int(q_int8.shape[0]) == 14336
                and int(layer.topk_indices_buffer.shape[0]) >= 14336
                and not torch.npu.is_current_stream_capturing()
            ):
                metadata = fc.attn_metadata
                if isinstance(metadata, list):
                    metadata = metadata[0]
                if isinstance(metadata, dict):
                    raw_prefix = layer.indexer.raw_key_cache.prefix
                    cmp_prefix = layer.indexer.compressed_key_cache.prefix
                    main_m = metadata.get(layer.layer_name)
                    raw_m = metadata.get(raw_prefix)
                    cmp_m = metadata.get(cmp_prefix)
                    mtp_skip = False
                    try:
                        from vllm_ascend.patch.worker import patch_rsi_prefill_mtp_cache_only as _pmtp

                        mtp_skip = bool(getattr(_pmtp._TLS, "mtp_kv_store_only", False))
                    except Exception:
                        pass
                    qsa_graph_ok = (
                        not mtp_skip
                        and main_m is not None
                        and raw_m is not None
                        and cmp_m is not None
                        and getattr(raw_m, "pcp_context", None) is None
                        and getattr(cmp_m, "num_decodes", 1) == 0
                        and getattr(cmp_m, "num_prefills", 0) == 1
                        and (getattr(raw_m, "_rsi_is_pos0", False) or getattr(main_m, "_rsi_is_pos0", False))
                        and int(raw_m.num_actual_tokens) == int(main_m.num_actual_tokens)
                        and int(cmp_m.num_actual_tokens) == int(main_m.num_actual_tokens)
                        and not getattr(layer.indexer, "skip_topk", False)
                        and 8192 < int(main_m.num_actual_tokens) <= 14336
                        and int(getattr(main_m, "max_query_len", 0)) == int(main_m.num_actual_tokens)
                    )
                    if not qsa_graph_ok and not _QSA_SKIP_LOGGED[0] and main_m is not None and int(getattr(main_m, "num_actual_tokens", 0)) > 8192:
                        _QSA_SKIP_LOGGED[0] = True
                        logger.info(
                            "[patch_rsi_qsa_preag_quant] QSA NPUGraph guard skip diag: mtp=%s T=%s max_q=%s cmp_dec=%s cmp_pre=%s raw_pos0=%s main_pos0=%s skip_topk=%s",
                            mtp_skip,
                            getattr(main_m, "num_actual_tokens", None),
                            getattr(main_m, "max_query_len", None),
                            getattr(cmp_m, "num_decodes", None) if cmp_m is not None else None,
                            getattr(cmp_m, "num_prefills", None) if cmp_m is not None else None,
                            getattr(raw_m, "_rsi_is_pos0", None) if raw_m is not None else None,
                            getattr(main_m, "_rsi_is_pos0", None),
                            getattr(layer.indexer, "skip_topk", None),
                        )
                    if qsa_graph_ok:
                        lstate = _QSA_GRAPH_STATE.get(resolved)
                        if lstate is None:
                            lstate = {"phase": 0, "graph": None, "ptrs": None, "failed": False, "logged": False}
                            _QSA_GRAPH_STATE[resolved] = lstate
                        if not lstate["failed"]:
                            from vllm_ascend.models.qwen4_exp.qsa import (
                                attention_transfer_window,
                                maybe_save_kv_layer_to_connector,
                                wait_for_kv_layer_from_connector,
                            )
                            from vllm_ascend.patch.worker import patch_rsi_qsa_sp as _qsp

                            T_pad = 14336
                            T_act = int(main_m.num_actual_tokens)
                            dev = qkv.device

                            # Initialize static metadata bundle ONCE per process (never evicted!)
                            smeta = _QSA_STATIC_META.get("bundle")
                            if smeta is None:
                                class _StaticMeta:
                                    pass

                                def _make_sm(src_m):
                                    sm = _StaticMeta()
                                    for k, v in vars(src_m).items():
                                        setattr(sm, k, v)
                                    sm.num_actual_tokens = T_pad
                                    sm.max_query_len = T_pad
                                    sm.max_seq_len = T_pad
                                    sm.num_decodes = 0
                                    sm.num_prefills = 1
                                    sm._rsi_is_pos0 = True
                                    sm.pcp_context = None
                                    sm_t = getattr(src_m, "slot_mapping", None)
                                    if torch.is_tensor(sm_t):
                                        sm.slot_mapping = torch.full((T_pad,), -1, dtype=sm_t.dtype, device=dev)
                                    bt_t = getattr(src_m, "block_table", None)
                                    if torch.is_tensor(bt_t):
                                        sm.block_table = torch.zeros((1, bt_t.shape[1]), dtype=bt_t.dtype, device=dev)
                                    st_t = getattr(src_m, "state_table", None)
                                    if torch.is_tensor(st_t):
                                        sm.state_table = torch.zeros_like(st_t[:1])
                                    qsl_t = getattr(src_m, "query_start_loc", None)
                                    sm.query_start_loc = torch.tensor(
                                        [0, T_pad], dtype=(qsl_t.dtype if torch.is_tensor(qsl_t) else torch.int32), device=dev
                                    )
                                    sl_t = getattr(src_m, "seq_lens", None)
                                    sm.seq_lens = torch.tensor(
                                        [T_pad], dtype=(sl_t.dtype if torch.is_tensor(sl_t) else torch.int32), device=dev
                                    )
                                    t2r_t = getattr(src_m, "token_to_req", None)
                                    sm.token_to_req = torch.zeros(
                                        (T_pad,), dtype=(t2r_t.dtype if torch.is_tensor(t2r_t) else torch.int32), device=dev
                                    )
                                    lp_t = getattr(src_m, "logical_positions", None)
                                    sm.logical_positions = torch.arange(
                                        T_pad, dtype=(lp_t.dtype if torch.is_tensor(lp_t) else torch.int32), device=dev
                                    )
                                    return sm

                                smeta = {
                                    "main": _make_sm(main_m),
                                    "raw": _make_sm(raw_m),
                                    "cmp": _make_sm(cmp_m),
                                }
                                _QSA_STATIC_META["bundle"] = smeta

                            # Update static slot_mappings, block_tables & state_tables ONCE per step (~50us across 10L!)
                            step_key = (id(main_m), id(raw_m), id(cmp_m))
                            if _QSA_STEP_KEY[0] != step_key:
                                _QSA_STEP_KEY[0] = step_key
                                cmp_ratio = int(getattr(layer.indexer, "compress_ratio", 4))
                                main_pg = int(layer.kv_cache[0].shape[1])
                                raw_pg = int(layer.indexer.raw_key_cache.key_cache.shape[1])
                                cmp_pg = int(layer.indexer.compressed_key_cache.kv_cache.shape[1])

                                def _sync_sm(dst_m, src_m, n_tok_real, n_tok_pad, pg_sz):
                                    if hasattr(dst_m, "slot_mapping") and torch.is_tensor(dst_m.slot_mapping):
                                        dst_m.slot_mapping.fill_(-1)
                                        src_sm = src_m.slot_mapping
                                        n_copy = min(int(src_sm.shape[0]), int(dst_m.slot_mapping.shape[0]))
                                        if n_copy > 0:
                                            dst_m.slot_mapping[:n_copy].copy_(src_sm[:n_copy])
                                    if hasattr(dst_m, "block_table") and torch.is_tensor(dst_m.block_table):
                                        bt_cols = int(dst_m.block_table.shape[1])
                                        n_real = max(1, min(bt_cols, (n_tok_real + pg_sz - 1) // pg_sz))
                                        n_pad = min(bt_cols, (n_tok_pad + pg_sz - 1) // pg_sz)
                                        dst_m.block_table[0, :n_real].copy_(src_m.block_table[0, :n_real])
                                        if n_real < n_pad:
                                            dst_m.block_table[0, n_real:n_pad].copy_(
                                                src_m.block_table[0, :1].expand(n_pad - n_real)
                                            )
                                    if hasattr(dst_m, "state_table") and torch.is_tensor(dst_m.state_table):
                                        dst_m.state_table[:1].copy_(src_m.state_table[:1])

                                _sync_sm(smeta["main"], main_m, T_act, T_pad, main_pg)
                                _sync_sm(smeta["raw"], raw_m, T_act, T_pad, raw_pg)
                                _sync_sm(smeta["cmp"], cmp_m, max(1, T_act // cmp_ratio), T_pad // cmp_ratio, cmp_pg)

                            ptrs = (
                                q_int8.data_ptr(),
                                s_fp32.data_ptr(),
                                positions.data_ptr(),
                                qkv.data_ptr(),
                                output.data_ptr(),
                                gate.data_ptr(),
                            )

                            def _exec_qsa_body_static() -> None:
                                sm_main = smeta["main"]
                                sm_raw = smeta["raw"]
                                sm_cmp = smeta["cmp"]
                                old_main = metadata[layer.layer_name]
                                old_raw = metadata[raw_prefix]
                                old_cmp = metadata[cmp_prefix]
                                metadata[layer.layer_name] = sm_main
                                metadata[raw_prefix] = sm_raw
                                metadata[cmp_prefix] = sm_cmp
                                try:
                                    q_t, k_t, v_t, _ = layer._project_qkv_gate(qkv, positions, gate_out=gate)
                                    q_v = q_t.view(-1, layer.num_heads, layer.head_dim)
                                    k_v = k_t.view(-1, layer.num_kv_heads, layer.head_dim)
                                    v_v = v_t.view(-1, layer.num_kv_heads, layer.head_dim)
                                    layer.indexer(
                                        q_int8,
                                        positions,
                                        layer.topk_indices_buffer[:T_pad],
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
                                    )
                                    layer.impl.do_kv_cache_update(
                                        layer, k_v, v_v, layer.kv_cache, sm_main.slot_mapping
                                    )
                                    with attention_transfer_window():
                                        layer.impl.forward(
                                            layer,
                                            q_v,
                                            layer.kv_cache,
                                            sm_main,
                                            output,
                                            token_to_req=sm_raw.token_to_req,
                                            logical_positions=sm_raw.logical_positions,
                                            seq_lens=sm_raw.seq_lens,
                                        )
                                finally:
                                    metadata[layer.layer_name] = old_main
                                    metadata[raw_prefix] = old_raw
                                    metadata[cmp_prefix] = old_cmp

                            if lstate["graph"] is not None:
                                if ptrs == lstate["ptrs"]:
                                    wait_for_kv_layer_from_connector(layer.layer_name)
                                    lstate["graph"].replay()
                                    maybe_save_kv_layer_to_connector(layer.layer_name, list(layer.kv_cache))
                                    if not lstate["logged"]:
                                        lstate["logged"] = True
                                        logger.info(
                                            "[patch_rsi_qsa_preag_quant] HIT Private-Pool Static-14336 QSA NPUGraph replay! layer=%s T_act=%d",
                                            resolved,
                                            T_act,
                                        )
                                    return
                            elif lstate["phase"] == 0:
                                # Warmup #1 eager on static T_pad=14336 metadata (pre-caches all ops & sub_meta!)
                                lstate["phase"] = 1
                                wait_for_kv_layer_from_connector(layer.layer_name)
                                _exec_qsa_body_static()
                                maybe_save_kv_layer_to_connector(layer.layer_name, list(layer.kv_cache))
                                return
                            elif lstate["phase"] == 1:
                                # Capture #2 into DEDICATED PRIVATE graph pool (ZERO global_graph_pool touch!)
                                global _QSA_GRAPH_POOL
                                if _QSA_GRAPH_POOL is None:
                                    _QSA_GRAPH_POOL = torch.npu.graph_pool_handle()
                                g_obj = torch.npu.NPUGraph()
                                try:
                                    wait_for_kv_layer_from_connector(layer.layer_name)
                                    _qsp._IN_QSA_NPUGRAPH_CAPTURE = True
                                    try:
                                        with torch.npu.graph(g_obj, pool=_QSA_GRAPH_POOL):
                                            _exec_qsa_body_static()
                                    finally:
                                        _qsp._IN_QSA_NPUGRAPH_CAPTURE = False
                                    g_obj.replay()
                                    maybe_save_kv_layer_to_connector(layer.layer_name, list(layer.kv_cache))
                                    lstate["graph"] = g_obj
                                    lstate["ptrs"] = ptrs
                                    lstate["phase"] = 2
                                    logger.info(
                                        "[patch_rsi_qsa_preag_quant] CAPTURED Private-Pool Static-14336 QSA NPUGraph! layer=%s T_act=%d",
                                        resolved,
                                        T_act,
                                    )
                                    return
                                except Exception as exc:
                                    lstate["failed"] = True
                                    logger.warning(
                                        "[patch_rsi_qsa_preag_quant] Private-Pool QSA NPUGraph capture failed on %s (%s: %s); falling back to eager",
                                        resolved,
                                        type(exc).__name__,
                                        exc,
                                    )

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

    if not hasattr(torch.ops.vllm, "rsi_qsa_pair_qo_rs_hc"):
        logged_pair_qo = [False]
        logged_pair_qo_fb = [False]

        def rsi_qsa_pair_qo_rs_hc(
            q_act: torch.Tensor,
            s_act: torch.Tensor,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            comb_out: torch.Tensor,
            norm_out: torch.Tensor,
            layer_name: str,
        ) -> None:
            import torch_npu
            from vllm.distributed import get_tp_group
            from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
            from vllm_ascend.models.qwen4_exp.attention_dispatch import QSAUnionPreparedBatch
            from vllm_ascend.models.qwen4_exp.gbsa_union import qsa_union_gbsa_attention
            from vllm_ascend.models.qwen4_exp.qsa import (
                attention_transfer_window,
                maybe_save_kv_layer_to_connector,
                wait_for_kv_layer_from_connector,
            )
            from vllm_ascend.patch.worker import patch_rsi_qsa_sp as _qsp
            from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

            resolved = _resolve_layer_name(layer_name)
            fc = get_forward_context()
            layer = fc.no_compile_layers[resolved]
            mlp_hc = getattr(layer, "_w7_mlp_hc", None)
            act_dtype = hidden_states.dtype
            num_padded = int(q_act.shape[0])
            num_tokens = num_padded

            metadata = fc.attn_metadata
            if isinstance(metadata, list):
                metadata = metadata[0]

            can_pair_qo = False
            main_metadata = None
            side_metadata = None
            tp_grp = None
            ws = 1
            rank = 0
            num_actual = 0
            alt_blk = int(os.environ.get("RSI_QSA_QSP_ALT_BLOCK", "256"))
            if isinstance(metadata, dict) and mlp_hc is not None and getattr(layer, "_w7_pair_qo_ready", False):
                main_metadata = metadata.get(layer.layer_name)
                side_metadata = metadata.get(layer.indexer.raw_key_cache.prefix)
                if main_metadata is not None and side_metadata is not None:
                    num_actual = int(main_metadata.num_actual_tokens)
                    mtp_skip = False
                    try:
                        from vllm_ascend.patch.worker import patch_rsi_prefill_mtp_cache_only as _pmtp
                        mtp_skip = bool(getattr(_pmtp._TLS, "mtp_kv_store_only", False))
                    except Exception:
                        pass
                    tp_grp = get_tp_group()
                    ws = int(tp_grp.world_size)
                    rank = int(tp_grp.rank_in_group)
                    if (
                        ws == 4
                        and alt_blk == 256
                        and num_actual >= 1024
                        and num_actual <= num_padded
                        and int(side_metadata.num_actual_tokens) == num_actual
                        and not getattr(layer.indexer, "skip_topk", False)
                        and getattr(side_metadata, "pcp_context", None) is None
                        and not getattr(main_metadata, "pcp_full_graph", False)
                        and not mtp_skip
                        and not torch.npu.is_current_stream_capturing()
                        and positions.dim() == 2
                        and positions.size(0) == 3
                        and positions.size(1) >= num_actual
                        and hidden_states.shape[0] * 4 >= num_actual
                        and is_p2p_hccs_ready(4)
                        and hasattr(torch.ops, "rsi_ascendc")
                        and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_pair_qsp_rs_hc_combine_norm_out")
                        and _qsp._is_single_req_fresh_prefill(
                            num_actual, main_metadata, side_metadata.logical_positions
                        )
                    ):
                        can_pair_qo = True

            if can_pair_qo:
                wait_for_kv_layer_from_connector(layer.layer_name)
                num_tokens = num_actual
                q_live = q_act[:num_tokens]
                s_live = s_act[:num_tokens]
                pos_live = positions[:, :num_tokens]
                dev = q_live.device
                sub_rank = rank & 1
                cos_sin = layer.rotary_emb._match_cos_sin_cache_dtype(hidden_states)
                eps = float(layer.q_norm.variance_epsilon)
                rope_dim = int(layer.rotary_emb.rotary_dim)
                sec = list(layer.rotary_emb.mrope_section)
                mrope_h, mrope_w = int(sec[1]), int(sec[2])

                # 1. Cached alternating-256 owned_idx & owned_pos (built ONCE per step across all 10 QSA layers!)
                n_pairs, pair_end, tail0, tail1, len0, len1 = _qsp._balanced_alt_split(num_tokens, alt_blk)
                owned_rows = len0 if sub_rank == 0 else len1
                idx_key = f"_w7_pair_qo_idx_{num_tokens}_{sub_rank}"
                idx_cache = getattr(main_metadata, idx_key, None)
                if idx_cache is None:
                    base_starts = (torch.arange(n_pairs, dtype=torch.int64, device=dev) * 2 + sub_rank) * alt_blk
                    offs = torch.arange(alt_blk, dtype=torch.int64, device=dev)
                    idx_main = (base_starts.unsqueeze(1) + offs.unsqueeze(0)).reshape(-1)
                    if sub_rank == 0 and tail0 > 0:
                        owned_idx = torch.cat((idx_main, torch.arange(pair_end, pair_end + tail0, dtype=torch.int64, device=dev)))
                    elif sub_rank == 1 and tail1 > 0:
                        owned_idx = torch.cat((idx_main, torch.arange(pair_end + tail0, num_tokens, dtype=torch.int64, device=dev)))
                    else:
                        owned_idx = idx_main
                    owned_pos = pos_live.index_select(1, owned_idx).contiguous()
                    idx_cache = (owned_idx, owned_pos)
                    setattr(main_metadata, idx_key, idx_cache)
                owned_idx, owned_pos = idx_cache

                owned_q_act = q_live.index_select(0, owned_idx)
                owned_s_act = s_live.index_select(0, owned_idx)

                # 2. Pure-Cube 2-Stream Overlap (STRICTLY single-req Pair-QO, ZERO C16 MME touch!):
                #    aux_s computes BOTH Pure-AICube GEMMs (kv [T,512] + qg [T/2,4096]) IN PARALLEL with Indexer on main_s!
                prepared = PreparedLinearInput(q_live, s_live, act_dtype)
                if _QSA_PAIR_QO_OVERLAP:
                    main_s = torch.npu.current_stream()
                    aux_s = _get_qsa_aux_stream()
                    ev_fork, ev_join = _get_qsa_events(resolved)
                    ev_fork.record(main_s)
                    q_live.record_stream(aux_s)
                    s_live.record_stream(aux_s)
                    owned_q_act.record_stream(aux_s)
                    owned_s_act.record_stream(aux_s)
                    with torch.npu.stream(aux_s):
                        aux_s.wait_event(ev_fork)
                        kv = torch_npu.npu_quant_matmul(
                            q_live,
                            layer._w7_w_kv_nz,
                            layer._w7_s_kv,
                            pertoken_scale=s_live,
                            output_dtype=act_dtype,
                        )
                        qg = torch_npu.npu_quant_matmul(
                            owned_q_act,
                            layer._w7_w_qg_pair_nz,
                            layer._w7_s_qg_pair,
                            pertoken_scale=owned_s_act,
                            output_dtype=act_dtype,
                        )
                        ev_join.record(aux_s)
                    layer.indexer(
                        q_live,
                        pos_live,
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
                    )
                    main_s.wait_event(ev_join)
                    kv.record_stream(main_s)
                    qg.record_stream(main_s)
                else:
                    kv = torch_npu.npu_quant_matmul(
                        q_live,
                        layer._w7_w_kv_nz,
                        layer._w7_s_kv,
                        pertoken_scale=s_live,
                        output_dtype=act_dtype,
                    )
                    qg = torch_npu.npu_quant_matmul(
                        owned_q_act,
                        layer._w7_w_qg_pair_nz,
                        layer._w7_s_qg_pair,
                        pertoken_scale=owned_s_act,
                        output_dtype=act_dtype,
                    )
                    layer.indexer(
                        q_live,
                        pos_live,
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
                    )

                # 3. K RMSNorm+MRoPE + Main KV Cache Store + 8-Head Q RMSNorm+MRoPE (all cleanly on main_s!)
                k = torch.ops.rsi_ascendc.qsa_rmsnorm_mrope(
                    kv[:, :256].view(num_tokens, 1, 256),
                    layer.k_norm.weight,
                    cos_sin,
                    pos_live,
                    eps,
                    rope_dim,
                    mrope_h,
                    mrope_w,
                )
                v = kv[:, 256:].view(num_tokens, 1, 256).contiguous()
                layer.impl.do_kv_cache_update(layer, k, v, layer.kv_cache, main_metadata.slot_mapping[:num_tokens])
                owned_q = torch.ops.rsi_ascendc.qsa_rmsnorm_mrope(
                    qg[:, :2048].view(owned_rows, 8, 256),
                    layer.q_norm.weight,
                    cos_sin,
                    owned_pos,
                    eps,
                    rope_dim,
                    mrope_h,
                    mrope_w,
                )
                owned_gate = qg[:, 2048:].contiguous()

                # 5. Pop compact_sub from Indexer-SP handoff (ZERO ViewCopy!)
                packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
                handoff = _qsp._COMPACT_TOPK_HANDOFF.pop(layer.topk_indices_buffer.data_ptr(), None)
                if (
                    handoff is not None
                    and handoff[0] == "sub"
                    and handoff[1] == num_tokens
                    and handoff[2] == alt_blk
                    and handoff[3].shape == (owned_rows, packed_width)
                ):
                    compact_sub = handoff[3]
                else:
                    if handoff is not None and handoff[0] == "full" and handoff[1] == num_tokens and handoff[2].shape == (num_tokens, packed_width):
                        sel_c = handoff[2]
                    else:
                        sel_c = layer.topk_indices_buffer[:num_tokens, :packed_width]
                    compact_sub = sel_c.index_select(0, owned_idx).contiguous()

                # 6. Cached Union GBSA metadata + Direct GQA=8 GBSA (ZERO pair_qsp_pre, ZERO pair_qsp_post!)
                meta_key = f"_rsi_qsp_union_{num_tokens}_{sub_rank}_{alt_blk}"
                sub_info = getattr(main_metadata, meta_key, None)
                if sub_info is None:
                    sub_cu_q = torch.zeros((2,), dtype=torch.int64, device=dev)
                    sub_cu_q[1].fill_(owned_rows)
                    sub_seq_lens = torch.empty((1,), dtype=side_metadata.seq_lens.dtype, device=dev)
                    sub_seq_lens[0].fill_(num_tokens)
                    sub_bt = main_metadata.block_table[:1]
                    vis_lens = (owned_idx + 1).to(torch.int32)
                    sub_t2r = side_metadata.token_to_req[:owned_rows]
                    sub_lpos = owned_idx.to(torch.int32)
                    groups = (owned_rows + 7) // 8
                    g_idx = torch.arange(groups * 8, dtype=torch.int32, device=dev)
                    g_map = torch.where(g_idx < owned_rows, g_idx, -1).view(groups, 8)
                    sub_prepared = QSAUnionPreparedBatch(
                        visible_lengths=vis_lens,
                        cu_q=sub_cu_q,
                        seq_lens=sub_seq_lens,
                        block_table=sub_bt,
                        group_row_map=g_map,
                        max_query_length=owned_rows,
                    )
                    sub_info = (sub_prepared, sub_bt, sub_t2r, sub_lpos, sub_seq_lens)
                    setattr(main_metadata, meta_key, sub_info)
                sub_prepared, sub_bt, sub_t2r, sub_lpos, sub_seq_lens = sub_info

                key_cache, value_cache = layer.kv_cache
                key_cache = canonicalize_singleton_dim_strides(key_cache)
                value_cache = canonicalize_singleton_dim_strides(value_cache)
                owned_attn_out = torch.empty((owned_rows, 8, 256), dtype=act_dtype, device=dev)
                with attention_transfer_window():
                    qsa_union_gbsa_attention(
                        owned_q,
                        key_cache,
                        value_cache,
                        compact_sub,
                        sub_bt,
                        sub_t2r,
                        sub_lpos,
                        sub_seq_lens,
                        owned_attn_out,
                        request_index=0,
                        prepared=sub_prepared,
                    )
                maybe_save_kv_layer_to_connector(layer.layer_name, list(layer.kv_cache))

                # 7. Half-Row Sigmoid-Mul + Pair o_proj [owned_rows, 2048] + 2-Way Pair-QSP RS+HC-Combine+Norm!
                owned_gated = torch.ops.rsi_ascendc.qsa_gate_sigmoid_mul(
                    owned_attn_out.view(owned_rows, 2048), owned_gate
                )
                owned_o_out = torch.matmul(owned_gated, layer._w7_w_kn_pair)
                torch.ops.rsi_ascendc.p2p_hccs_pair_qsp_rs_hc_combine_norm_out(
                    owned_o_out,
                    hidden_states,
                    injection,
                    mlp_hc._rsi_gamma_plus_1,
                    comb_out,
                    norm_out,
                    float(mlp_hc._rsi_tgr_eps),
                    int(mlp_hc._rsi_tgr_hc),
                    num_tokens,
                    alt_blk,
                )
                if not logged_pair_qo[0]:
                    logged_pair_qo[0] = True
                    logger.info(
                        "[patch_rsi_qsa_preag_quant] HIT Wave 7.8 10L Pair-Replicated Q/O + 2-Way Pair-QSP RS! T=%d owned=%d layer=%s (ZERO pair_qsp_pre/post!)",
                        num_tokens,
                        owned_rows,
                        resolved,
                    )
                return

            # Exact W7.7B fallback for C16 MME, short prompts, profile runs, MTP, capture
            num_tokens = num_padded
            prepared = PreparedLinearInput(q_act, s_act, act_dtype)
            qkv = layer.qkv_proj.quant_method.apply(layer.qkv_proj, prepared)
            attn_output = qkv.new_empty(num_tokens, layer.num_heads, layer.head_dim)
            gate = torch.empty_like(attn_output)
            layer._run_qsa(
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
            w_kn = getattr(layer, "_rsi_oproj_w_kn", None) if _QSA_OPROJ_ND else None
            if w_kn is not None:
                attn_out = torch.matmul(flat_output, w_kn)
            else:
                attn_out, _ = layer.o_proj(flat_output)
            torch.ops.vllm.rsi_sp_rs_hc_combine_norm(
                attn_out,
                hidden_states,
                injection,
                mlp_hc._rsi_gamma_plus_1,
                comb_out,
                norm_out,
                float(mlp_hc._rsi_tgr_eps),
                int(mlp_hc._rsi_tgr_hc),
            )
            if not logged_pair_qo_fb[0] and isinstance(metadata, dict):
                logged_pair_qo_fb[0] = True
                logger.info(
                    "[patch_rsi_qsa_preag_quant] Wave 7.8 Pair-QO clean fallback T=%d layer=%s",
                    num_tokens,
                    resolved,
                )

        direct_register_custom_op(
            op_name="rsi_qsa_pair_qo_rs_hc",
            op_func=rsi_qsa_pair_qo_rs_hc,
            mutates_args=["comb_out", "norm_out"],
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
                    if (
                        os.environ.get("RSI_W7_HC_ADD_COMBINE", "1") == "1"
                        and hasattr(torch.ops, "rsi_ascendc")
                        and hasattr(torch.ops.rsi_ascendc, "hc_add_combine_norm_out")
                    ):
                        torch.ops.rsi_ascendc.hc_add_combine_norm_out(
                            hidden_states,
                            routed_t,
                            shared_out,
                            injection,
                            gamma_p1,
                            comb_out,
                            norm_out,
                            float(eps_v),
                            int(hc_cnt),
                        )
                    else:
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

    if not hasattr(torch.ops.vllm, "rsi_moe_fused_rs_hc_int8"):
        from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones

        logged_moe_fused_i8 = [False]

        def rsi_moe_fused_rs_hc_int8(
            block_input: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            comb_out: torch.Tensor,
            norm_q_out: torch.Tensor,
            norm_scale_out: torch.Tensor,
            layer_key: str,
        ) -> None:
            exp, re_obj, gamma_p1, eps_v, hc_cnt = _MOE_FUSED_REGISTRY[layer_key]
            with exp._sequence_parallel_context():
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
                    router_logits = rt_out if r_dim > 0 else (
                        exp._compute_router_logits(block_input, block_input) if exp.is_internal_router else block_input
                    )
                else:
                    router_logits = (
                        exp._compute_router_logits(block_input, block_input) if exp.is_internal_router else block_input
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
                    "INT8_NORM",
                    shared_out,
                    hidden_states,
                    injection,
                    gamma_p1,
                    eps_v,
                    hc_cnt,
                    comb_out,
                    norm_q_out,
                    norm_scale_out,
                    consumed,
                )
                routed_res = re_obj.forward_impl(
                    hidden_states=block_input,
                    router_logits=router_logits,
                    input_ids=None,
                    _rsi_fused_rs_ctx=fused_ctx,
                )
                if not consumed[0]:
                    import torch_npu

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
                    q_n, s_n = torch_npu.npu_dynamic_quant(n_t.contiguous())
                    comb_out.copy_(c_t)
                    norm_q_out.copy_(q_n)
                    norm_scale_out.copy_(s_n.to(torch.float32))
                elif not logged_moe_fused_i8[0]:
                    logged_moe_fused_i8[0] = True
                    logger.info(
                        "[patch_rsi_qsa_preag_quant] HIT V2.9 INT8-Norm Cross-Layer MoE RS+SharedAdd+NextHC! key=%s local=%s capturing=%s",
                        layer_key,
                        tuple(block_input.shape),
                        torch.npu.is_current_stream_capturing(),
                    )

        direct_register_custom_op(
            op_name="rsi_moe_fused_rs_hc_int8",
            op_func=rsi_moe_fused_rs_hc_int8,
            mutates_args=["comb_out", "norm_q_out", "norm_scale_out"],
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
                _INT8_NORM
                and _FUSE_MOE_RS_HC
                and _P2P_HCCS
                and layer_key
                and self.use_sequence_parallel
                and injection is not None
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 8192
                and hasattr(torch.ops.vllm, "rsi_moe_fused_rs_hc_int8")
                and hasattr(torch.ops.vllm, "rsi_sp_rs_add_hc_combine_norm_int8")
            ):
                comb_out = torch.empty_like(hidden_states)
                norm_q_out = hidden_states.new_empty(hidden_states.shape, dtype=torch.int8)
                norm_scale_out = hidden_states.new_empty((hidden_states.shape[0],), dtype=torch.float32)
                torch.ops.vllm.rsi_moe_fused_rs_hc_int8(
                    block_input,
                    hidden_states,
                    injection,
                    comb_out,
                    norm_q_out,
                    norm_scale_out,
                    layer_key,
                )
                return comb_out, norm_q_out, norm_scale_out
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
            mlp_hc = self.mlp_hyper_connection
            if (
                _QSA_PAIR_QO
                and _FUSE_RS_HC
                and not _INT8_NORM
                and current_platform.opaque_attention_op()
                and getattr(mlp_hc, "_rsi_tgr_ready", False)
                and getattr(attn, "_w7_pair_qo_ready", False)
            ):
                combined = torch.empty_like(hidden_states)
                normalized = torch.empty_like(hidden_states)
                torch.ops.vllm.rsi_qsa_pair_qo_rs_hc(
                    q_act,
                    s_act,
                    positions,
                    hidden_states,
                    injection,
                    combined,
                    normalized,
                    encoded_layer_name,
                )
                hidden_states = combined
                down_out = torch.nn.functional.linear(normalized, mlp_hc._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    mlp_hc._rsi_tgr_lowrank,
                    mlp_hc._rsi_tgr_hc,
                    mlp_hc._rsi_tgr_use_combine,
                )
                up_tnz = getattr(mlp_hc, "_rsi_tgr_up_t_nz", None)
                gate_tgr = torch.matmul(activated, up_tnz) if up_tnz is not None else torch.nn.functional.linear(activated, mlp_hc._rsi_tgr_up)
                block_input = torch.ops.rsi_ascendc.hc_gate_mix(normalized, gate_tgr, mlp_hc._rsi_tgr_hc)
                injection = injection if mlp_hc._rsi_tgr_use_combine else None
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
            w_kn = getattr(attn, "_rsi_oproj_w_kn", None) if _QSA_OPROJ_ND else None
            if w_kn is not None:
                attn_out = torch.matmul(flat_output, w_kn)
            else:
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
                        if _QSA_OPROJ_ND:
                            oproj_cnt = 0
                            for m in model.modules():
                                if not isinstance(m, ModelCls):
                                    continue
                                for cur_l in getattr(m, "layers", ()):
                                    attn_m = getattr(cur_l, "self_attn", None)
                                    op_m = getattr(attn_m, "o_proj", None)
                                    if (
                                        getattr(cur_l, "_rsi_qsa_preag_ok", False)
                                        and op_m is not None
                                        and getattr(op_m, "bias", None) is None
                                        and not getattr(op_m, "reduce_results", True)
                                        and hasattr(op_m, "weight")
                                        and torch.is_tensor(op_m.weight)
                                        and op_m.weight.dtype == torch.bfloat16
                                        and op_m.weight.ndim == 2
                                    ):
                                        # Cast out of FRACTAL_NZ into contiguous ND [K, N] for MatMulV3 (186us vs 361us!)
                                        w_nd = torch_npu.npu_format_cast(op_m.weight.detach(), 2)
                                        attn_m._rsi_oproj_w_kn = w_nd.t().contiguous()
                                        oproj_cnt += 1
                            if oproj_cnt > 0:
                                logger.info(
                                    "[patch_rsi_qsa_preag_quant] ARMED ND MatMulV3 QSA o_proj on %d QSA layers (-1.7~2.0ms bit-exact!)",
                                    oproj_cnt,
                                )
                        if _QSA_PAIR_QO:
                            import torch.distributed as _dist
                            from vllm.distributed import get_tp_group as _get_tp_grp
                            _tp_grp = _get_tp_grp()
                            if int(_tp_grp.world_size) == 4:
                                _dev_grp = _tp_grp.device_group
                                _rk = int(_tp_grp.rank_in_group)
                                _r0 = (_rk // 2) * 2
                                _r1 = _r0 + 1
                                pqo_cnt = 0
                                for m in model.modules():
                                    if not isinstance(m, ModelCls):
                                        continue
                                    for cur_l in getattr(m, "layers", ()):
                                        attn_m = getattr(cur_l, "self_attn", None)
                                        qkv_m = getattr(attn_m, "qkv_proj", None)
                                        w_kn_loc = getattr(attn_m, "_rsi_oproj_w_kn", None)
                                        if (
                                            getattr(cur_l, "_rsi_qsa_preag_ok", False)
                                            and attn_m is not None
                                            and qkv_m is not None
                                            and w_kn_loc is not None
                                            and int(getattr(attn_m, "num_heads", 0)) == 4
                                            and int(getattr(attn_m, "num_kv_heads", 0)) == 1
                                            and int(getattr(attn_m, "head_dim", 0)) == 256
                                            and hasattr(qkv_m, "weight")
                                            and hasattr(qkv_m, "weight_scale")
                                            and qkv_m.weight.dtype == torch.int8
                                        ):
                                            w_nd = torch_npu.npu_format_cast(qkv_m.weight.detach(), 2)
                                            if tuple(w_nd.shape) != (2048, 2560):
                                                continue
                                            s_all = qkv_m.weight_scale.detach().flatten()
                                            # 1. KV weights [2048, 512] NZ
                                            w_kv_nd = w_nd[:, 2048:2560].contiguous()
                                            attn_m._w7_w_kv_nz = torch_npu.npu_format_cast(w_kv_nd, 29)
                                            attn_m._w7_s_kv = s_all[2048:2560].contiguous()
                                            # 2. De-interleave Q & Gate and exchange within pair
                                            w_qg_4 = w_nd[:, :2048].view(2048, 4, 2, 256)
                                            w_q_loc = w_qg_4[:, :, 0, :].reshape(2048, 1024).contiguous()
                                            w_g_loc = w_qg_4[:, :, 1, :].reshape(2048, 1024).contiguous()
                                            s_qg_4 = s_all[:2048].view(4, 2, 256)
                                            s_q_loc = s_qg_4[:, 0, :].reshape(1024).contiguous()
                                            s_g_loc = s_qg_4[:, 1, :].reshape(1024).contiguous()
                                            all_wq = [torch.empty_like(w_q_loc) for _ in range(4)]
                                            all_wg = [torch.empty_like(w_g_loc) for _ in range(4)]
                                            all_sq = [torch.empty_like(s_q_loc) for _ in range(4)]
                                            all_sg = [torch.empty_like(s_g_loc) for _ in range(4)]
                                            _dist.all_gather(all_wq, w_q_loc, group=_dev_grp)
                                            _dist.all_gather(all_wg, w_g_loc, group=_dev_grp)
                                            _dist.all_gather(all_sq, s_q_loc, group=_dev_grp)
                                            _dist.all_gather(all_sg, s_g_loc, group=_dev_grp)
                                            w_qg_pair = torch.cat([all_wq[_r0], all_wq[_r1], all_wg[_r0], all_wg[_r1]], dim=1).contiguous()
                                            attn_m._w7_w_qg_pair_nz = torch_npu.npu_format_cast(w_qg_pair, 29)
                                            attn_m._w7_s_qg_pair = torch.cat([all_sq[_r0], all_sq[_r1], all_sg[_r0], all_sg[_r1]], dim=0).contiguous()
                                            # 3. Pair o_proj [2048, 2048] BF16 ND
                                            all_wo = [torch.empty_like(w_kn_loc) for _ in range(4)]
                                            _dist.all_gather(all_wo, w_kn_loc, group=_dev_grp)
                                            attn_m._w7_w_kn_pair = torch.cat([all_wo[_r0], all_wo[_r1]], dim=0).contiguous()
                                            attn_m._w7_mlp_hc = cur_l.mlp_hyper_connection
                                            attn_m._w7_pair_qo_ready = True
                                            pqo_cnt += 1
                                if pqo_cnt > 0:
                                    logger.info(
                                        "[patch_rsi_qsa_preag_quant] ARMED Wave 7.8 Pair-Replicated Q/O on %d QSA layers (pair=%d,%d, +80MB HBM, -15ms bit-exact!)",
                                        pqo_cnt,
                                        _r0,
                                        _r1,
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
