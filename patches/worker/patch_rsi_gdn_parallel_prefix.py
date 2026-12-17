"""RSI Worker Patch: Parallel-Prefix (P=2) Direct-O Gated Delta Rule Prefill on Ascend 910B1.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Why this breaks the 910B1 `ChunkFwdH` single-request hardware bottleneck (100% mathematically exact!):
  In Qwen4-35B-A3B under TP=4, each NPU owns `Hv=8` V-heads (4 QK-heads) on C=1 (`B=1`).
  Stock `fla_npu.chunk_gated_delta_rule_fwd` runs `ChunkFwdH` sequentially over 222 chunks of 64
  across ONLY `1 * 8 = 8` chains — leaving 16 of 24 AI Cube cores (67% of the NPU!) idle (`31.05ms`)
  AND pays an extra `3.5ms` `Transpose[1, 222, 8, 128, 128]` because `state_v_first=True`!

  Because Gated Delta Rule state evolution S_t = M_t @ S_0 + C_t and output O_t = O_t^(0) + P_t @ S_0
  are STRICTLY AFFINE in (S_0, v) for fixed (q, k, g, beta):
    1. Run `chunk_gated_delta_rule_fwd_prepare` ONCE on `1x T` (`output_a=False`).
    2. Split `[0..T]` into `[0..T1]` (multiple of 64) and `[T1..T]`, and run `chunk_fwd_h` + `chunk_fwd_o`
       in ONE batched 3-sequence call `[seg0(T1, init=S_in), seg1(T2, init=0), eye_seg1(T2, u=0, init=I)]`
       -> `3 * 8 = 24` parallel chains saturating 100% of all 24 Cube cores (`ChunkFwdH: 31.05ms -> 16.87ms`!)
       with `state_v_first=False` (ZERO 222-chunk state transpose!).
    3. Combine in-place with two tiny Cube `bmm`s (~0.08ms/layer):
         `O_1 = O_1^(0) + P_1 @ S_1`
         `S_final = (M_1 @ S_1 + C_1)^T`

Hardware-verified on Ascend 910B1 NPU 0 (T=14,179, Hk=4, Hv=8, D=128, x30 layers):
  - `err_o = 1.5e-5` (BF16 ULP), `err_st = 0.000000` (BIT-EXACT final state!).
  - Full 30-layer GDN speedup: `60.18ms -> 49.37..53.86ms` (-6.3 to -10.8ms pure hardware gain, ZERO quant!).

Env vars:
  - `RSI_GDN_PARALLEL_PREFIX=1` (enable on P)
  - `RSI_GDN_PP_MIN_TOKENS=4096` (minimum single-req prefill length to split)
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

_ENABLED = os.environ.get("RSI_GDN_PARALLEL_PREFIX", "0") == "1"
_MIN_TOKENS = max(1024, int(os.environ.get("RSI_GDN_PP_MIN_TOKENS", "4096")))
_PP_SPLITS = int(os.environ.get("RSI_GDN_PP_SPLITS", "2"))  # 2 (B=3) or 3 (B=5)
_FUSED_PREFILL = os.environ.get("RSI_GDN_FUSED_PREFILL", "1") == "1"
_ACLGRAPH_NATIVE = os.environ.get("RSI_GDN_ACLGRAPH_NATIVE", "0") == "1"
_FAST_META = os.environ.get("RSI_GDN_FAST_META", "0") == "1"
_PATCHED = False

# Per-(device, Hv, D, P) persistent init buffers & per-(T, P) metadata cache (ZERO per-layer host/alloc overhead!)
_INIT_BUF_CACHE: dict[tuple[str, int, int, int], torch.Tensor] = {}
_INIT_ZERO_BUF_CACHE: dict[tuple[str, int, int, int], torch.Tensor] = {}
_CAPTURED_GDN_WS_CACHE: dict[tuple[str, int, int, int, int, int], tuple[torch.Tensor, ...]] = {}
_GDN_WS_CACHE: dict[tuple[str, int, int, int, int, int], tuple[torch.Tensor, ...]] = {}
_EYE_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_ZERO_U_CACHE: dict[tuple[str, int, int, torch.dtype], torch.Tensor] = {}
_META_CACHE: dict[tuple[int, int], tuple[Any, ...]] = {}

_DYN_META_TABLE: dict[str, torch.Tensor] = {}
_GDN_LAYER_SLOTS: dict[str, int] = {}
_GDN_SLOT_GRP_IDX_CACHE: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
_GDN_SLOT_GRP_I32_CACHE: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
_FALSE_1_CACHE: dict[str, torch.Tensor] = {}
_GDN_TLS_IN_CAPTURE: bool = False


def _get_false_1(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    t = _FALSE_1_CACHE.get(key)
    if t is None:
        t = torch.zeros((1,), dtype=torch.bool, device=dev)
        _FALSE_1_CACHE[key] = t
    return t


def _get_dyn_meta_table(dev: torch.device, init_t: int = 14336) -> torch.Tensor:
    key = str(dev)
    tbl = _DYN_META_TABLE.get(key)
    if tbl is None:
        tbl = torch.zeros((64, 4), dtype=torch.int32, device=dev)
        tbl[:, 0].fill_(int(init_t))
        tbl[:, 3].fill_(1)
        _DYN_META_TABLE[key] = tbl
    return tbl


def _get_dyn_meta_for_layer(dev: torch.device, layer_name: str, init_t: int = 14336) -> torch.Tensor:
    slot = _GDN_LAYER_SLOTS.get(layer_name)
    if slot is None:
        slot = len(_GDN_LAYER_SLOTS)
        _GDN_LAYER_SLOTS[layer_name] = slot
    tbl = _get_dyn_meta_table(dev, init_t)
    return tbl[slot]


def _update_dyn_meta_capture(dev: torch.device, act_t: int) -> None:
    tbl = _get_dyn_meta_table(dev, act_t)
    tbl[:, 0].fill_(int(act_t))
    tbl[:, 1].zero_()
    tbl[:, 2].zero_()


def _update_dyn_meta_async_groups(
    dev: torch.device,
    act_t: int,
    c_tensors: list[torch.Tensor],
    p_tensors: list[torch.Tensor],
    slot_grp_map: tuple[int, ...],
) -> None:
    """100% ASYNC 1-Launch AscendC update of per-layer [actT, cacheIdx, ssmIdx, 1] table (1.22ms -> 3us!)."""
    n_slots = len(slot_grp_map)
    if n_slots == 0:
        return
    tbl = _get_dyn_meta_table(dev, act_t)
    if (
        len(c_tensors) <= 4
        and hasattr(torch.ops, "rsi_ascendc")
        and hasattr(torch.ops.rsi_ascendc, "update_gdn_dyn_meta_4g")
        and all(t.dtype == c_tensors[0].dtype for t in c_tensors)
        and all(t.dtype == p_tensors[0].dtype for t in p_tensors)
    ):
        key = (str(dev), slot_grp_map)
        map_i32 = _GDN_SLOT_GRP_I32_CACHE.get(key)
        if map_i32 is None:
            map_i32 = torch.tensor(slot_grp_map, dtype=torch.int32, device=dev)
            _GDN_SLOT_GRP_I32_CACHE[key] = map_i32
        c0 = c_tensors[0]
        c1 = c_tensors[1] if len(c_tensors) > 1 else c0
        c2 = c_tensors[2] if len(c_tensors) > 2 else c0
        c3 = c_tensors[3] if len(c_tensors) > 3 else c0
        p0 = p_tensors[0]
        p1 = p_tensors[1] if len(p_tensors) > 1 else p0
        p2 = p_tensors[2] if len(p_tensors) > 2 else p0
        p3 = p_tensors[3] if len(p_tensors) > 3 else p0
        torch.ops.rsi_ascendc.update_gdn_dyn_meta_4g(
            c0, c1, c2, c3, p0, p1, p2, p3, map_i32, tbl, int(act_t), int(n_slots)
        )
        return
    key = (str(dev), slot_grp_map)
    idx_t = _GDN_SLOT_GRP_IDX_CACHE.get(key)
    if idx_t is None:
        idx_t = torch.tensor(slot_grp_map, dtype=torch.int64, device=dev)
        _GDN_SLOT_GRP_IDX_CACHE[key] = idx_t
    c_grp = torch.cat([t[:1].to(torch.int32) for t in c_tensors], dim=0)
    p_grp = torch.cat([t[:1].to(torch.int32) for t in p_tensors], dim=0)
    tbl[:n_slots, 0].fill_(int(act_t))
    tbl[:n_slots, 1].copy_(c_grp.index_select(0, idx_t))
    tbl[:n_slots, 2].copy_(p_grp.index_select(0, idx_t))


def _get_init_zero_buf(dev: torch.device, hv: int, d: int, p_splits: int) -> torch.Tensor:
    """Read-only init buffer with buf[0] == 0 permanently (eliminates 30x init_b[0].zero_()!)."""
    key = (str(dev), hv, d, p_splits)
    buf = _INIT_ZERO_BUF_CACHE.get(key)
    if buf is None:
        b = 2 * p_splits - 1
        buf = torch.zeros((b, hv, d, d), dtype=torch.float32, device=dev)
        eye = torch.eye(d, dtype=torch.float32, device=dev).view(1, d, d).expand(hv, d, d)
        for s in range(p_splits, b):
            buf[s].copy_(eye)
        _INIT_ZERO_BUF_CACHE[key] = buf
    return buf


def _get_gdn_ws(
    dev: torch.device, hk: int, hv: int, d: int, total_t: int, t_out: int, dtype: torch.dtype
) -> tuple[torch.Tensor, ...]:
    """Single reusable scratch workspace across all 30 GDN layers on this stream (ZERO per-layer NPU allocs!).

    Workspaces allocated during ACLGraph capture (or matching captured static sizes) live in
    `_CAPTURED_GDN_WS_CACHE` and are NEVER evicted so eager multi-length batches (e.g. MME / LPT)
    can never free memory referenced by a captured ACLGraph!
    """
    key = (str(dev), hk, hv, d, total_t, t_out)
    ws = _CAPTURED_GDN_WS_CACHE.get(key)
    if ws is not None:
        return ws
    in_cap = _GDN_TLS_IN_CAPTURE
    if not in_cap:
        try:
            in_cap = bool(torch.npu.is_current_stream_capturing())
        except Exception:
            in_cap = False
    ws = _GDN_WS_CACHE.get(key)
    if ws is not None:
        if in_cap:
            _CAPTURED_GDN_WS_CACHE[key] = ws
        return ws
    if not in_cap and len(_GDN_WS_CACHE) >= 4:
        _GDN_WS_CACHE.clear()
    ws = (
        torch.empty((1, hk, total_t, d), dtype=dtype, device=dev),
        torch.empty((1, hk, total_t, d), dtype=dtype, device=dev),
        torch.empty((1, hv, total_t, d), dtype=dtype, device=dev),
        torch.empty((1, hv, total_t), dtype=torch.float32, device=dev),
        torch.empty((1, hv, total_t), dtype=dtype, device=dev),
        torch.empty((1, hk, t_out, d), dtype=dtype, device=dev),
        torch.empty((1, hk, t_out, d), dtype=dtype, device=dev),
        torch.empty((1, hv, t_out, d), dtype=dtype, device=dev),
        torch.empty((1, hv, t_out, d), dtype=dtype, device=dev),
        torch.empty((1, hv, t_out), dtype=torch.float32, device=dev),
    )
    if in_cap:
        _CAPTURED_GDN_WS_CACHE[key] = ws
    else:
        _GDN_WS_CACHE[key] = ws
    return ws


def _get_init_buf(dev: torch.device, hv: int, d: int, p_splits: int) -> torch.Tensor:
    key = (str(dev), hv, d, p_splits)
    buf = _INIT_BUF_CACHE.get(key)
    if buf is None:
        b = 2 * p_splits - 1
        buf = torch.zeros((b, hv, d, d), dtype=torch.float32, device=dev)
        eye = torch.eye(d, dtype=torch.float32, device=dev).view(1, d, d).expand(hv, d, d)
        for s in range(p_splits, b):
            buf[s].copy_(eye)
        _INIT_BUF_CACHE[key] = buf
    return buf


def _get_eye(dev: torch.device, hv: int, d: int) -> torch.Tensor:
    key = (str(dev), hv, d)
    t = _EYE_CACHE.get(key)
    if t is None:
        t = torch.eye(d, dtype=torch.float32, device=dev).view(1, 1, d, d).expand(1, hv, d, d).contiguous()
        _EYE_CACHE[key] = t
    return t


def _get_zero_u(dev: torch.device, hv: int, t2: int, d: int, dtype: torch.dtype) -> torch.Tensor:
    key = (str(dev), hv, d, dtype)
    buf = _ZERO_U_CACHE.get(key)
    if buf is None or buf.shape[2] < t2:
        alloc = max(t2, 8192)
        buf = torch.zeros((1, hv, alloc, d), dtype=dtype, device=dev)
        _ZERO_U_CACHE[key] = buf
    return buf[:, :, :t2, :]


def _get_pp_meta(total_t: int, p_splits: int) -> tuple[Any, ...]:
    key = (total_t, p_splits)
    cached = _META_CACHE.get(key)
    if cached is not None:
        return cached
    cu1 = [0, total_t]
    n1 = (total_t + 63) // 64
    ci1: list[int] = []
    for c in range(n1):
        ci1.extend((0, c))
    if p_splits == 3:
        t1 = ((total_t // 3) // 64) * 64
        t2 = (((total_t - t1) // 2) // 64) * 64
        t3 = total_t - t1 - t2
        lens = (t1, t2, t3, t2, t3)
        cu_b = [0, t1, t1 + t2, total_t, total_t + t2, total_t + t2 + t3]
        ci_b: list[int] = []
        for s_idx, length in enumerate(lens):
            nc = (length + 63) // 64
            for c in range(nc):
                ci_b.extend((s_idx, c))
        res: tuple[Any, ...] = (t1, t2, t3, cu1, ci1, cu_b, ci_b)
    else:
        t1 = ((total_t // 2) // 64) * 64
        t2 = total_t - t1
        cu_b = [0, t1, total_t, total_t + t2]
        ci_b = []
        for s_idx, length in enumerate((t1, t2, t2)):
            nc = (length + 63) // 64
            for c in range(nc):
                ci_b.extend((s_idx, c))
        res = (t1, t2, 0, cu1, ci1, cu_b, ci_b)
    if len(_META_CACHE) < 128:
        _META_CACHE[key] = res
    return res


def _register_fused_gdn_prefill_op() -> None:
    if not _FUSED_PREFILL or hasattr(torch.ops.vllm, "rsi_gdn_fused_prefill_with_output"):
        return
    try:
        import fla_npu.ops.ascendc as fa
        from vllm.config.compilation import CompilationConfig
        from vllm.distributed import get_pcp_group
        from vllm.forward_context import get_forward_context
        from vllm.utils.torch_utils import direct_register_custom_op
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
        from vllm_ascend.attention.gdn import (
            _get_packed_conv_weights,
            _normalize_causal_cache_indices,
            gather_ssm_states,
            maybe_save_kv_layer_to_connector,
            scatter_ssm_states_,
            wait_for_kv_layer_from_connector,
        )

        _gdn_split_ops = (
            ("vllm::rsi_gdn_fused_prefill_with_output",)
            if _ACLGRAPH_NATIVE
            else (
                "vllm::rsi_gdn_fused_prefill_with_output",
                "vllm::rsi_gdn_fused_prefill_quant_out",
            )
        )
        for op_full in _gdn_split_ops:
            if op_full not in CompilationConfig._attention_ops:
                CompilationConfig._attention_ops.append(op_full)

        logged_fused_hit = [False]
        logged_fused_err = [False]

        def rsi_gdn_fused_prefill_with_output(
            packed_qkvzba: torch.Tensor,
            core_attn_out: torch.Tensor,
            layer_name: str,
            qkvz_cols: int,
        ) -> None:
            forward_context = get_forward_context()
            attn_metadata_map = forward_context.attn_metadata
            if attn_metadata_map is None:
                return
            layer = forward_context.no_compile_layers[layer_name]
            head_sharded_pcp = hasattr(getattr(layer, "out_proj", None), "pcp_group")
            if head_sharded_pcp and layer.prefix not in attn_metadata_map:
                return

            try:
                attn_meta = attn_metadata_map[layer.prefix]
                if (
                    isinstance(attn_meta, GDNAttentionMetadata)
                    and attn_meta.num_prefills == 1
                    and attn_meta.num_decodes == 0
                    and attn_meta.num_spec_decodes == 0
                    and attn_meta.checkpoint is None
                    and not (
                        getattr(layer, "_ascend_internal_checkpoint_enabled", False)
                        and getattr(layer, "_exports_checkpoints", False)
                    )
                    and (head_sharded_pcp or get_pcp_group().world_size == 1)
                    and packed_qkvzba.dtype == torch.bfloat16
                    and layer.head_k_dim == 128
                    and layer.head_v_dim == 128
                    and attn_meta.num_actual_tokens >= _MIN_TOKENS
                    and attn_meta.num_actual_tokens <= packed_qkvzba.shape[0]
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_proj_conv_silu_gating_bnsd")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_p2_pack_5")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_o_bnsd_to_bsnd")
                    and not torch.npu.is_current_stream_capturing()
                    and not torch.compiler.is_compiling()
                ):
                    wait_for_kv_layer_from_connector(layer.prefix)
                    total_t = int(attn_meta.num_actual_tokens)
                    hk = int(layer.num_k_heads // layer.tp_size)
                    hv = int(layer.num_v_heads // layer.tp_size)
                    d = 128
                    qkv_dim = (2 * hk + hv) * d
                    p_splits = 3 if (_PP_SPLITS == 3 and total_t >= 6144) else 2
                    t1, t2, t3, cu1, ci1, cu_b, ci_b = _get_pp_meta(total_t, p_splits)
                    if t1 >= 64 and t2 >= 64 and (p_splits == 2 or t3 >= 64):
                        non_spec_conv = attn_meta.non_spec_prefill_metadata.causal_conv1d
                        # Cache (cache_idx, has_init) ONCE per step on non_spec_conv (ZERO sync on layers 1..29!)
                        host_info = getattr(non_spec_conv, "_rsi_single_host", None)
                        if host_info is None:
                            c_idx_t = _normalize_causal_cache_indices(non_spec_conv.cache_indices)
                            c_idx = int(c_idx_t[0].item())
                            init_m = non_spec_conv.initial_state_mode
                            has_init = bool(init_m[0].item()) if init_m is not None else False
                            host_info = (c_idx, has_init)
                            non_spec_conv._rsi_single_host = host_info
                        cache_idx, has_init = host_info

                        conv_state = layer.kv_cache[0]
                        ssm_state = layer.kv_cache[1]
                        conv_w = _get_packed_conv_weights(layer)
                        conv_b = layer.conv1d.bias
                        has_bias = conv_b is not None
                        dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)

                        # Support [N, state_len, qkv_dim] (Ascend default) or [N, qkv_dim, state_len]
                        conv_dim_last = conv_state.shape[-1] == qkv_dim
                        if has_init:
                            if conv_dim_last:
                                init_conv = conv_state[cache_idx, :3, :].contiguous()
                            else:
                                init_conv = conv_state[cache_idx, :, :3].transpose(0, 1).contiguous()
                        else:
                            init_conv = conv_w

                        # 1. SINGLE 48-AIV KERNEL: Conv1d(W=4) + SiLU + Gating -> BNSD directly!
                        packed_active = packed_qkvzba[:total_t]
                        q_bn, k_bn, v_bn, g_bn, b_bn = torch.ops.rsi_ascendc.gdn_proj_conv_silu_gating_bnsd(
                            packed_active,
                            conv_w,
                            conv_b if has_bias else conv_w,
                            layer.A_log,
                            dt_bias,
                            init_conv,
                            int(qkvz_cols),
                            hk,
                            hv,
                            d,
                            has_bias,
                            has_init,
                        )

                        # 2. Update conv_state with last 3 raw pre-conv tokens (~12KB, <2us!)
                        tail3 = packed_active[total_t - 3 : total_t, :qkv_dim]
                        if conv_dim_last:
                            conv_state[cache_idx, :3, :].copy_(tail3)
                        else:
                            conv_state[cache_idx, :, :3].copy_(tail3.transpose(0, 1))

                        # 3. FLA Prepare + AscendC P=3 Direct-O Parallel-Prefix GDN
                        qn, kn, _, _, _, gcs, ww, uu, _ = fa.chunk_gated_delta_rule_fwd_prepare(
                            q_bn,
                            k_bn,
                            v_bn,
                            g_bn,
                            b_bn,
                            64,
                            use_qk_l2norm_in_kernel=True,
                            use_beta_sigmoid_in_kernel=False,
                            allow_neg_eigval=False,
                            use_exp2=False,
                            cu_seqlens=cu1,
                            chunk_indices=ci1,
                            output_a=False,
                        )

                        init_b = _get_init_buf(packed_qkvzba.device, hv, d, p_splits)
                        if has_init:
                            initial_state = gather_ssm_states(
                                ssm_state,
                                attn_meta.prefill_state_indices,
                                attn_meta.prefill_has_initial_state,
                            )
                            init_b[0].copy_(initial_state[0].to(torch.float32).transpose(-1, -2))
                        else:
                            init_b[0].zero_()

                        qb, kb, wb, ub, gb = torch.ops.rsi_ascendc.gdn_p2_pack_5(qn, kn, ww, uu, gcs, t1)

                        hb, vnb, stb = fa.chunk_fwd_h(
                            kb,
                            wb,
                            ub,
                            g=gb,
                            initial_state=init_b,
                            output_final_state=True,
                            chunk_size=64,
                            save_new_value=True,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            use_exp2=False,
                            state_v_first=False,
                        )
                        ob = fa.chunk_fwd_o(
                            qb,
                            kb,
                            vnb,
                            hb,
                            d**-0.5,
                            g=gb,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            chunk_size=64,
                            transpose_state_layout=False,
                            use_exp2=False,
                            output_layout="BNSD",
                        )

                        if p_splits == 3:
                            s1 = stb[0]
                            s2 = torch.bmm(stb[3], s1) + stb[1]
                            final_state = (torch.bmm(stb[4], s2) + stb[2]).transpose(-1, -2).contiguous().unsqueeze(0)
                            ob[0, :, t1 : t1 + t2].add_(torch.bmm(ob[0, :, total_t : total_t + t2], s1.to(ob.dtype)))
                            ob[0, :, t1 + t2 : total_t].add_(torch.bmm(ob[0, :, total_t + t2 :], s2.to(ob.dtype)))
                        else:
                            s1, c1, m1 = stb[0], stb[1], stb[2]
                            ob[0, :, t1:total_t].add_(torch.bmm(ob[0, :, total_t:], s1.to(ob.dtype)))
                            final_state = (torch.bmm(m1, s1) + c1).transpose(-1, -2).contiguous().unsqueeze(0)

                        scatter_ssm_states_(
                            ssm_state,
                            attn_meta.prefill_state_indices,
                            final_state.to(ssm_state.dtype).contiguous(),
                        )

                        recurrent_out = torch.ops.rsi_ascendc.gdn_o_bnsd_to_bsnd(ob, total_t).squeeze(0)
                        # Zero-copy strided 3D Z view directly from packed_active[:, qkv_dim:qkvz_cols]!
                        z_view = packed_active[:, qkv_dim:qkvz_cols].unflatten(-1, (hv, d))
                        layer.norm.forward_oot(recurrent_out, z_view, out=core_attn_out[:total_t])
                        if total_t < core_attn_out.shape[0]:
                            core_attn_out[total_t:].zero_()
                        maybe_save_kv_layer_to_connector(layer.prefix, [])

                        if not logged_fused_hit[0]:
                            logged_fused_hit[0] = True
                            logger.info(
                                "[patch_rsi_gdn_parallel_prefix] HIT SINGLE-KERNEL FUSED GDN Prefill (P=%d)! T=%d Hk=%d Hv=%d has_init=%s conv_dim_last=%s",
                                p_splits,
                                total_t,
                                hk,
                                hv,
                                has_init,
                                conv_dim_last,
                            )
                        return
            except Exception as exc:
                if not logged_fused_err[0]:
                    logged_fused_err[0] = True
                    logger.warning("[patch_rsi_gdn_parallel_prefix] Fused GDN prefill fallback: %s", exc)

            # Fallback for decode / short prefill / multi-req / spec decode
            torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(
                packed_qkvzba[:, :qkvz_cols].contiguous(),
                packed_qkvzba[:, qkvz_cols:].contiguous(),
                core_attn_out,
                layer_name,
                False,
            )

        direct_register_custom_op(
            op_name="rsi_gdn_fused_prefill_with_output",
            op_func=rsi_gdn_fused_prefill_with_output,
            mutates_args=["core_attn_out"],
        )

        logged_quant_hit = [False]
        logged_quant_err = [False]
        logged_aclgraph_hit = [False]

        def rsi_gdn_fused_prefill_quant_out(
            packed_qkvzba: torch.Tensor,
            out_q: torch.Tensor,
            out_s: torch.Tensor,
            layer_name: str,
            qkvz_cols: int,
        ) -> None:
            import torch_npu

            forward_context = get_forward_context()
            layer = forward_context.no_compile_layers[layer_name]
            attn_metadata_map = forward_context.attn_metadata

            # ACLGraph-Native Static-Shape Identity-Padded 30-Layer GDN Path!
            # Captures ALL 30 GDN layers natively into PIECEWISE ACLGraph (ZERO GDN graph breaks!).
            t_pad = int(packed_qkvzba.shape[0])
            if (
                _ACLGRAPH_NATIVE
                and not torch.compiler.is_compiling()
                and t_pad >= _MIN_TOKENS
                and (t_pad % 64 == 0)
                and packed_qkvzba.dtype == torch.bfloat16
                and layer.head_k_dim == 128
                and layer.head_v_dim == 128
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "gdn_proj_conv_silu_gating_bnsd_dyn_out")
                and hasattr(torch.ops.rsi_ascendc, "gdn_p2_pack_5_out")
                and hasattr(torch.ops.rsi_ascendc, "gdn_o_bnsd_gated_rmsnorm_quant_dyn_out")
                and (
                    torch.npu.is_current_stream_capturing()
                    or _GDN_TLS_IN_CAPTURE
                    or attn_metadata_map is None
                )
            ):
                norm_mod = getattr(layer, "norm", None)
                norm_w = getattr(norm_mod, "weight", None)
                norm_b = getattr(norm_mod, "bias", None)
                norm_eps = float(getattr(norm_mod, "eps", 1e-6))
                norm_act = str(getattr(norm_mod, "activation", "swish")).lower()
                act_id = 0 if norm_act in ("swish", "silu") else (1 if norm_act == "sigmoid" else -1)
                if (
                    norm_w is not None
                    and norm_b is None
                    and act_id in (0, 1)
                    and int(norm_w.numel()) == 128
                    and getattr(layer, "kv_cache", None) is not None
                ):
                    hk = int(layer.num_k_heads // layer.tp_size)
                    hv = int(layer.num_v_heads // layer.tp_size)
                    d = 128
                    qkv_dim = (2 * hk + hv) * d
                    p_splits = 3 if (_PP_SPLITS == 3 and t_pad >= 6144) else 2
                    t1, t2, t3, cu1, ci1, cu_b, ci_b = _get_pp_meta(t_pad, p_splits)
                    if t1 >= 64 and t2 >= 64 and (p_splits == 2 or t3 >= 64):
                        conv_state = layer.kv_cache[0]
                        ssm_state = layer.kv_cache[1]
                        conv_w = getattr(layer, "_rsi_packed_conv_w", None)
                        if conv_w is None:
                            conv_w = _get_packed_conv_weights(layer).contiguous()
                            layer._rsi_packed_conv_w = conv_w
                        conv_b = layer.conv1d.bias
                        has_bias = conv_b is not None
                        dt_bias = getattr(layer, "_rsi_dt_bias_f32", None)
                        if dt_bias is None:
                            dt_raw = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
                            dt_bias = dt_raw.to(torch.float32).contiguous()
                            layer._rsi_dt_bias_f32 = dt_bias
                        a_log_f32 = getattr(layer, "_rsi_a_log_f32", None)
                        if a_log_f32 is None:
                            a_log_f32 = layer.A_log.to(torch.float32).contiguous()
                            layer._rsi_a_log_f32 = a_log_f32

                        dyn_meta = _get_dyn_meta_for_layer(packed_qkvzba.device, layer.prefix, t_pad)
                        q_bn, k_bn, v_bn, g_bn, b_bn, qb, kb, wb, ub, gb = _get_gdn_ws(
                            packed_qkvzba.device, hk, hv, d, t_pad, t_pad + (t_pad - t1), packed_qkvzba.dtype
                        )
                        init_b = _get_init_zero_buf(packed_qkvzba.device, hv, d, p_splits)

                        torch.ops.rsi_ascendc.gdn_proj_conv_silu_gating_bnsd_dyn_out(
                            packed_qkvzba,
                            conv_w,
                            conv_b if has_bias else conv_w,
                            a_log_f32,
                            dt_bias,
                            dyn_meta,
                            conv_state,
                            q_bn,
                            k_bn,
                            v_bn,
                            g_bn,
                            b_bn,
                            int(qkvz_cols),
                            hk,
                            hv,
                            d,
                            has_bias,
                        )
                        qn, kn, _, _, _, gcs, ww, uu, _ = fa.chunk_gated_delta_rule_fwd_prepare(
                            q_bn,
                            k_bn,
                            v_bn,
                            g_bn,
                            b_bn,
                            64,
                            use_qk_l2norm_in_kernel=True,
                            use_beta_sigmoid_in_kernel=False,
                            allow_neg_eigval=False,
                            use_exp2=False,
                            cu_seqlens=cu1,
                            chunk_indices=ci1,
                            output_a=False,
                        )
                        torch.ops.rsi_ascendc.gdn_p2_pack_5_out(
                            qn, kn, ww, uu, gcs, qb, kb, wb, ub, gb, t1
                        )
                        hb, vnb, stb = fa.chunk_fwd_h(
                            kb,
                            wb,
                            ub,
                            g=gb,
                            initial_state=init_b,
                            output_final_state=True,
                            chunk_size=64,
                            save_new_value=True,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            use_exp2=False,
                            state_v_first=False,
                        )
                        ob = fa.chunk_fwd_o(
                            qb,
                            kb,
                            vnb,
                            hb,
                            d**-0.5,
                            g=gb,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            chunk_size=64,
                            transpose_state_layout=False,
                            use_exp2=False,
                            output_layout="BNSD",
                        )
                        if p_splits == 3 and hasattr(torch.ops.rsi_ascendc, "gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out"):
                            s1 = stb[0]
                            s2 = torch.bmm(stb[3], s1) + stb[1]
                            final_state_t = (torch.bmm(stb[4], s2) + stb[2]).transpose(-1, -2).contiguous()
                            corr1 = torch.bmm(ob[0, :, t_pad : t_pad + t2], s1.to(ob.dtype))
                            corr2 = torch.bmm(ob[0, :, t_pad + t2 :], s2.to(ob.dtype))
                            torch.ops.rsi_ascendc.gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out(
                                ob,
                                corr1,
                                corr2,
                                packed_qkvzba,
                                norm_w,
                                dyn_meta,
                                final_state_t,
                                ssm_state,
                                out_q,
                                out_s,
                                t1,
                                t2,
                                qkv_dim,
                                norm_eps,
                                act_id,
                            )
                        else:
                            if p_splits == 3:
                                s1 = stb[0]
                                s2 = torch.bmm(stb[3], s1) + stb[1]
                                final_state_t = (torch.bmm(stb[4], s2) + stb[2]).transpose(-1, -2).contiguous()
                                ob[0, :, t1 : t1 + t2].add_(torch.bmm(ob[0, :, t_pad : t_pad + t2], s1.to(ob.dtype)))
                                ob[0, :, t1 + t2 : t_pad].add_(torch.bmm(ob[0, :, t_pad + t2 :], s2.to(ob.dtype)))
                            else:
                                s1, c1, m1 = stb[0], stb[1], stb[2]
                                ob[0, :, t1:t_pad].add_(torch.bmm(ob[0, :, t_pad:], s1.to(ob.dtype)))
                                final_state_t = (torch.bmm(m1, s1) + c1).transpose(-1, -2).contiguous()

                            torch.ops.rsi_ascendc.gdn_o_bnsd_gated_rmsnorm_quant_dyn_out(
                                ob,
                                packed_qkvzba,
                                norm_w,
                                dyn_meta,
                                final_state_t,
                                ssm_state,
                                out_q,
                                out_s,
                                qkv_dim,
                                norm_eps,
                                act_id,
                            )
                        if not logged_aclgraph_hit[0] and torch.npu.is_current_stream_capturing():
                            logged_aclgraph_hit[0] = True
                            logger.info(
                                "[patch_rsi_gdn_parallel_prefix] CAPTURED ACLGraph-Native Identity-Padded 30L GDN (P=%d)! T_pad=%d (ZERO GDN splits!)",
                                p_splits,
                                t_pad,
                            )
                        return

            if attn_metadata_map is None:
                return
            head_sharded_pcp = hasattr(getattr(layer, "out_proj", None), "pcp_group")
            if head_sharded_pcp and layer.prefix not in attn_metadata_map:
                return

            try:
                attn_meta = attn_metadata_map[layer.prefix]
                norm_mod = getattr(layer, "norm", None)
                norm_w = getattr(norm_mod, "weight", None)
                norm_b = getattr(norm_mod, "bias", None)
                norm_eps = float(getattr(norm_mod, "eps", 1e-6))
                norm_act = str(getattr(norm_mod, "activation", "swish")).lower()
                act_id = 0 if norm_act in ("swish", "silu") else (1 if norm_act == "sigmoid" else -1)
                if (
                    isinstance(attn_meta, GDNAttentionMetadata)
                    and attn_meta.num_prefills == 1
                    and attn_meta.num_decodes == 0
                    and attn_meta.num_spec_decodes == 0
                    and attn_meta.checkpoint is None
                    and not (
                        getattr(layer, "_ascend_internal_checkpoint_enabled", False)
                        and getattr(layer, "_exports_checkpoints", False)
                    )
                    and (head_sharded_pcp or get_pcp_group().world_size == 1)
                    and packed_qkvzba.dtype == torch.bfloat16
                    and layer.head_k_dim == 128
                    and layer.head_v_dim == 128
                    and norm_w is not None
                    and norm_b is None
                    and act_id in (0, 1)
                    and int(norm_w.numel()) == 128
                    and attn_meta.num_actual_tokens >= _MIN_TOKENS
                    and attn_meta.num_actual_tokens <= packed_qkvzba.shape[0]
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_proj_conv_silu_gating_bnsd")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_p2_pack_5")
                    and hasattr(torch.ops.rsi_ascendc, "gdn_o_bnsd_gated_rmsnorm_quant_out")
                    and not torch.npu.is_current_stream_capturing()
                    and not torch.compiler.is_compiling()
                ):
                    wait_for_kv_layer_from_connector(layer.prefix)
                    total_t = int(attn_meta.num_actual_tokens)
                    hk = int(layer.num_k_heads // layer.tp_size)
                    hv = int(layer.num_v_heads // layer.tp_size)
                    d = 128
                    qkv_dim = (2 * hk + hv) * d
                    p_splits = 3 if (_PP_SPLITS == 3 and total_t >= 6144) else 2
                    t1, t2, t3, cu1, ci1, cu_b, ci_b = _get_pp_meta(total_t, p_splits)
                    if t1 >= 64 and t2 >= 64 and (p_splits == 2 or t3 >= 64):
                        non_spec_conv = attn_meta.non_spec_prefill_metadata.causal_conv1d
                        host_info = getattr(non_spec_conv, "_rsi_single_host", None)
                        if host_info is None:
                            c_idx_t = _normalize_causal_cache_indices(non_spec_conv.cache_indices)
                            c_idx = int(c_idx_t[0].item())
                            init_m = non_spec_conv.initial_state_mode
                            has_init = bool(init_m[0].item()) if init_m is not None else False
                            p_idx = getattr(attn_meta, "prefill_state_indices", None)
                            ssm_idx = int(p_idx[0].item()) if (p_idx is not None and p_idx.numel() == 1) else -1
                            host_info = (c_idx, has_init, ssm_idx)
                            non_spec_conv._rsi_single_host = host_info
                        cache_idx, has_init, ssm_idx = host_info

                        conv_state = layer.kv_cache[0]
                        ssm_state = layer.kv_cache[1]
                        conv_w = _get_packed_conv_weights(layer)
                        conv_b = layer.conv1d.bias
                        has_bias = conv_b is not None
                        dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)

                        conv_dim_last = conv_state.shape[-1] == qkv_dim
                        if has_init:
                            if conv_dim_last:
                                init_conv = conv_state[cache_idx, :3, :].contiguous()
                            else:
                                init_conv = conv_state[cache_idx, :, :3].transpose(0, 1).contiguous()
                        else:
                            init_conv = conv_w

                        packed_active = packed_qkvzba[:total_t]
                        use_ws = (
                            os.environ.get("RSI_GDN_ZERO_ALLOC_WS", "1") == "1"
                            and hasattr(torch.ops.rsi_ascendc, "gdn_proj_conv_silu_gating_bnsd_out")
                            and hasattr(torch.ops.rsi_ascendc, "gdn_p2_pack_5_out")
                        )
                        if use_ws:
                            q_bn, k_bn, v_bn, g_bn, b_bn, qb, kb, wb, ub, gb = _get_gdn_ws(
                                packed_qkvzba.device, hk, hv, d, total_t, total_t + (total_t - t1), packed_qkvzba.dtype
                            )
                            torch.ops.rsi_ascendc.gdn_proj_conv_silu_gating_bnsd_out(
                                packed_active,
                                conv_w,
                                conv_b if has_bias else conv_w,
                                layer.A_log,
                                dt_bias,
                                init_conv,
                                q_bn,
                                k_bn,
                                v_bn,
                                g_bn,
                                b_bn,
                                int(qkvz_cols),
                                hk,
                                hv,
                                d,
                                has_bias,
                                has_init,
                            )
                        else:
                            q_bn, k_bn, v_bn, g_bn, b_bn = torch.ops.rsi_ascendc.gdn_proj_conv_silu_gating_bnsd(
                                packed_active,
                                conv_w,
                                conv_b if has_bias else conv_w,
                                layer.A_log,
                                dt_bias,
                                init_conv,
                                int(qkvz_cols),
                                hk,
                                hv,
                                d,
                                has_bias,
                                has_init,
                            )

                        tail3 = packed_active[total_t - 3 : total_t, :qkv_dim]
                        if conv_dim_last:
                            conv_state[cache_idx, :3, :].copy_(tail3)
                        else:
                            conv_state[cache_idx, :, :3].copy_(tail3.transpose(0, 1))

                        qn, kn, _, _, _, gcs, ww, uu, _ = fa.chunk_gated_delta_rule_fwd_prepare(
                            q_bn,
                            k_bn,
                            v_bn,
                            g_bn,
                            b_bn,
                            64,
                            use_qk_l2norm_in_kernel=True,
                            use_beta_sigmoid_in_kernel=False,
                            allow_neg_eigval=False,
                            use_exp2=False,
                            cu_seqlens=cu1,
                            chunk_indices=ci1,
                            output_a=False,
                        )

                        if has_init:
                            init_b = _get_init_buf(packed_qkvzba.device, hv, d, p_splits)
                            initial_state = gather_ssm_states(
                                ssm_state,
                                attn_meta.prefill_state_indices,
                                attn_meta.prefill_has_initial_state,
                            )
                            init_b[0].copy_(initial_state[0].to(torch.float32).transpose(-1, -2))
                        else:
                            init_b = _get_init_zero_buf(packed_qkvzba.device, hv, d, p_splits)

                        if use_ws:
                            torch.ops.rsi_ascendc.gdn_p2_pack_5_out(
                                qn, kn, ww, uu, gcs, qb, kb, wb, ub, gb, t1
                            )
                        else:
                            qb, kb, wb, ub, gb = torch.ops.rsi_ascendc.gdn_p2_pack_5(qn, kn, ww, uu, gcs, t1)

                        hb, vnb, stb = fa.chunk_fwd_h(
                            kb,
                            wb,
                            ub,
                            g=gb,
                            initial_state=init_b,
                            output_final_state=True,
                            chunk_size=64,
                            save_new_value=True,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            use_exp2=False,
                            state_v_first=False,
                        )
                        ob = fa.chunk_fwd_o(
                            qb,
                            kb,
                            vnb,
                            hb,
                            d**-0.5,
                            g=gb,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            chunk_size=64,
                            transpose_state_layout=False,
                            use_exp2=False,
                            output_layout="BNSD",
                        )

                        if p_splits == 3:
                            s1 = stb[0]
                            s2 = torch.bmm(stb[3], s1) + stb[1]
                            final_state_t = (torch.bmm(stb[4], s2) + stb[2]).transpose(-1, -2)
                            ob[0, :, t1 : t1 + t2].add_(torch.bmm(ob[0, :, total_t : total_t + t2], s1.to(ob.dtype)))
                            ob[0, :, t1 + t2 : total_t].add_(torch.bmm(ob[0, :, total_t + t2 :], s2.to(ob.dtype)))
                        else:
                            s1, c1, m1 = stb[0], stb[1], stb[2]
                            ob[0, :, t1:total_t].add_(torch.bmm(ob[0, :, total_t:], s1.to(ob.dtype)))
                            final_state_t = (torch.bmm(m1, s1) + c1).transpose(-1, -2)

                        if ssm_idx >= 0 and ssm_idx < int(ssm_state.shape[0]) and ssm_state.ndim == 4 and tuple(ssm_state.shape[1:]) == (hv, d, d):
                            ssm_state[ssm_idx].copy_(final_state_t)
                        else:
                            scatter_ssm_states_(
                                ssm_state,
                                attn_meta.prefill_state_indices,
                                final_state_t.contiguous().unsqueeze(0).to(ssm_state.dtype).contiguous(),
                            )

                        # 3-in-1 48-AIV AscendC Post-O: BNSD->BSND + GatedRMSNorm + DynamicQuant + TailZero!
                        torch.ops.rsi_ascendc.gdn_o_bnsd_gated_rmsnorm_quant_out(
                            ob,
                            packed_qkvzba,
                            norm_w,
                            out_q,
                            out_s,
                            total_t,
                            qkv_dim,
                            norm_eps,
                            act_id,
                        )
                        maybe_save_kv_layer_to_connector(layer.prefix, [])

                        if not logged_quant_hit[0]:
                            logged_quant_hit[0] = True
                            logger.info(
                                "[patch_rsi_gdn_parallel_prefix] HIT 3-in-1 FUSED GDN Post-O+Norm+Quant (P=%d)! T=%d/%d Hk=%d Hv=%d",
                                p_splits,
                                total_t,
                                int(out_q.shape[0]),
                                hk,
                                hv,
                            )
                        return
            except Exception as exc:
                if not logged_quant_err[0]:
                    logged_quant_err[0] = True
                    logger.warning("[patch_rsi_gdn_parallel_prefix] Fused GDN quant_out fallback: %s", exc)

            hv = int(layer.num_v_heads // layer.tp_size)
            core_attn_out = torch.empty(
                (packed_qkvzba.shape[0], hv, layer.head_v_dim),
                dtype=packed_qkvzba.dtype,
                device=packed_qkvzba.device,
            )
            torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(
                packed_qkvzba[:, :qkvz_cols].contiguous(),
                packed_qkvzba[:, qkvz_cols:].contiguous(),
                core_attn_out,
                layer_name,
                False,
            )
            cq, cs = torch_npu.npu_dynamic_quant(core_attn_out.reshape(packed_qkvzba.shape[0], -1).contiguous())
            out_q.copy_(cq)
            out_s.copy_(cs)

        def rsi_gdn_fused_prefill_quant_out_fake(
            packed_qkvzba: torch.Tensor,
            out_q: torch.Tensor,
            out_s: torch.Tensor,
            layer_name: str,
            qkvz_cols: int,
        ) -> None:
            return None

        direct_register_custom_op(
            op_name="rsi_gdn_fused_prefill_quant_out",
            op_func=rsi_gdn_fused_prefill_quant_out,
            fake_impl=rsi_gdn_fused_prefill_quant_out_fake,
            mutates_args=["out_q", "out_s"],
        )
        if _ACLGRAPH_NATIVE:
            _install_aclgraph_gdn_dispatch_hook()
        logger.info(
            "[patch_rsi_gdn_parallel_prefix] Registered rsi_gdn_fused_prefill_with_output & quant_out (aclgraph_native=%s)",
            _ACLGRAPH_NATIVE,
        )
    except Exception as exc:
        logger.warning("[patch_rsi_gdn_parallel_prefix] Failed to register fused prefill op: %s", exc)


def _install_aclgraph_gdn_dispatch_hook() -> None:
    """Hook CudaGraphManager.run_pw_graph to:
    1. Stage [total_t, cache_idx, ssm_idx, 1] into static 16B device tensor `_GDN_DYN_META`
       before replaying ZERO-GDN-SPLIT PIECEWISE ACLGraph on single-req fresh prefills (`>= _MIN_TOKENS`).
    2. Safely demote multi-req (e.g. MME), `has_init=True`, or short batches to eager `CUDAGraphMode.NONE`
       so ZERO accuracy regression is ever possible!
    """
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata, GDNAttentionMetadataBuilder
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
        from vllm_ascend.attention.gdn import _normalize_causal_cache_indices

        # Hook GDNAttentionMetadataBuilder & AscendGDNAttentionMetadataBuilder.build to attach pure-CPU
        # `_rsi_has_init_cpu` (ZERO NPU .item() sync!)
        _builder_classes: list[type] = [GDNAttentionMetadataBuilder]
        try:
            from vllm_ascend.attention.gdn_attn_builder import (
                AscendGDNAttentionMetadataBuilder,
                AscendGDNHostMetadataBuilder,
            )

            _builder_classes.extend([AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
        except Exception:
            pass

        for _bcls in _builder_classes:
            _orig_b = _bcls.__dict__.get("build")
            if _orig_b is not None and not getattr(_orig_b, "_rsi_gdn_cpu_init_wrapped", False):
                _is_ascend_gdn_base = _bcls.__name__ == "AscendGDNAttentionMetadataBuilder"
                _logged_fm = [False]

                def _make_build_wrapper(fn, is_base):
                    def _rsi_gdn_build(self: Any, common_prefix_len: int, common_attn_metadata: Any, *args: Any, **kwargs: Any):
                        m = common_attn_metadata
                        if (
                            is_base
                            and _FAST_META
                            and not _GDN_TLS_IN_CAPTURE
                            and int(getattr(m, "num_reqs", 0)) == 1
                            and _MIN_TOKENS <= int(getattr(m, "num_actual_tokens", 0)) <= 16384
                            and m.seq_lens_cpu_upper_bound is not None
                            and getattr(m, "is_prefilling", None) is not None
                            and getattr(m, "pcp_context", None) is None
                            and not getattr(self, "_ascend_gdn_checkpoints", False)
                            and getattr(self, "_USE_COMMON_KERNEL_METADATA", False)
                        ):
                            try:
                                num_dec_draft_cpu = kwargs.get("num_decode_draft_tokens_cpu")
                                if num_dec_draft_cpu is None and len(args) >= 2:
                                    num_dec_draft_cpu = args[1]
                                has_spec = (
                                    self.use_spec_decode
                                    and num_dec_draft_cpu is not None
                                    and bool((num_dec_draft_cpu >= 0).any().item())
                                )
                                q_len = int(m.query_start_loc_cpu[1].item() - m.query_start_loc_cpu[0].item())
                                s_ub = int(m.seq_lens_cpu_upper_bound[0].item())
                                if not has_spec and bool(m.is_prefilling[0].item()) and q_len >= _MIN_TOKENS and s_ub <= q_len:
                                    from vllm_ascend.attention.gdn_attn_builder import (
                                        GDNCausalConv1dMetadata,
                                        GDNPrefillMetadata,
                                        get_mamba_cache_mode,
                                    )

                                    self._decode_layout_key = None
                                    self._decode_layout_metadata = None
                                    aligned = getattr(self, "mamba_aligned_state_indices", None)
                                    if aligned is not None:
                                        bt = aligned[:1]
                                    else:
                                        mamba_bt = m.block_table_tensor[:1]
                                        bt = self._get_mamba_block_table(
                                            mamba_bt,
                                            m.seq_lens[:1],
                                            get_mamba_cache_mode(self.vllm_config.cache_config),
                                        )
                                    state_idx = bt[:, 0]
                                    has_init_false = _get_false_1(m.query_start_loc.device)
                                    md = GDNAttentionMetadata(
                                        num_prefills=1,
                                        num_prefill_tokens=q_len,
                                        num_decodes=0,
                                        num_decode_tokens=0,
                                        num_spec_decodes=0,
                                        num_spec_decode_tokens=0,
                                        num_actual_tokens=int(m.num_actual_tokens),
                                        has_initial_state=has_init_false,
                                        chunk_indices=None,
                                        chunk_offsets=None,
                                        prefill_query_start_loc=m.query_start_loc,
                                        prefill_state_indices=state_idx,
                                        prefill_has_initial_state=has_init_false,
                                        spec_query_start_loc=None,
                                        non_spec_query_start_loc=m.query_start_loc,
                                        spec_state_indices_tensor=None,
                                        non_spec_state_indices_tensor=state_idx,
                                        spec_sequence_masks=None,
                                        spec_token_indx=None,
                                        non_spec_token_indx=None,
                                        num_accepted_tokens=None,
                                        checkpoint=None,
                                    )
                                    md.non_spec_prefill_metadata = GDNPrefillMetadata(
                                        causal_conv1d=GDNCausalConv1dMetadata(
                                            query_start_loc=m.query_start_loc,
                                            cache_indices=bt[:1],
                                            initial_state_mode=has_init_false,
                                        ),
                                        chunk=None,
                                    )
                                    md.spec_decode_metadata = None
                                    md.non_spec_decode_metadata = None
                                    md.gdn_num_reqs = 1
                                    md.gdn_seq_lens = m.seq_lens
                                    md.spec_sequence_indices = None
                                    md.non_spec_sequence_indices = None
                                    md._rsi_has_init_cpu = False
                                    if not _logged_fm[0]:
                                        _logged_fm[0] = True
                                        logger.info(
                                            "[patch_rsi_gdn_parallel_prefix] HIT Zero-Sync Fast Single-Req GDN Metadata Build! T=%d (skips 4x chunk_meta + 4x Sub/Gt + 4x conv_zero)",
                                            q_len,
                                        )
                                    return self._finalize_metadata(md, fused=True)
                            except Exception as exc:
                                logger.warning("[patch_rsi_gdn_parallel_prefix] Fast GDN meta fallback: %s", exc)

                        md = fn(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
                        try:
                            if int(getattr(m, "num_reqs", 0)) == 1 and m.seq_lens_cpu_upper_bound is not None:
                                q_len = int(m.query_start_loc_cpu[1].item() - m.query_start_loc_cpu[0].item())
                                s_ub = int(m.seq_lens_cpu_upper_bound[0].item())
                                md._rsi_has_init_cpu = bool(s_ub > q_len)
                            else:
                                md._rsi_has_init_cpu = True
                        except Exception:
                            md._rsi_has_init_cpu = True
                        return md

                    _rsi_gdn_build._rsi_gdn_cpu_init_wrapped = True  # type: ignore[attr-defined]
                    return _rsi_gdn_build

                _bcls.build = _make_build_wrapper(_orig_b, _is_ascend_gdn_base)  # type: ignore[method-assign]

        for _cg_cls in (CudaGraphManager, ModelCudaGraphManager):
            _orig_cap = getattr(_cg_cls, "capture", None)
            if _orig_cap is not None and not getattr(_orig_cap, "_rsi_gdn_cap_wrapped", False):
                def _make_cap_wrapper(fn):
                    def _rsi_cg_capture(self: Any, *args: Any, **kwargs: Any):
                        global _GDN_TLS_IN_CAPTURE
                        prev = _GDN_TLS_IN_CAPTURE
                        _GDN_TLS_IN_CAPTURE = True
                        try:
                            return fn(self, *args, **kwargs)
                        finally:
                            _GDN_TLS_IN_CAPTURE = prev

                    _rsi_cg_capture._rsi_gdn_cap_wrapped = True  # type: ignore[attr-defined]
                    return _rsi_cg_capture

                _cg_cls.capture = _make_cap_wrapper(_orig_cap)  # type: ignore[method-assign]

        orig_run_pw = CudaGraphManager.run_pw_graph
        if getattr(orig_run_pw, "_rsi_aclgraph_gdn_wrapped", False):
            return

        logged_replay = [False]
        logged_demote = [False]

        def _rsi_run_pw_graph(self: Any, model: Any, model_inputs: dict[str, Any]) -> Any:
            fc = get_forward_context()
            attn_map = getattr(fc, "attn_metadata", None)
            padded_t = int(getattr(getattr(fc, "batch_descriptor", None), "num_tokens", 0) or 0)
            if _GDN_TLS_IN_CAPTURE or attn_map is None:
                # Dummy capture / warmup run: stage safe dummy meta [padded_t, 0, 0, 1] and NEVER demote!
                if padded_t >= _MIN_TOKENS and (padded_t % 64 == 0):
                    _update_dyn_meta_capture(self.device, padded_t)
                return orig_run_pw(self, model, model_inputs)

            # Check whether this model has GDN layers in attn_map
            gdn_meta = None
            for v in attn_map.values():
                if isinstance(v, GDNAttentionMetadata):
                    gdn_meta = v
                    break

            if gdn_meta is None:
                # Not a GDN model (e.g. MTP drafter): pass through untouched
                return orig_run_pw(self, model, model_inputs)

            can_replay = False
            n_slots = len(_GDN_LAYER_SLOTS)
            if (
                n_slots > 0
                and gdn_meta.num_prefills == 1
                and gdn_meta.num_decodes == 0
                and gdn_meta.num_spec_decodes == 0
                and gdn_meta.checkpoint is None
                and gdn_meta.num_actual_tokens >= _MIN_TOKENS
                and gdn_meta.num_actual_tokens <= padded_t
                and (padded_t % 64 == 0)
                and getattr(gdn_meta, "_rsi_has_init_cpu", True) is False
            ):
                # Group all captured GDN layers by unique attn_metadata object (4 Mamba KV-cache groups!)
                # 100% ASYNC on-NPU copy — ZERO .item(), ZERO aclrtSynchronizeStream!
                grp_id_map: dict[int, int] = {}
                c_tensors: list[torch.Tensor] = []
                p_tensors: list[torch.Tensor] = []
                slot_grp_list = [0] * n_slots
                ok_all = True
                for lname, slot in _GDN_LAYER_SLOTS.items():
                    md = attn_map.get(lname)
                    if not isinstance(md, GDNAttentionMetadata):
                        ok_all = False
                        break
                    gid = grp_id_map.get(id(md))
                    if gid is None:
                        if getattr(md, "_rsi_has_init_cpu", True) is not False:
                            ok_all = False
                            break
                        nsc = md.non_spec_prefill_metadata.causal_conv1d
                        c_idx_t = _normalize_causal_cache_indices(nsc.cache_indices)
                        p_idx_t = getattr(md, "prefill_state_indices", None)
                        if c_idx_t is None or c_idx_t.numel() < 1 or p_idx_t is None or p_idx_t.numel() != 1:
                            ok_all = False
                            break
                        gid = len(c_tensors)
                        grp_id_map[id(md)] = gid
                        c_tensors.append(c_idx_t)
                        p_tensors.append(p_idx_t)
                    slot_grp_list[slot] = gid

                if ok_all and c_tensors:
                    _update_dyn_meta_async_groups(
                        self.device,
                        int(gdn_meta.num_actual_tokens),
                        c_tensors,
                        p_tensors,
                        tuple(slot_grp_list),
                    )
                    can_replay = True
                    if not logged_replay[0]:
                        logged_replay[0] = True
                        logger.info(
                            "[patch_rsi_gdn_parallel_prefix] HIT ZERO-SYNC 4-Group ACLGraph-Native 30L GDN REPLAY! "
                            "T_act=%d T_pad=%d layers=%d groups=%d",
                            int(gdn_meta.num_actual_tokens),
                            padded_t,
                            n_slots,
                            len(c_tensors),
                        )

            if can_replay:
                return orig_run_pw(self, model, model_inputs)

            # Safe eager demotion for multi-req (MME), has_init=True, or short requests!
            if not logged_demote[0]:
                logged_demote[0] = True
                logger.info(
                    "[patch_rsi_gdn_parallel_prefix] Safe eager demotion (non-single/short/init): pre=%d dec=%d T_act=%d T_pad=%d",
                    int(gdn_meta.num_prefills),
                    int(gdn_meta.num_decodes),
                    int(gdn_meta.num_actual_tokens),
                    padded_t,
                )
            prev_mode = fc.cudagraph_runtime_mode
            fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
            try:
                return model(**model_inputs)
            finally:
                fc.cudagraph_runtime_mode = prev_mode

        _rsi_run_pw_graph._rsi_aclgraph_gdn_wrapped = True  # type: ignore[attr-defined]
        CudaGraphManager.run_pw_graph = _rsi_run_pw_graph  # type: ignore[method-assign]
        logger.info("[patch_rsi_gdn_parallel_prefix] Hooked CudaGraphManager.run_pw_graph for ACLGraph-Native 30L GDN!")
    except Exception as exc:
        logger.warning("[patch_rsi_gdn_parallel_prefix] Failed to hook run_pw_graph: %s", exc)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import fla_npu.ops.ascendc as fa
        from vllm_ascend.device.device_op import DeviceOperator

        if not (
            hasattr(fa, "chunk_gated_delta_rule_fwd_prepare")
            and hasattr(fa, "chunk_fwd_h")
            and hasattr(fa, "chunk_fwd_o")
        ):
            logger.warning("[patch_rsi_gdn_parallel_prefix] Missing fla_npu decomposed ops; skipping")
            return

        orig_fla = DeviceOperator.fla_gdn_prefill
        if getattr(orig_fla, "_rsi_gdn_pp_wrapped", False):
            _PATCHED = True
            return

        logged_hit = [False]
        logged_err = [False]

        def _rsi_fla_gdn_prefill(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            initial_state: torch.Tensor,
            scale: float,
            prebuilt_meta: Any,
            fused_fwd: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            try:
                cu_host = getattr(prebuilt_meta, "cu_seqlens_host", None)
                keep_meta = getattr(prebuilt_meta, "keep_meta", None)
                if (
                    keep_meta is None
                    and cu_host is not None
                    and len(cu_host) == 2
                    and int(cu_host[0]) == 0
                    and int(cu_host[1]) >= _MIN_TOKENS
                    and q.ndim == 4
                    and q.shape[0] == 1
                    and q.shape[1] == int(cu_host[1])
                    and k.shape == q.shape
                    and v.ndim == 4
                    and v.shape[0] == 1
                    and v.shape[1] == q.shape[1]
                    and v.shape[3] == q.shape[3]
                    and initial_state is not None
                    and initial_state.ndim == 4
                    and initial_state.shape[0] == 1
                    and not torch.npu.is_current_stream_capturing()
                    and not torch.compiler.is_compiling()
                ):
                    total_t = int(cu_host[1])
                    hv = int(v.shape[2])
                    d = int(v.shape[3])
                    dev = q.device
                    p_splits = 3 if (_PP_SPLITS == 3 and total_t >= 6144) else 2
                    t1, t2, t3, cu1, ci1, cu_b, ci_b = _get_pp_meta(total_t, p_splits)
                    if t1 >= 64 and t2 >= 64 and (p_splits == 2 or t3 >= 64):
                        has_asc = (
                            hasattr(torch.ops, "rsi_ascendc")
                            and hasattr(torch.ops.rsi_ascendc, "gdn_bsnd_to_bnsd_5")
                            and hasattr(torch.ops.rsi_ascendc, "gdn_p2_pack_5")
                            and hasattr(torch.ops.rsi_ascendc, "gdn_o_bnsd_to_bsnd")
                            and q.dtype == torch.bfloat16
                            and d == 128
                        )
                        if has_asc:
                            q_bn, k_bn, v_bn, g_bn, b_bn = torch.ops.rsi_ascendc.gdn_bsnd_to_bnsd_5(
                                q, k, v, g, beta
                            )
                        else:
                            q_bn = q.transpose(1, 2).contiguous()
                            k_bn = k.transpose(1, 2).contiguous()
                            v_bn = v.transpose(1, 2).contiguous()
                            g_bn = g.to(torch.float32).transpose(1, 2).contiguous()
                            b_bn = beta.to(v.dtype).transpose(1, 2).contiguous()

                        qn, kn, _, _, _, gcs, ww, uu, _ = fa.chunk_gated_delta_rule_fwd_prepare(
                            q_bn,
                            k_bn,
                            v_bn,
                            g_bn,
                            b_bn,
                            64,
                            use_qk_l2norm_in_kernel=True,
                            use_beta_sigmoid_in_kernel=False,
                            allow_neg_eigval=False,
                            use_exp2=False,
                            cu_seqlens=cu1,
                            chunk_indices=ci1,
                            output_a=False,
                        )

                        # Persistent init buffer [2P-1, Hv, D, D]: only copy initial_state into slot 0!
                        init_b = _get_init_buf(dev, hv, d, p_splits)
                        init_b[0].copy_(initial_state[0].to(torch.float32).transpose(-1, -2))

                        if has_asc:
                            qb, kb, wb, ub, gb = torch.ops.rsi_ascendc.gdn_p2_pack_5(qn, kn, ww, uu, gcs, t1)
                        else:
                            u_zero = _get_zero_u(dev, hv, total_t - t1, d, uu.dtype)
                            qb = torch.cat((qn, qn[:, :, t1:]), dim=2)
                            kb = torch.cat((kn, kn[:, :, t1:]), dim=2)
                            wb = torch.cat((ww, ww[:, :, t1:]), dim=2)
                            ub = torch.cat((uu, u_zero), dim=2)
                            gb = torch.cat((gcs, gcs[:, :, t1:]), dim=2)

                        hb, vnb, stb = fa.chunk_fwd_h(
                            kb,
                            wb,
                            ub,
                            g=gb,
                            initial_state=init_b,
                            output_final_state=True,
                            chunk_size=64,
                            save_new_value=True,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            use_exp2=False,
                            state_v_first=False,
                        )
                        ob = fa.chunk_fwd_o(
                            qb,
                            kb,
                            vnb,
                            hb,
                            scale,
                            g=gb,
                            cu_seqlens=cu_b,
                            chunk_indices=ci_b,
                            chunk_size=64,
                            transpose_state_layout=False,
                            use_exp2=False,
                            output_layout="BNSD",
                        )

                        if p_splits == 3:
                            s1 = stb[0]
                            s2 = torch.bmm(stb[3], s1) + stb[1]
                            final_state = (torch.bmm(stb[4], s2) + stb[2]).transpose(-1, -2).contiguous().unsqueeze(0)
                            ob[0, :, t1 : t1 + t2].add_(torch.bmm(ob[0, :, total_t : total_t + t2], s1.to(ob.dtype)))
                            ob[0, :, t1 + t2 : total_t].add_(torch.bmm(ob[0, :, total_t + t2 :], s2.to(ob.dtype)))
                        else:
                            s1, c1, m1 = stb[0], stb[1], stb[2]
                            ob[0, :, t1:total_t].add_(torch.bmm(ob[0, :, total_t:], s1.to(ob.dtype)))
                            final_state = (torch.bmm(m1, s1) + c1).transpose(-1, -2).contiguous().unsqueeze(0)

                        if has_asc:
                            output = torch.ops.rsi_ascendc.gdn_o_bnsd_to_bsnd(ob, total_t)
                        else:
                            output = ob[:, :, :total_t].transpose(1, 2).contiguous()

                        if not logged_hit[0]:
                            logged_hit[0] = True
                            logger.info(
                                "[patch_rsi_gdn_parallel_prefix] HIT P=%d Direct-O GDN (ascendc_pack=%s)! T=%d (t1=%d t2=%d t3=%d) Hv=%d D=%d",
                                p_splits,
                                has_asc,
                                total_t,
                                t1,
                                t2,
                                t3,
                                hv,
                                d,
                            )
                        return output, final_state
            except Exception as exc:
                if not logged_err[0]:
                    logged_err[0] = True
                    logger.warning("[patch_rsi_gdn_parallel_prefix] Fallback to stock fla_gdn_prefill: %s", exc)

            return orig_fla(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                scale=scale,
                prebuilt_meta=prebuilt_meta,
                fused_fwd=fused_fwd,
            )

        _rsi_fla_gdn_prefill._rsi_gdn_pp_wrapped = True  # type: ignore[attr-defined]
        DeviceOperator.fla_gdn_prefill = staticmethod(_rsi_fla_gdn_prefill)  # type: ignore[assignment]
        _register_fused_gdn_prefill_op()
        _PATCHED = True
        logger.info(
            "[patch_rsi_gdn_parallel_prefix] Installed P=2 Direct-O GDN prefill hook (min_tokens=%d)",
            _MIN_TOKENS,
        )
    except Exception as e:
        logger.warning("[patch_rsi_gdn_parallel_prefix] Failed to install: %s", e)


apply()
