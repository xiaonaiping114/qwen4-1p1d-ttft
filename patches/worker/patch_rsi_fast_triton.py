"""RSI Worker Patch: 48-AIV Double-Buffered AscendC Replacements for Top Prefill Triton & Index Kernels.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Replaces major Triton / Index bottlenecks identified in Exp 21 Rank 0 profiler:
  1. `shared_expert_gate_add` (41 calls, 3.34ms -> ~1.1ms, 100% bit-exact, PIECEWISE ACLGraph native!)
  2. `fused_gdn_prepare` (30 calls, 7.07ms -> ~3.9ms, supports preallocated `core_attn_out` in-place!)
  3. `triton_qsa_rmsnorm_mrope` (11 calls, 3.60ms -> ~0.35ms, PIECEWISE ACLGraph native!)
  4. `AscendMRotaryEmbedding.forward_oot` (`_triton_mrope_forward` 10 calls, 3.25ms + Index/Slice/copy -> ~0.4ms!)
  5. `try_qsa_compress_groups_norm_rope_store` (11 calls, 6.14ms -> ~0.4ms, PIECEWISE ACLGraph native!)
  6. `moe_mask_weights` (41 calls, kills 4.52ms `aclnnIndex` + `IndexCheck` for `expert_map[topk_ids] != -1`!)

Env var:
  - `RSI_ASCENDC_FAST_TRITON=1`
"""
from __future__ import annotations

import logging
import os
import sys

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_ASCENDC_FAST_TRITON", "0") == "1"
_PATCHED = False
_KEEP_LIBS: list[object] = []


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        from vllm_ascend.patch.worker.patch_rsi_ascendc_ops import _ensure_lib_loaded

        if not _ensure_lib_loaded():
            logger.warning("[patch_rsi_fast_triton] AscendC .so not loaded; skipping")
            return

        # 1. shared_expert_gate_add (41 MoE layers: 3.34ms -> ~1.1ms)
        if hasattr(torch.ops.rsi_ascendc, "shared_expert_gate_add"):
            import vllm_ascend.ops.triton.qwen4_exp.moe_gate_add as _mga

            orig_mga = _mga.shared_expert_gate_add
            logged_mga = [False]

            def _rsi_shared_expert_gate_add(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
                if (
                    shared.device.type == "npu"
                    and shared.dtype == torch.bfloat16
                    and gate.dtype == torch.bfloat16
                    and routed.dtype == torch.bfloat16
                    and shared.ndim == 2
                    and routed.shape == shared.shape
                    and gate.shape == (shared.shape[0], 1)
                    and shared.shape[0] >= 1
                    and shared.shape[1] % 16 == 0
                    and shared.stride(1) == 1
                    and routed.stride(1) == 1
                ):
                    if not logged_mga[0]:
                        logged_mga[0] = True
                        logger.info(
                            "[patch_rsi_fast_triton] HIT AscendC shared_expert_gate_add shape=%s",
                            tuple(shared.shape),
                        )
                    return torch.ops.rsi_ascendc.shared_expert_gate_add(shared, gate, routed)
                return orig_mga(shared, gate, routed)

            _mga.shared_expert_gate_add = _rsi_shared_expert_gate_add
            try:
                _vllm_lib = torch.library.Library("vllm", "IMPL", "PrivateUse1")
                _vllm_lib.impl("ascend_shared_expert_gate_add", _rsi_shared_expert_gate_add)
                _KEEP_LIBS.append(_vllm_lib)
            except Exception as e:
                logger.warning("[patch_rsi_fast_triton] vllm.ascend_shared_expert_gate_add impl override skipped: %s", e)

        # 2. fused_gdn_prepare (30 GDN layers: 7.07ms -> ~3.9ms; now supports preallocated core_attn_out!)
        if hasattr(torch.ops.rsi_ascendc, "gdn_projection_prepare_inplace"):
            import vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare as _fgp
            import vllm_ascend.attention.gdn as _gdn_mod

            orig_fgp = _fgp.fused_gdn_prepare
            logged_fgp = [False]

            def _rsi_fused_gdn_prepare(
                mixed_qkvz: torch.Tensor,
                mixed_ba: torch.Tensor,
                qkv_width: int,
                num_v_heads: int,
                head_v_dim: int,
                core_attn_out: torch.Tensor | None = None,
            ):
                core_width = num_v_heads * head_v_dim
                expected_core = (mixed_qkvz.shape[0], num_v_heads, head_v_dim)
                core_ok = (
                    core_attn_out is None
                    or (
                        core_attn_out.device == mixed_qkvz.device
                        and core_attn_out.dtype == torch.bfloat16
                        and core_attn_out.shape == expected_core
                        and core_attn_out.is_contiguous()
                    )
                )
                if (
                    mixed_qkvz.device.type == "npu"
                    and mixed_qkvz.dtype == torch.bfloat16
                    and mixed_ba.dtype == torch.bfloat16
                    and mixed_qkvz.ndim == 2
                    and mixed_ba.ndim == 2
                    and mixed_qkvz.shape[0] >= 1
                    and mixed_qkvz.stride(1) == 1
                    and mixed_ba.stride(1) == 1
                    and qkv_width % 16 == 0
                    and core_width % 16 == 0
                    and num_v_heads <= 32
                    and core_ok
                ):
                    if core_attn_out is None:
                        core_attn_out = torch.empty(
                            expected_core,
                            dtype=mixed_qkvz.dtype,
                            device=mixed_qkvz.device,
                        )
                    if not logged_fgp[0]:
                        logged_fgp[0] = True
                        logger.info(
                            "[patch_rsi_fast_triton] HIT AscendC gdn_projection_prepare_inplace T=%d qkv=%d vh=%d hd=%d",
                            mixed_qkvz.shape[0],
                            qkv_width,
                            num_v_heads,
                            head_v_dim,
                        )
                    mixed_qkv, b, a = torch.ops.rsi_ascendc.gdn_projection_prepare_inplace(
                        mixed_qkvz, mixed_ba, core_attn_out, int(qkv_width), int(num_v_heads), int(head_v_dim)
                    )
                    z = mixed_qkvz[:, qkv_width:].reshape(mixed_qkvz.shape[0], num_v_heads, head_v_dim)
                    return mixed_qkv, z, b, a, core_attn_out
                return orig_fgp(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim, core_attn_out=core_attn_out)

            _fgp.fused_gdn_prepare = _rsi_fused_gdn_prepare
            if hasattr(_gdn_mod, "fused_gdn_prepare"):
                _gdn_mod.fused_gdn_prepare = _rsi_fused_gdn_prepare

        # 3. triton_qsa_rmsnorm_mrope (11 calls: 3.60ms -> ~0.35ms)
        if os.environ.get("RSI_ASCENDC_QSA_NORM_MROPE", "1") == "1" and hasattr(
            torch.ops.rsi_ascendc, "qsa_rmsnorm_mrope"
        ):
            import vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope as _qrm

            orig_qrm = _qrm.triton_qsa_rmsnorm_mrope
            logged_qrm = [False]

            def _rsi_qsa_rmsnorm_mrope(
                tensor: torch.Tensor,
                weight: torch.Tensor,
                cos_sin: torch.Tensor,
                eps: float,
                mrope_section: list[int],
                rope_dim: int,
                positions: torch.Tensor | None = None,
            ) -> torch.Tensor:
                if (
                    positions is not None
                    and tensor.device.type == "npu"
                    and tensor.dtype == torch.bfloat16
                    and weight.dtype == torch.bfloat16
                    and cos_sin.dtype == torch.bfloat16
                    and tensor.ndim == 3
                    and cos_sin.ndim == 2
                    and tensor.shape[0] >= 1
                    and tensor.stride(-1) == 1
                    and tensor.shape[2] % 16 == 0
                    and rope_dim > 0
                    and rope_dim % 32 == 0
                    and rope_dim <= tensor.shape[2]
                    and cos_sin.shape[1] == rope_dim
                    and positions.ndim in (1, 2)
                    and positions.shape[-1] == tensor.shape[0]
                    and (positions.ndim == 1 or (positions.shape[0] == 3 and len(mrope_section) == 3))
                ):
                    if not logged_qrm[0]:
                        logged_qrm[0] = True
                        logger.info(
                            "[patch_rsi_fast_triton] HIT AscendC qsa_rmsnorm_mrope shape=%s pos=%s rope=%d",
                            tuple(tensor.shape),
                            tuple(positions.shape),
                            rope_dim,
                        )
                    mh = int(mrope_section[1]) if positions.ndim == 2 else 0
                    mw = int(mrope_section[2]) if positions.ndim == 2 else 0
                    return torch.ops.rsi_ascendc.qsa_rmsnorm_mrope(
                        tensor, weight, cos_sin, positions, float(eps), int(rope_dim), mh, mw
                    )
                return orig_qrm(tensor, weight, cos_sin, eps, mrope_section, rope_dim, positions=positions)

            _qrm.triton_qsa_rmsnorm_mrope = _rsi_qsa_rmsnorm_mrope
            try:
                _vllm_lib_qrm = torch.library.Library("vllm", "IMPL", "PrivateUse1")
                _vllm_lib_qrm.impl("triton_qsa_rmsnorm_mrope", _rsi_qsa_rmsnorm_mrope)
                _KEEP_LIBS.append(_vllm_lib_qrm)
            except Exception as e:
                logger.warning("[patch_rsi_fast_triton] vllm.triton_qsa_rmsnorm_mrope impl override skipped: %s", e)
            # Also hook AscendQSAIndexer._fused_norm_rope directly since vllm::triton_qsa_rmsnorm_mrope
            # is already registered from Python and cannot be overridden via torch.library.Library!
            try:
                import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod_qrm

                IdxCls = getattr(_qsa_mod_qrm, "AscendQSAIndexer", None)
                if IdxCls is not None and hasattr(IdxCls, "_fused_norm_rope") and not getattr(
                    IdxCls._fused_norm_rope, "_rsi_ascendc_qrm_wrapped", False
                ):
                    orig_fnr = IdxCls._fused_norm_rope

                    def _rsi_fused_norm_rope(self, tensor: torch.Tensor, norm: torch.nn.Module, positions: torch.Tensor) -> torch.Tensor:
                        cache = self.rotary_emb._match_cos_sin_cache_dtype(tensor)
                        if (
                            tensor.shape[0] >= 1
                            and cache.ndim == 2
                            and cache.shape[0] > 0
                            and cache.stride(-1) == 1
                            and positions.dtype in (torch.int32, torch.int64)
                            and positions.device == tensor.device
                            and tensor.device.type == "npu"
                            and tensor.dtype == torch.bfloat16
                            and norm.weight.dtype == torch.bfloat16
                            and cache.dtype == torch.bfloat16
                        ):
                            mrope_sec = list(self.rotary_emb.mrope_section) if positions.ndim == 2 else []
                            return _rsi_qsa_rmsnorm_mrope(
                                tensor=tensor,
                                weight=norm.weight,
                                cos_sin=cache,
                                eps=norm.variance_epsilon,
                                mrope_section=mrope_sec,
                                rope_dim=self.rotary_emb.rotary_dim,
                                positions=positions,
                            )
                        return orig_fnr(self, tensor, norm, positions)

                    _rsi_fused_norm_rope._rsi_ascendc_qrm_wrapped = True  # type: ignore[attr-defined]
                    IdxCls._fused_norm_rope = _rsi_fused_norm_rope  # type: ignore[method-assign]
                    logger.info("[patch_rsi_fast_triton] Hooked AscendQSAIndexer._fused_norm_rope -> 48-AIV AscendC qsa_rmsnorm_mrope!")
            except Exception as e:
                logger.warning("[patch_rsi_fast_triton] Failed to hook AscendQSAIndexer._fused_norm_rope: %s", e)

        # 4. AscendMRotaryEmbedding.forward_oot (10 QSA layers: 3.25ms Triton + Index/Slice/copy -> ~0.35ms!)
        if os.environ.get("RSI_ASCENDC_MROPE_QK", "1") == "1" and hasattr(torch.ops.rsi_ascendc, "mrope_qk_inplace"):
            from vllm_ascend.ops.rotary_embedding import AscendMRotaryEmbedding

            orig_mrope_oot = AscendMRotaryEmbedding.forward_oot
            if not getattr(orig_mrope_oot, "_rsi_ascendc_wrapped", False):
                logged_mrope = [False]

                def _rsi_mrope_forward_oot(
                    self,
                    positions: torch.Tensor,
                    query: torch.Tensor,
                    key: torch.Tensor | None = None,
                ):
                    q_2d = None
                    k_2d = None
                    if (
                        key is not None
                        and positions.ndim == 2
                        and positions.shape[0] == 3
                        and self.mrope_section is not None
                        and len(self.mrope_section) == 3
                        and self.is_neox_style
                        and query.device.type == "npu"
                        and query.dtype == torch.bfloat16
                        and key.dtype == torch.bfloat16
                        and query.shape[0] >= 1
                        and query.stride(-1) == 1
                        and key.stride(-1) == 1
                        and self.rotary_dim % 32 == 0
                        and self.head_size % 16 == 0
                        and self.rotary_dim <= self.head_size
                    ):
                        if query.ndim == 2 and key.ndim == 2:
                            q_2d, k_2d = query, key
                        elif (
                            query.ndim == 3
                            and key.ndim == 3
                            and query.shape[2] == self.head_size
                            and key.shape[2] == self.head_size
                            and query.stride(1) == self.head_size
                            and key.stride(1) == self.head_size
                        ):
                            q_2d = query.view(query.shape[0], -1)
                            k_2d = key.view(key.shape[0], -1)
                    if q_2d is not None and k_2d is not None:
                        cos_sin_cache = self._match_cos_sin_cache_dtype(q_2d)
                        if (
                            cos_sin_cache.dtype == torch.bfloat16
                            and cos_sin_cache.ndim == 2
                            and cos_sin_cache.shape[1] == self.rotary_dim
                        ):
                            if not logged_mrope[0]:
                                logged_mrope[0] = True
                                logger.info(
                                    "[patch_rsi_fast_triton] HIT AscendC mrope_qk_inplace q=%s k=%s hd=%d rd=%d sec=%s inter=%s",
                                    tuple(query.shape),
                                    tuple(key.shape),
                                    self.head_size,
                                    self.rotary_dim,
                                    self.mrope_section,
                                    self.mrope_interleaved,
                                )
                            torch.ops.rsi_ascendc.mrope_qk_inplace(
                                q_2d,
                                k_2d,
                                cos_sin_cache,
                                positions,
                                int(self.head_size),
                                int(self.rotary_dim),
                                int(self.mrope_section[0]),
                                int(self.mrope_section[1]),
                                int(self.mrope_section[2]),
                                bool(self.mrope_interleaved),
                            )
                            return query, key
                    return orig_mrope_oot(self, positions, query, key)

                _rsi_mrope_forward_oot._rsi_ascendc_wrapped = True  # type: ignore[attr-defined]
                AscendMRotaryEmbedding.forward_oot = _rsi_mrope_forward_oot

        # 5. try_qsa_compress_groups_norm_rope_store (11 calls: 6.14ms -> ~0.4ms!)
        if os.environ.get("RSI_ASCENDC_QSA_COMPRESS", "1") == "1" and hasattr(
            torch.ops.rsi_ascendc, "qsa_compress_norm_mrope_store"
        ):
            import vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache as _qcc

            orig_qcc = _qcc.try_qsa_compress_groups_norm_rope_store
            logged_qcc = [False]

            def _rsi_try_qsa_compress(
                raw_keys: torch.Tensor,
                raw_positions: torch.Tensor,
                compressor_state_cache: torch.Tensor,
                compressor_state_block_table: torch.Tensor,
                token_to_req: torch.Tensor,
                query_start_loc: torch.Tensor,
                logical_positions: torch.Tensor,
                compressed_slots: torch.Tensor,
                compress_ratio: int,
                rope_cache: torch.Tensor | None,
                norm_weight: torch.Tensor,
                rotary_cache: torch.Tensor,
                compressed_cache: torch.Tensor,
                norm_eps: float,
                source_row_map: torch.Tensor | None = None,
                packed_payload: torch.Tensor | None = None,
            ) -> bool:
                rows = token_to_req.numel()
                if (
                    packed_payload is None
                    and source_row_map is None
                    and compress_ratio == 4
                    and rows >= 1
                    and raw_keys.device.type == "npu"
                    and raw_keys.dtype == torch.bfloat16
                    and compressor_state_cache.dtype == torch.bfloat16
                    and compressed_cache.dtype == torch.bfloat16
                    and norm_weight.dtype == torch.bfloat16
                    and rotary_cache.dtype == torch.bfloat16
                    and raw_keys.ndim == 3
                    and raw_keys.shape == (rows, 1, 128)
                    and raw_keys.stride(-1) == 1
                    and raw_positions.shape == (rows, 1, 3)
                    and norm_weight.shape == (128,)
                    and rotary_cache.ndim == 2
                    and rotary_cache.shape[1] == 64
                    and compressor_state_cache.ndim == 4
                    and compressor_state_cache.shape[2:] == (1, 128)
                    and compressed_cache.ndim == 4
                    and compressed_cache.shape[2:] == (1, 128)
                    and compressed_cache.stride(-1) == 1
                    and compressor_state_cache.stride(-1) == 1
                ):
                    load_rope_pos = rope_cache is not None
                    rope_arg = rope_cache if rope_cache is not None else raw_positions
                    if (
                        not load_rope_pos
                        or (
                            rope_arg.dtype == torch.int64
                            and rope_arg.stride(-1) == 1
                            and raw_positions.dtype == torch.int64
                        )
                    ):
                        pos_contig = raw_positions if raw_positions.stride(-1) == 1 else raw_positions.contiguous()
                        if not logged_qcc[0]:
                            logged_qcc[0] = True
                            logger.info(
                                "[patch_rsi_fast_triton] HIT AscendC qsa_compress_norm_mrope_store rows=%d load_rope=%s pos_stride=%s",
                                rows,
                                load_rope_pos,
                                raw_positions.stride(),
                            )
                        torch.ops.rsi_ascendc.qsa_compress_norm_mrope_store(
                            raw_keys,
                            pos_contig,
                            compressor_state_cache,
                            rope_arg,
                            compressor_state_block_table,
                            token_to_req,
                            query_start_loc,
                            logical_positions,
                            compressed_slots,
                            norm_weight,
                            rotary_cache,
                            compressed_cache,
                            bool(load_rope_pos),
                            float(norm_eps),
                        )
                        return True
                if rows >= 1024 and not getattr(_rsi_try_qsa_compress, "_logged_skip", False):
                    _rsi_try_qsa_compress._logged_skip = True  # type: ignore[attr-defined]
                    logger.info(
                        "[patch_rsi_fast_triton] SKIP qsa_compress rows=%d rk=%s rp=%s(%s) csc=%s cc=%s rc=%s pp=%s srm=%s",
                        rows,
                        tuple(raw_keys.shape),
                        tuple(raw_positions.shape),
                        raw_positions.dtype,
                        tuple(compressor_state_cache.shape),
                        tuple(compressed_cache.shape),
                        tuple(rotary_cache.shape),
                        packed_payload is not None,
                        source_row_map is not None,
                    )
                return orig_qcc(
                    raw_keys,
                    raw_positions,
                    compressor_state_cache,
                    compressor_state_block_table,
                    token_to_req,
                    query_start_loc,
                    logical_positions,
                    compressed_slots,
                    compress_ratio,
                    rope_cache,
                    norm_weight,
                    rotary_cache,
                    compressed_cache,
                    norm_eps,
                    source_row_map=source_row_map,
                    packed_payload=packed_payload,
                )

            _qcc.try_qsa_compress_groups_norm_rope_store = _rsi_try_qsa_compress
            try:
                import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod_qcc

                if hasattr(_qsa_mod_qcc, "try_qsa_compress_groups_norm_rope_store"):
                    _qsa_mod_qcc.try_qsa_compress_groups_norm_rope_store = _rsi_try_qsa_compress
            except Exception:
                pass
            for mod in list(sys.modules.values()):
                if mod is None:
                    continue
                try:
                    if getattr(mod, "try_qsa_compress_groups_norm_rope_store", None) is orig_qcc:
                        setattr(mod, "try_qsa_compress_groups_norm_rope_store", _rsi_try_qsa_compress)
                except Exception:
                    pass

        # 5a. Enable fused triton_split_qkv_rmsnorm_mrope_with_gate_out even when RSI_QWEN4_QSA_HOTPATH=0
        # Replaces GemmaRmsNorm(q 4.80ms) + GemmaRmsNorm(k 1.26ms) + _triton_mrope_forward(3.24ms) + Slice(0.55ms)
        # = 9.85ms -> ~5.0ms (-4.8ms!) on the 10 main QSA layers (keeps MTP layer on stock path).
        if os.environ.get("RSI_QSA_FUSED_QKV_NORM_ROPE", "0") == "1":
            try:
                import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod_fq

                AttnCls = getattr(_qsa_mod_fq, "AscendQwen4ExpQSAAttention", None)
                if AttnCls is not None and hasattr(AttnCls, "_main_fused_norm_rope_eligible"):
                    orig_elig = AttnCls._main_fused_norm_rope_eligible
                    if not getattr(orig_elig, "_rsi_fused_qkv_wrapped", False):
                        logged_fq = [False]

                        def _rsi_main_fused_norm_rope_eligible(self, qkv: torch.Tensor, positions: torch.Tensor) -> bool:
                            section = getattr(self.rotary_emb, "mrope_section", None)
                            ok = bool(
                                self.attn_output_gate
                                and qkv.dtype == torch.bfloat16
                                and qkv.ndim == 2
                                and qkv.is_contiguous()
                                and qkv.shape[1] == 2 * self.q_size + 2 * self.kv_size
                                and self.num_heads > 0
                                and self.num_kv_heads > 0
                                and self.head_dim == 256
                                and getattr(self.rotary_emb, "rotary_dim", None) == 64
                                and getattr(self.rotary_emb, "is_neox_style", False)
                                and getattr(self.rotary_emb, "mrope_interleaved", False)
                                and section is not None
                                and list(section) == [11, 11, 10]
                                and positions.ndim in (1, 2)
                                and (positions.ndim == 1 or positions.shape[0] == 3)
                            )
                            if ok and not logged_fq[0] and qkv.shape[0] >= 1024:
                                logged_fq[0] = True
                                logger.info(
                                    "[patch_rsi_fast_triton] HIT Fused split_qkv_rmsnorm_mrope_with_gate_out qkv=%s pos=%s",
                                    tuple(qkv.shape),
                                    tuple(positions.shape),
                                )
                            return ok

                        _rsi_main_fused_norm_rope_eligible._rsi_fused_qkv_wrapped = True  # type: ignore[attr-defined]
                        AttnCls._main_fused_norm_rope_eligible = _rsi_main_fused_norm_rope_eligible
                        logger.info("[patch_rsi_fast_triton] Enabled QSA fused split_qkv_rmsnorm_mrope_with_gate_out")

                        # 5a1. Upgrade triton_split_qkv_rmsnorm_mrope_with_gate_out to 48-AIV AscendC!
                        if os.environ.get("RSI_ASCENDC_SPLIT_QKV_ROPE", "0") == "1" and hasattr(
                            torch.ops.rsi_ascendc, "split_qkv_rmsnorm_mrope_gate_out"
                        ):
                            import vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope as _sqm_mod

                            orig_sqm = getattr(_sqm_mod, "triton_split_qkv_rmsnorm_mrope_with_gate_out", None)
                            if orig_sqm is not None and not getattr(orig_sqm, "_rsi_ascendc_sqm_wrapped", False):
                                logged_sqm = [False]

                                def _rsi_split_qkv_rmsnorm_mrope_with_gate_out(
                                    qkv: torch.Tensor,
                                    q_weight: torch.Tensor,
                                    k_weight: torch.Tensor,
                                    cos_sin: torch.Tensor,
                                    gate_output: torch.Tensor,
                                    num_q_heads: int,
                                    num_kv_heads: int,
                                    head_size: int,
                                    eps: float,
                                    mrope_section: list[int],
                                    is_interleaved: bool,
                                    rope_dim: int | None = None,
                                    q_bias: torch.Tensor | None = None,
                                    k_bias: torch.Tensor | None = None,
                                    positions: torch.Tensor | None = None,
                                    weight_offset: float = 0.0,
                                ):
                                    if (
                                        q_bias is None
                                        and k_bias is None
                                        and positions is not None
                                        and positions.ndim == 2
                                        and positions.shape[0] == 3
                                        and positions.dtype == torch.int64
                                        and qkv.dtype == torch.bfloat16
                                        and cos_sin.dtype == torch.bfloat16
                                        and qkv.ndim == 2
                                        and qkv.shape[1] == 2560
                                        and num_q_heads == 4
                                        and num_kv_heads == 1
                                        and head_size == 256
                                        and (rope_dim is None or rope_dim == 64)
                                        and len(mrope_section) == 3
                                        and q_weight.dtype == k_weight.dtype
                                        and q_weight.dtype in (torch.bfloat16, torch.float32)
                                        and gate_output.is_contiguous()
                                        and gate_output.dtype == torch.bfloat16
                                        and int(qkv.shape[0]) >= 1
                                    ):
                                        if not logged_sqm[0] and int(qkv.shape[0]) >= 1024:
                                            logged_sqm[0] = True
                                            logger.info(
                                                "[patch_rsi_fast_triton] HIT 48-AIV AscendC split_qkv_rmsnorm_mrope_gate_out! T=%d (5.09->1.5ms!)",
                                                int(qkv.shape[0]),
                                            )
                                        return torch.ops.rsi_ascendc.split_qkv_rmsnorm_mrope_gate_out(
                                            qkv,
                                            q_weight,
                                            k_weight,
                                            cos_sin,
                                            positions,
                                            gate_output,
                                            float(eps),
                                            float(weight_offset),
                                            int(mrope_section[0]),
                                            int(mrope_section[1]),
                                            int(mrope_section[2]),
                                            bool(is_interleaved),
                                        )
                                    return orig_sqm(
                                        qkv,
                                        q_weight,
                                        k_weight,
                                        cos_sin,
                                        gate_output,
                                        num_q_heads,
                                        num_kv_heads,
                                        head_size,
                                        eps,
                                        mrope_section,
                                        is_interleaved,
                                        rope_dim=rope_dim,
                                        q_bias=q_bias,
                                        k_bias=k_bias,
                                        positions=positions,
                                        weight_offset=weight_offset,
                                    )

                                _rsi_split_qkv_rmsnorm_mrope_with_gate_out._rsi_ascendc_sqm_wrapped = True  # type: ignore[attr-defined]
                                _sqm_mod.triton_split_qkv_rmsnorm_mrope_with_gate_out = _rsi_split_qkv_rmsnorm_mrope_with_gate_out
                                # Patch AscendQwen4ExpQSAAttention._project_qkv_gate to call our custom op cleanly in ACLGraph too!
                                orig_sqnrg = getattr(AttnCls, "_project_qkv_gate", None)
                                if orig_sqnrg is not None and not getattr(orig_sqnrg, "_rsi_ascendc_sqm_wrapped", False):
                                    def _rsi_sqnrg(self, qkv: torch.Tensor, positions: torch.Tensor, gate_out: torch.Tensor | None = None):
                                        if (
                                            gate_out is not None
                                            and not getattr(self, "layer_name", "").startswith("mtp.")
                                            and qkv.ndim == 2
                                            and qkv.shape[1] == 2560
                                            and qkv.dtype == torch.bfloat16
                                            and positions.ndim == 2
                                            and positions.shape[0] == 3
                                            and positions.dtype == torch.int64
                                            and self.num_heads == 4
                                            and self.num_kv_heads == 1
                                            and self.head_dim == 256
                                            and self.rotary_emb.rotary_dim == 64
                                            and self.q_norm.weight.dtype == self.k_norm.weight.dtype
                                            and self.q_norm.weight.dtype in (torch.bfloat16, torch.float32)
                                        ):
                                            cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
                                            if cache.dtype == torch.bfloat16:
                                                flat_gate = gate_out.view(qkv.shape[0], -1)
                                                sec = list(self.rotary_emb.mrope_section)
                                                if not logged_sqm[0] and int(qkv.shape[0]) >= 1024:
                                                    logged_sqm[0] = True
                                                    logger.info(
                                                        "[patch_rsi_fast_triton] HIT 48-AIV AscendC split_qkv_rmsnorm_mrope_gate_out (ACLGraph-native)! T=%d",
                                                        int(qkv.shape[0]),
                                                    )
                                                q, k, v = torch.ops.rsi_ascendc.split_qkv_rmsnorm_mrope_gate_out(
                                                    qkv,
                                                    self.q_norm.weight,
                                                    self.k_norm.weight,
                                                    cache,
                                                    positions,
                                                    flat_gate,
                                                    float(self.q_norm.variance_epsilon),
                                                    1.0,
                                                    int(sec[0]),
                                                    int(sec[1]),
                                                    int(sec[2]),
                                                    bool(self.rotary_emb.mrope_interleaved),
                                                )
                                                return q, k, v, flat_gate
                                        return orig_sqnrg(self, qkv, positions, gate_out)

                                    _rsi_sqnrg._rsi_ascendc_sqm_wrapped = True  # type: ignore[attr-defined]
                                    AttnCls._project_qkv_gate = _rsi_sqnrg
                                    logger.info("[patch_rsi_fast_triton] Hooked AscendQwen4ExpQSAAttention._project_qkv_gate -> 48-AIV AscendC!")
            except Exception as e:
                logger.warning("[patch_rsi_fast_triton] Failed to enable QSA fused split_qkv_rmsnorm_mrope: %s", e)

        # 5a2. 48-AIV AscendC store_qsa_rows_bf16 (replaces 33x BF16 _store_qsa_rows_kernel 2.59ms -> ~0.4ms!)
        if os.environ.get("RSI_ASCENDC_STORE_QSA_ROWS", "0") == "1" and hasattr(
            torch.ops.rsi_ascendc, "store_qsa_rows_bf16"
        ):
            try:
                import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod_sr

                orig_store_rows = getattr(_qsa_mod_sr, "_store_qsa_cache_rows", None)
                if orig_store_rows is not None and not getattr(orig_store_rows, "_rsi_ascendc_store_wrapped", False):
                    logged_sr = [False]

                    def _rsi_store_qsa_cache_rows(
                        cache: torch.Tensor,
                        slot_mapping: torch.Tensor,
                        rows: torch.Tensor,
                        source_row_map: torch.Tensor | None = None,
                    ) -> None:
                        if (
                            source_row_map is None
                            and cache.device.type == "npu"
                            and cache.dtype == torch.bfloat16
                            and rows.dtype == torch.bfloat16
                            and cache.ndim == 4
                            and cache.stride(3) == 1
                            and slot_mapping.dtype in (torch.int32, torch.int64)
                            and slot_mapping.numel() >= 1
                        ):
                            c_view = cache
                            r_view = rows
                            if c_view.shape[2] > 1 and c_view.stride(2) == c_view.shape[3] * c_view.stride(3):
                                c_view = c_view.view(c_view.shape[0], c_view.shape[1], 1, -1)
                                r_view = r_view.flatten(1)
                            if c_view.shape[2] == 1 and c_view.shape[3] % 16 == 0:
                                if not logged_sr[0] and slot_mapping.numel() >= 1024:
                                    logged_sr[0] = True
                                    logger.info(
                                        "[patch_rsi_fast_triton] HIT 48-AIV AscendC store_qsa_rows_bf16 cache=%s rows=%s slots=%d",
                                        tuple(c_view.shape),
                                        tuple(r_view.shape),
                                        slot_mapping.numel(),
                                    )
                                torch.ops.rsi_ascendc.store_qsa_rows_bf16(c_view, slot_mapping.reshape(-1), r_view)
                                return
                        elif (
                            source_row_map is None
                            and cache.device.type == "npu"
                            and cache.dtype == torch.int64
                            and rows.dtype == torch.int64
                            and cache.ndim == 4
                            and cache.stride(3) == 1
                            and slot_mapping.dtype in (torch.int32, torch.int64)
                            and slot_mapping.numel() >= 1
                            and hasattr(torch.ops.rsi_ascendc, "store_qsa_rows_i64")
                        ):
                            c_view = cache
                            r_view = rows
                            if c_view.shape[2] > 1 and c_view.stride(2) == c_view.shape[3] * c_view.stride(3):
                                c_view = c_view.view(c_view.shape[0], c_view.shape[1], 1, -1)
                                r_view = r_view.flatten(1)
                            if c_view.shape[2] == 1 and 1 <= c_view.shape[3] <= 32:
                                torch.ops.rsi_ascendc.store_qsa_rows_i64(c_view, slot_mapping.reshape(-1), r_view)
                                return
                        orig_store_rows(cache, slot_mapping, rows, source_row_map)

                    _rsi_store_qsa_cache_rows._rsi_ascendc_store_wrapped = True  # type: ignore[attr-defined]
                    _qsa_mod_sr._store_qsa_cache_rows = _rsi_store_qsa_cache_rows
                    logger.info("[patch_rsi_fast_triton] Installed 48-AIV AscendC store_qsa_rows_bf16 on qsa._store_qsa_cache_rows")
            except Exception as e:
                logger.warning("[patch_rsi_fast_triton] Failed to install store_qsa_rows_bf16: %s", e)

        # 5b. TokenDispatcherWithAllGather.token_dispatch: kill 41x 4.52ms aclnnIndex + IndexCheck!
        if os.environ.get("RSI_ASCENDC_MOE_MASK", "1") == "1" and hasattr(torch.ops.rsi_ascendc, "moe_mask_weights"):
            import vllm_ascend.ops.fused_moe.token_dispatcher as _td

            TDCls = getattr(_td, "TokenDispatcherWithAllGather", None)
            if TDCls is not None and not getattr(TDCls.token_dispatch, "_rsi_moe_mask_wrapped", False):
                orig_td = TDCls.token_dispatch
                logged_td = [False]
                emap_ok_cache: dict[tuple[int, int, int], bool] = {}

                def _rsi_token_dispatch(self, token_dispatch_input):
                    expert_map = token_dispatch_input.routing.expert_map
                    global_redundant = token_dispatch_input.routing.global_redundant_expert_num
                    topk_weights = token_dispatch_input.topk_weights
                    topk_ids = token_dispatch_input.topk_ids
                    if (
                        expert_map is not None
                        and global_redundant == 0
                        and topk_weights.device.type == "npu"
                        and topk_weights.dtype == torch.float32
                        and topk_ids.dtype in (torch.int32, torch.int64)
                    ):
                        first_expert_idx = _td.get_ep_group().rank_in_group * self.num_experts_local
                        last_expert_idx = first_expert_idx + self.num_experts_local
                        ckey = (id(expert_map), first_expert_idx, last_expert_idx)
                        ok = emap_ok_cache.get(ckey)
                        if ok is None:
                            pre_ok = getattr(expert_map, "_rsi_linear_emap_ok", None)
                            if pre_ok is not None:
                                ok = bool(pre_ok)
                                emap_ok_cache[ckey] = ok
                            elif torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
                                # Never run torch.equal() inside compile or ACLGraph capture (causes D2H sync error
                                # that would poison emap_ok_cache=False!). When expert_map wasn't pre-stamped yet,
                                # verify on next eager step, or check linear shape when standard EP placement is active.
                                ok = bool(
                                    len(expert_map) == self.num_experts
                                    and self.num_experts_local * _td.get_ep_group().world_size == self.num_experts
                                )
                            else:
                                try:
                                    idx_dev = torch.arange(len(expert_map), device=expert_map.device)
                                    expected = (idx_dev >= first_expert_idx) & (idx_dev < last_expert_idx)
                                    ok = bool(torch.equal(expert_map != -1, expected))
                                    emap_ok_cache[ckey] = ok
                                    try:
                                        expert_map._rsi_linear_emap_ok = ok
                                    except Exception:
                                        pass
                                except Exception:
                                    ok = False
                        if ok:
                            quant_type = token_dispatch_input.quant.quant_type
                            dynamic_scale = token_dispatch_input.routing.pertoken_scale
                            unquantized_mxfp4_dispatch = (
                                quant_type == _td.QuantType.W4A4MXFP and dynamic_scale is None
                            )
                            with_quant = (
                                token_dispatch_input.quant.dispatch_with_quant
                                and quant_type != _td.QuantType.W8A8FP
                                and not unquantized_mxfp4_dispatch
                            )
                            if _td.has_lora(self.lora_context) and token_dispatch_input.quant.is_quant:
                                _td.validate_quant_moe_lora_activation_input(
                                    quant_type=quant_type,
                                    hidden_states=token_dispatch_input.hidden_states,
                                    dynamic_scale=dynamic_scale,
                                )
                                with_quant = False
                            is_mxfp = token_dispatch_input.quant.is_mxfp
                            hidden_states = token_dispatch_input.hidden_states
                            act_quant_type = (
                                token_dispatch_input.quant.mxfp.act_quant_type
                                if token_dispatch_input.quant.mxfp is not None and not unquantized_mxfp4_dispatch
                                else None
                            )
                            restore_shape = hidden_states.shape
                            num_tokens = hidden_states.shape[:-1].numel()
                            if token_dispatch_input.routing.apply_router_weight_on_input:
                                assert topk_weights.dim() == 2
                                _, topk = topk_weights.shape
                                assert topk == 1
                                hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
                            if (
                                with_quant
                                and dynamic_scale is None
                                and quant_type == _td.QuantType.W8A8MXFP
                                and _td.get_dynamic_mx_quant_scale_alg() == _td.DynamicMXQuantScaleAlg.CEIL
                            ):
                                import torch_npu
                                hidden_states, dynamic_scale = torch_npu.npu_dynamic_mx_quant(
                                    hidden_states,
                                    dst_type=torch.float8_e4m3fn,
                                    scale_alg=_td.DynamicMXQuantScaleAlg.CEIL,
                                )
                            if with_quant and dynamic_scale is None:
                                if quant_type == _td.QuantType.W4A4MXFP:
                                    quant_mode = 9
                                else:
                                    quant_mode = 3 if is_mxfp else 1
                            else:
                                quant_mode = -1

                            global_num_experts = len(expert_map)
                            if not logged_td[0]:
                                logged_td[0] = True
                                logger.info(
                                    "[patch_rsi_fast_triton] HIT AscendC moe_mask_weights shape=%s range=[%d,%d)",
                                    tuple(topk_weights.shape),
                                    first_expert_idx,
                                    last_expert_idx,
                                )
                            _pr_ratio = float(os.environ.get("RSI_W7_MOE_PRUNE_RATIO", "0") or "0")
                            _pr_min_k = int(os.environ.get("RSI_W7_MOE_PRUNE_MIN_K", "6") or "6")
                            if _pr_ratio > 0.0 and hasattr(torch.ops.rsi_ascendc, "moe_mask_weights_prune"):
                                _drop_id = int(last_expert_idx) % int(global_num_experts)
                                topk_weights, topk_ids = torch.ops.rsi_ascendc.moe_mask_weights_prune(
                                    topk_weights, topk_ids, int(first_expert_idx), int(last_expert_idx),
                                    _pr_ratio, _pr_min_k, _drop_id,
                                )
                            else:
                                topk_weights = torch.ops.rsi_ascendc.moe_mask_weights(
                                    topk_weights, topk_ids, int(first_expert_idx), int(last_expert_idx)
                                )
                            sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = (
                                _td.DeviceOperator.npu_moe_init_routing(
                                    hidden_states,
                                    topk_ids,
                                    scale=dynamic_scale,
                                    active_num=num_tokens * self.top_k,
                                    expert_num=global_num_experts,
                                    expert_tokens_num_type=1,
                                    expert_tokens_num_flag=True,
                                    active_expert_range=[first_expert_idx, last_expert_idx],
                                    quant_mode=quant_mode,
                                    act_quant_type=act_quant_type,
                                )
                            )
                            expert_tokens = expert_tokens.to(torch.int64)
                            return _td.MoETokenDispatchOutput(
                                hidden_states=sorted_hidden_states,
                                dynamic_scale=dynamic_scale if with_quant else None,
                                group_list=expert_tokens,
                                group_list_type=1,
                                combine_metadata=_td.MoEAllGatherCombineMetadata(
                                    topk_weights=topk_weights,
                                    expanded_row_idx=expanded_row_idx,
                                    restore_shape=restore_shape,
                                ),
                            )
                    return orig_td(self, token_dispatch_input)

                _rsi_token_dispatch._rsi_moe_mask_wrapped = True  # type: ignore[attr-defined]
                TDCls.token_dispatch = _rsi_token_dispatch

        # 6. layer_norm_fwd_npu GDN GatedRMSNorm (opt-in via RSI_ASCENDC_GDN_NORM=1)
        if os.environ.get("RSI_ASCENDC_GDN_NORM", "0") == "1" and hasattr(torch.ops.rsi_ascendc, "gdn_gated_rmsnorm"):
            import vllm_ascend.ops.triton.layernorm_gated as _lng

            orig_lng = _lng.layer_norm_fwd_npu
            logged_lng = [False]

            def _rsi_layer_norm_fwd_npu(
                x,
                weight,
                bias,
                eps,
                z=None,
                out=None,
                group_size=None,
                norm_before_gate=True,
                is_rms_norm=False,
                activation: str = "swish",
            ):
                if (
                    is_rms_norm
                    and norm_before_gate
                    and bias is None
                    and z is not None
                    and x.device.type == "npu"
                    and x.dtype == torch.bfloat16
                    and z.dtype == torch.bfloat16
                    and weight.dtype in (torch.bfloat16, torch.float32)
                    and z.ndim == 3
                    and x.ndim == 2
                    and x.shape[0] == z.shape[0] * z.shape[1]
                    and x.shape[1] == z.shape[2]
                    and (group_size is None or group_size == x.shape[1])
                    and x.stride(-1) == 1
                    and z.stride(-1) == 1
                    and z.stride(1) == z.shape[2]
                    and x.is_contiguous()
                    and z.shape[0] >= 1
                    and z.shape[1] <= 16
                    and z.shape[2] % 16 == 0
                    and activation in ("swish", "silu", "sigmoid")
                    and (out is None or (out.device == x.device and out.dtype == x.dtype and out.numel() == x.numel()))
                ):
                    if not logged_lng[0]:
                        logged_lng[0] = True
                        logger.info(
                            "[patch_rsi_fast_triton] HIT AscendC gdn_gated_rmsnorm z=%s x=%s act=%s out=%s",
                            tuple(z.shape),
                            tuple(x.shape),
                            activation,
                            out is not None,
                        )
                    act_id = 0 if activation in ("swish", "silu") else 1
                    y3 = torch.ops.rsi_ascendc.gdn_gated_rmsnorm(
                        x.view(z.shape[0], z.shape[1], z.shape[2]),
                        z,
                        weight,
                        float(eps),
                        act_id,
                    )
                    if out is not None:
                        out.copy_(y3.view(out.shape))
                        return out, None, None
                    return y3.view(x.shape), None, None
                return orig_lng(
                    x,
                    weight,
                    bias,
                    eps,
                    z=z,
                    out=out,
                    group_size=group_size,
                    norm_before_gate=norm_before_gate,
                    is_rms_norm=is_rms_norm,
                    activation=activation,
                )

            _lng.layer_norm_fwd_npu = _rsi_layer_norm_fwd_npu
            for mod in list(sys.modules.values()):
                if mod is None:
                    continue
                try:
                    if getattr(mod, "layer_norm_fwd_npu", None) is orig_lng:
                        setattr(mod, "layer_norm_fwd_npu", _rsi_layer_norm_fwd_npu)
                except Exception:
                    pass

        _PATCHED = True
        logger.info("[patch_rsi_fast_triton] Installed Exp 23 48-AIV AscendC Triton/RoPE/QSA replacement suite")
    except Exception as e:
        logger.warning("[patch_rsi_fast_triton] Failed to install: %s", e)



def _w7_patch_qsa_metadata() -> None:
    if os.environ.get("RSI_W7_ASCENDC_QSA_META", "0") != "1":
        return
    try:
        from vllm.models.qwen4_exp.common import qsa_indexer as _qi
        try:
            import vllm_ascend.models.qwen4_exp.qsa as _va_qsa
        except Exception:
            _va_qsa = None
        orig_fn = _qi._build_qsa_metadata_torch
        _logged = [False]
        _dummy_kw = {}

        def _w7_build_qsa_metadata(
            common_attn_metadata,
            token_to_req_buffer,
            logical_positions_buffer,
            visible_blocks_buffer,
            slot_mapping_buffer,
            *,
            storage_block_size: int,
            compress_ratio: int,
            circular_buffer_size: int = 0,
            k_work_metadata_buffer=None,
            request_capacity=None,
        ):
            num_tokens = int(common_attn_metadata.num_actual_tokens)
            num_reqs = int(common_attn_metadata.query_start_loc.shape[0]) - 1
            max_num_work = int(k_work_metadata_buffer.shape[0]) if k_work_metadata_buffer is not None else 0
            if (
                0 < num_reqs <= 256
                and num_tokens <= 1024
                and max_num_work <= 1024
                and common_attn_metadata.query_start_loc.device.type == "npu"
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "build_qsa_metadata_decode_out")
            ):
                num_mapped = int(common_attn_metadata.query_start_loc_cpu[-1])
                t2r = token_to_req_buffer[:num_tokens]
                lpos = logical_positions_buffer[:num_tokens]
                vis = visible_blocks_buffer[:num_tokens]
                slot = slot_mapping_buffer[:num_tokens]
                build_kw = k_work_metadata_buffer is not None
                if build_kw:
                    kw_buf = k_work_metadata_buffer
                else:
                    dev = common_attn_metadata.query_start_loc.device
                    kw_buf = _dummy_kw.get(dev)
                    if kw_buf is None:
                        kw_buf = torch.empty((0, 2), dtype=torch.int32, device=dev)
                        _dummy_kw[dev] = kw_buf
                torch.ops.rsi_ascendc.build_qsa_metadata_decode_out(
                    common_attn_metadata.query_start_loc,
                    common_attn_metadata.seq_lens,
                    common_attn_metadata.slot_mapping,
                    common_attn_metadata.block_table_tensor,
                    t2r,
                    lpos,
                    vis,
                    slot,
                    kw_buf,
                    num_reqs,
                    num_mapped,
                    num_tokens,
                    max_num_work,
                    int(storage_block_size),
                    int(compress_ratio),
                    int(circular_buffer_size),
                    bool(build_kw),
                )
                if not _logged[0]:
                    _logged[0] = True
                    logger.info(
                        "[patch_rsi_fast_triton] HIT Wave 7.2 1-Kernel AscendC build_qsa_metadata_decode_out! reqs=%d tok=%d kw=%d cr=%d cbs=%d",
                        num_reqs, num_tokens, max_num_work, int(compress_ratio), int(circular_buffer_size),
                    )
                if circular_buffer_size == 0 and compress_ratio == 1:
                    slot = common_attn_metadata.slot_mapping[:num_tokens]
                return t2r, lpos, vis, slot
            return orig_fn(
                common_attn_metadata,
                token_to_req_buffer,
                logical_positions_buffer,
                visible_blocks_buffer,
                slot_mapping_buffer,
                storage_block_size=storage_block_size,
                compress_ratio=compress_ratio,
                circular_buffer_size=circular_buffer_size,
                k_work_metadata_buffer=k_work_metadata_buffer,
                request_capacity=request_capacity,
            )

        _qi.build_qsa_metadata = _w7_build_qsa_metadata
        if _va_qsa is not None and hasattr(_va_qsa, "qsa_indexer"):
            _va_qsa.qsa_indexer.build_qsa_metadata = _w7_build_qsa_metadata
        logger.info("[patch_rsi_fast_triton] Armed Wave 7.2 1-Kernel AscendC QSA metadata builder")
    except Exception as exc:
        logger.warning("[patch_rsi_fast_triton] Wave 7.2 QSA metadata hook failed: %s", exc)

apply()
_w7_patch_qsa_metadata()


# Wave 7.4: Zero-Transpose QSA canonical_qsa_rope_positions (eliminates 20x Transpose("3,4;2") = -0.36ms/step!)
try:
    import os as _os_qt
    if _os_qt.environ.get("RSI_W7_ZERO_QSA_TRANSPOSE", "0") == "1":
        from vllm.models.qwen4_exp.common import qsa_indexer as _qsa_idx_mod
        from vllm_ascend.models.qwen4_exp import input_adapter as _ia_mod
        _orig_canon = _qsa_idx_mod.canonical_qsa_rope_positions
        if not getattr(_orig_canon, "_rsi_w7_zero_t_wrapped", False):
            _w7_qt_logged = [False]
            def _rsi_w7_canonical_qsa_rope_positions(positions: torch.Tensor) -> torch.Tensor:
                if (
                    not torch.compiler.is_compiling()
                    and positions.ndim == 2
                    and positions.shape[0] == 3
                    and positions.device.type == "npu"
                    and int(positions.stride(1)) == 1
                ):
                    entry = _ia_mod._W7_PREPARED_POS_ROWS.get((positions.data_ptr(), positions.device))
                    if (
                        entry is not None
                        and int(positions.stride(0)) == entry[1]
                        and int(positions.shape[1]) <= entry[0]
                    ):
                        if not _w7_qt_logged[0]:
                            _w7_qt_logged[0] = True
                            logger.info(
                                "[Wave 7.4] HIT Zero-Transpose QSA canonical_qsa_rope_positions! pos=%s -> buf=%s (0x Transpose!)",
                                tuple(positions.shape), tuple(entry[2].shape),
                            )
                        return entry[2][: positions.shape[1]]
                return _orig_canon(positions)
            _rsi_w7_canonical_qsa_rope_positions._rsi_w7_zero_t_wrapped = True
            _qsa_idx_mod.canonical_qsa_rope_positions = _rsi_w7_canonical_qsa_rope_positions
            logger.info("[Wave 7.4] Armed Zero-Transpose QSA canonical_qsa_rope_positions!")
except Exception as _exc_qt:
    logger.warning("[Wave 7.4] Zero-Transpose QSA hook skipped: %s", _exc_qt)
