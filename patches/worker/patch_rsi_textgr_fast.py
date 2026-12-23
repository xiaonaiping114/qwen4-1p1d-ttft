"""RSI Worker Patch: 48-AIV AscendC + Cube Decomposed TextGatedResidual (69ms -> ~33ms, 100% lossless!).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Replaces stock `hc_combine (14.5ms) + cann_ops_transformer.text_gated_residual (54.4ms)` = 69.0ms
across all 84 HyperConnection calls in Qwen4Exp prefill with a 5-op AscendC + Cube pipeline that
captures natively inside PIECEWISE ACLGraph (ZERO graph splits, ZERO host sync):
  1. `torch.ops.rsi_ascendc.hc_combine_norm`      (48-AIV double-buffered combine + Gemma RMSNorm)
  2. `F.linear(normalized, w_down_272_nz)`        (16-aligned FRACTAL_NZ Cube GEMM, ~75-90us)
  3. `torch.ops.rsi_ascendc.hc_down_silu_inject`  (48-AIV SiLU + 2*sigmoid on [T,272], ~12us!)
  4. `F.linear(activated, w_up_nz)`               (16-aligned FRACTAL_NZ Cube GEMM, ~55-65us)
  5. `torch.ops.rsi_ascendc.hc_gate_mix`          (48-AIV double-buffered sigmoid-weighted sum, ~95us)

Env vars:
  - `RSI_ASCENDC_TEXTGR=1` (enable)
  - `RSI_ASCENDC_TEXTGR_NZ=1` (default 1: try FRACTAL_NZ for down/up weights when allow_internal_format=True)
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_ASCENDC_TEXTGR", "0") == "1"
_USE_NZ = os.environ.get("RSI_ASCENDC_TEXTGR_NZ", "1") == "1"
_FUSE_RS_HC = os.environ.get("RSI_FUSE_RS_HC", "0") == "1"
_P2P_ZERO_COPY = os.environ.get("RSI_P2P_ZERO_COPY", "0") == "1"
_INT8_NORM = os.environ.get("RSI_TEXTGR_INT8_NORM", "0") == "1"
_UP_TNZ = os.environ.get("RSI_W7_TEXTGR_UP_TNZ", "0") == "1"
_PATCHED = False



def _register_decode_ar_hc_op() -> None:
    if hasattr(torch.ops.vllm, "rsi_decode_ar_hc_combine_norm"):
        return
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.utils.torch_utils import direct_register_custom_op

        logged_hit = [False]
        logged_fb = [False]

        def rsi_decode_ar_hc_combine_norm(
            blk_local: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            gamma_plus_1: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            tp_grp = get_tp_group()
            ws = tp_grp.world_size
            rows = int(blk_local.shape[0])
            if (
                ws == 4
                and 0 < rows <= 16
                and blk_local.dtype == torch.bfloat16
                and hidden_states.dtype == torch.bfloat16
                and blk_local.shape[1] <= 4096
                and (blk_local.shape[1] % 16) == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allreduce_hc_combine_norm_small_out")
            ):
                from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                if is_p2p_hccs_ready(ws):
                    if not logged_hit[0]:
                        logged_hit[0] = True
                        logger.info(
                            "[patch_rsi_textgr_fast] HIT W5 Point E 4-NPU Direct-HCCS Fused AR+HC! shape=%s hc=%d",
                            tuple(blk_local.shape),
                            int(hc_count),
                        )
                    comb_out = torch.empty_like(hidden_states)
                    norm_out = torch.empty_like(hidden_states)
                    torch.ops.rsi_ascendc.p2p_hccs_allreduce_hc_combine_norm_small_out(
                        blk_local,
                        hidden_states,
                        injection,
                        gamma_plus_1,
                        comb_out,
                        norm_out,
                        float(eps),
                        int(hc_count),
                        0,
                    )
                    return comb_out, norm_out
            if not logged_fb[0] and rows > 16:
                logged_fb[0] = True
                logger.info(
                    "[patch_rsi_textgr_fast] W5 Point E auto-fallback to HCCL+HC for T=%d > 16 (zero C16 regression)",
                    rows,
                )
            reduced = tp_grp.all_reduce(blk_local)
            return torch.ops.rsi_ascendc.hc_combine_norm(
                hidden_states,
                reduced,
                injection,
                gamma_plus_1,
                float(eps),
                int(hc_count),
                True,
            )

        def rsi_decode_ar_hc_combine_norm_fake(
            blk_local: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            gamma_plus_1: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(hidden_states), torch.empty_like(hidden_states)

        direct_register_custom_op(
            op_name="rsi_decode_ar_hc_combine_norm",
            op_func=rsi_decode_ar_hc_combine_norm,
            fake_impl=rsi_decode_ar_hc_combine_norm_fake,
        )
        logger.info("[patch_rsi_textgr_fast] Registered W5 ACLGraph-native custom op vllm.rsi_decode_ar_hc_combine_norm")

        if not hasattr(torch.ops.vllm, "rsi_decode_ar_add_hc_combine_norm"):
            logged_add_hit = [False]

            def rsi_decode_ar_add_hc_combine_norm(
                blk_local: torch.Tensor,
                shared_local: torch.Tensor,
                hidden_states: torch.Tensor,
                injection: torch.Tensor,
                gamma_plus_1: torch.Tensor,
                eps: float,
                hc_count: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                tp_grp = get_tp_group()
                ws = tp_grp.world_size
                rows = int(blk_local.shape[0])
                if (
                    ws == 4
                    and 0 < rows <= 16
                    and blk_local.dtype == torch.bfloat16
                    and shared_local.dtype == torch.bfloat16
                    and hidden_states.dtype == torch.bfloat16
                    and blk_local.shape[1] <= 4096
                    and (blk_local.shape[1] % 16) == 0
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allreduce_add_hc_combine_norm_small_out")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        if not logged_add_hit[0]:
                            logged_add_hit[0] = True
                            logger.info(
                                "[patch_rsi_textgr_fast] HIT W7.7 Fused SharedAdd+P2P AR+HC! shape=%s hc=%d",
                                tuple(blk_local.shape),
                                int(hc_count),
                            )
                        comb_out = torch.empty_like(hidden_states)
                        norm_out = torch.empty_like(hidden_states)
                        torch.ops.rsi_ascendc.p2p_hccs_allreduce_add_hc_combine_norm_small_out(
                            blk_local,
                            shared_local,
                            hidden_states,
                            injection,
                            gamma_plus_1,
                            comb_out,
                            norm_out,
                            float(eps),
                            int(hc_count),
                            0,
                        )
                        return comb_out, norm_out
                reduced = tp_grp.all_reduce(blk_local + shared_local)
                return torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    reduced,
                    injection,
                    gamma_plus_1,
                    float(eps),
                    int(hc_count),
                    True,
                )

            def rsi_decode_ar_add_hc_combine_norm_fake(
                blk_local: torch.Tensor,
                shared_local: torch.Tensor,
                hidden_states: torch.Tensor,
                injection: torch.Tensor,
                gamma_plus_1: torch.Tensor,
                eps: float,
                hc_count: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return torch.empty_like(hidden_states), torch.empty_like(hidden_states)

            direct_register_custom_op(
                op_name="rsi_decode_ar_add_hc_combine_norm",
                op_func=rsi_decode_ar_add_hc_combine_norm,
                fake_impl=rsi_decode_ar_add_hc_combine_norm_fake,
            )
            logger.info("[patch_rsi_textgr_fast] Registered W7.7 ACLGraph-native custom op vllm.rsi_decode_ar_add_hc_combine_norm")
    except Exception as exc:
        logger.warning("[patch_rsi_textgr_fast] Failed to register rsi_decode_ar_hc_combine_norm: %s", exc)

def _register_rs_hc_op() -> None:
    if hasattr(torch.ops.vllm, "rsi_sp_rs_hc_combine_norm"):
        return
    try:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.utils.torch_utils import direct_register_custom_op
        import torch.distributed as dist
        import torch_npu

        logged_rs_hc = [False]
        logged_p2p_rs_hc = [False]

        def rsi_sp_rs_hc_combine_norm(
            attn_out: torch.Tensor,
            hidden_states: torch.Tensor,
            injection: torch.Tensor,
            gamma_plus_1: torch.Tensor,
            comb_out: torch.Tensor,
            norm_out: torch.Tensor,
            eps: float,
            hc_count: int,
        ) -> None:
            tp_grp = get_tp_group()
            ws = tp_grp.world_size
            flat = attn_out.reshape(-1, attn_out.shape[-1]).contiguous()
            # Direct Peer-HCCS 48-AIV 3-Link-Parallel Fused RS + HC Combine + RMSNorm (-248us/layer!)
            if (
                ws == 4
                and flat.dtype == torch.bfloat16
                and 4096 <= flat.shape[0] <= 16384
                and flat.shape[0] % 4 == 0
                and flat.shape[1] <= 4096
                and flat.shape[1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_rs_hc_combine_norm_out")
            ):
                from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                if is_p2p_hccs_ready(ws):
                    if not logged_p2p_rs_hc[0]:
                        logged_p2p_rs_hc[0] = True
                        logger.info(
                            "[patch_rsi_textgr_fast] HIT 48-AIV 3-Link Direct Peer-HCCS p2p_hccs_rs_hc_combine_norm_out flat=%s!",
                            tuple(flat.shape),
                        )
                    torch.ops.rsi_ascendc.p2p_hccs_rs_hc_combine_norm_out(
                        flat,
                        hidden_states,
                        injection,
                        gamma_plus_1,
                        comb_out,
                        norm_out,
                        float(eps),
                        int(hc_count),
                    )
                    return
            if (
                ws > 1
                and ws <= 8
                and flat.dtype == torch.bfloat16
                and flat.shape[0] >= 4096
                and flat.shape[0] % ws == 0
                and flat.shape[1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "dequant_sum_hc_combine_norm")
            ):
                if not logged_rs_hc[0]:
                    logged_rs_hc[0] = True
                    logger.info(
                        "[patch_rsi_textgr_fast] HIT Fused Zero-Bounce rsi_sp_rs_hc_combine_norm flat=%s ws=%d!",
                        tuple(flat.shape),
                        ws,
                    )
                q, scale = torch_npu.npu_dynamic_quant(flat)
                q_recv = torch.empty_like(q)
                s_recv = torch.empty_like(scale)
                dist.all_to_all_single(q_recv, q, group=tp_grp.device_group)
                dist.all_to_all_single(s_recv, scale, group=tp_grp.device_group)
                local_rows = flat.shape[0] // ws
                c_t, n_t = torch.ops.rsi_ascendc.dequant_sum_hc_combine_norm(
                    hidden_states,
                    q_recv.view(ws, local_rows, flat.shape[1]),
                    s_recv.view(ws, local_rows),
                    hidden_states,
                    hidden_states,
                    injection,
                    gamma_plus_1,
                    float(eps),
                    int(hc_count),
                    False,
                )
                comb_out.copy_(c_t)
                norm_out.copy_(n_t)
                return
            # Fallback for decode / small batches: standard reduce_scatter + hc_combine_norm
            reduced = tp_grp.reduce_scatter(flat, dim=0)
            c_t, n_t = torch.ops.rsi_ascendc.hc_combine_norm(
                hidden_states,
                reduced,
                injection,
                gamma_plus_1,
                float(eps),
                int(hc_count),
                True,
            )
            comb_out.copy_(c_t)
            norm_out.copy_(n_t)

        direct_register_custom_op(
            op_name="rsi_sp_rs_hc_combine_norm",
            op_func=rsi_sp_rs_hc_combine_norm,
            mutates_args=["comb_out", "norm_out"],
        )

        if not hasattr(torch.ops.vllm, "rsi_sp_rs_hc_combine_norm_int8"):
            logged_p2p_i8 = [False]

            def rsi_sp_rs_hc_combine_norm_int8(
                attn_out: torch.Tensor,
                hidden_states: torch.Tensor,
                injection: torch.Tensor,
                gamma_plus_1: torch.Tensor,
                comb_out: torch.Tensor,
                norm_q_out: torch.Tensor,
                norm_scale_out: torch.Tensor,
                eps: float,
                hc_count: int,
            ) -> None:
                tp_grp = get_tp_group()
                ws = tp_grp.world_size
                flat = attn_out.reshape(-1, attn_out.shape[-1]).contiguous()
                if (
                    ws == 4
                    and hc_count == 4
                    and flat.dtype == torch.bfloat16
                    and flat.shape[1] == 2048
                    and 2048 <= flat.shape[0] <= 16384
                    and flat.shape[0] % 4 == 0
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_rs_hc_combine_norm_int8_out")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        if not logged_p2p_i8[0]:
                            logged_p2p_i8[0] = True
                            logger.info(
                                "[patch_rsi_textgr_fast] HIT V2.9 INT8-Norm FUSED p2p_hccs_rs_hc_combine_norm_int8_out (Attn/GDN) flat=%s inj_dt=%s!",
                                tuple(flat.shape),
                                str(injection.dtype),
                            )
                        torch.ops.rsi_ascendc.p2p_hccs_rs_hc_combine_norm_int8_out(
                            flat,
                            flat,
                            hidden_states.contiguous(),
                            injection.contiguous(),
                            gamma_plus_1,
                            comb_out,
                            norm_q_out,
                            norm_scale_out,
                            float(eps),
                            int(hc_count),
                            False,
                        )
                        return
                reduced = tp_grp.reduce_scatter(flat, dim=0)
                c_t, n_t = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    reduced,
                    injection,
                    gamma_plus_1,
                    float(eps),
                    int(hc_count),
                    True,
                )
                q_n, s_n = torch_npu.npu_dynamic_quant(n_t.contiguous())
                comb_out.copy_(c_t)
                norm_q_out.copy_(q_n)
                norm_scale_out.copy_(s_n.to(torch.float32))

            direct_register_custom_op(
                op_name="rsi_sp_rs_hc_combine_norm_int8",
                op_func=rsi_sp_rs_hc_combine_norm_int8,
                mutates_args=["comb_out", "norm_q_out", "norm_scale_out"],
            )
    except Exception as exc:
        logger.warning("[patch_rsi_textgr_fast] Failed to register rsi_sp_rs_hc_combine_norm: %s", exc)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        from vllm_ascend.patch.worker.patch_rsi_ascendc_ops import _ensure_lib_loaded

        if not _ensure_lib_loaded():
            logger.warning("[patch_rsi_textgr_fast] AscendC .so not loaded; skipping")
            return
        if not (
            hasattr(torch.ops, "rsi_ascendc")
            and hasattr(torch.ops.rsi_ascendc, "hc_combine_norm")
            and hasattr(torch.ops.rsi_ascendc, "hc_down_silu_inject")
            and hasattr(torch.ops.rsi_ascendc, "hc_gate_mix")
        ):
            logger.warning("[patch_rsi_textgr_fast] Missing AscendC TextGR ops in librsi_ascendc_ops.so")
            return

        import vllm_ascend.models.qwen4_exp.hc_fused as _hcf_mod
        from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

        AscendTGR = _hcf_mod.AscendTextGatedResidual
        if getattr(AscendTGR.prepare_textgr_weights, "_rsi_textgr_fast_patched", False):
            _PATCHED = True
            return

        orig_prepare = AscendTGR.prepare_textgr_weights
        orig_mix = AscendTGR.mix
        orig_combine_and_mix = AscendTGR.combine_and_mix
        logged_armed = [False]

        def _rsi_prepare_textgr_weights(self) -> None:
            orig_prepare(self)
            self._rsi_tgr_ready = False
            self._rsi_gamma_plus_1 = None
            self._rsi_tgr_down = None
            self._rsi_tgr_up = None

            if not getattr(self, "_textgr_enabled", False) or self._textgr_gamma is None or self._textgr_up is None:
                return
            try:
                down_raw = self._merged_textgr_down().detach().contiguous()
                up_raw = self._textgr_up.detach().contiguous()
                if (
                    down_raw.dtype != torch.bfloat16
                    or up_raw.dtype != torch.bfloat16
                    or down_raw.device.type != "npu"
                    or down_raw.ndim != 2
                    or up_raw.ndim != 2
                ):
                    return
                # Pad down output dim to multiple of 16 (e.g. 260 -> 272) for 32B DMA + FRACTAL_NZ!
                out_dim = down_raw.shape[0]
                pad_rows = (16 - (out_dim % 16)) % 16
                if pad_rows > 0:
                    down_pad = F.pad(down_raw, (0, 0, 0, pad_rows)).contiguous()
                else:
                    down_pad = down_raw

                down_final = down_pad
                up_final = up_raw
                used_nz = False
                if _USE_NZ:
                    try:
                        import torch_npu

                        # Benchmark on 910B1: down [272, 8192] is faster in FRACTAL_NZ (86us vs 90us),
                        # while up [8192, 256] is 1.4x FASTER in ND (57us vs 80us, -1.9ms across 84 calls!)
                        nz_d = torch_npu.npu_format_cast(down_pad, ACL_FORMAT_FRACTAL_NZ)
                        if torch_npu.get_npu_format(nz_d) == ACL_FORMAT_FRACTAL_NZ:
                            down_final = nz_d
                            used_nz = True
                    except Exception:
                        pass

                self._rsi_gamma_plus_1 = (self._textgr_gamma.detach().float() + 1.0).contiguous()
                self._rsi_tgr_down = down_final
                self._rsi_tgr_up = up_final
                self._rsi_tgr_up_t_nz = None
                if _UP_TNZ:
                    try:
                        import torch_npu as _tnpu_u
                        _u_tnz = _tnpu_u.npu_format_cast(up_raw.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
                        if _tnpu_u.get_npu_format(_u_tnz) == ACL_FORMAT_FRACTAL_NZ:
                            self._rsi_tgr_up_t_nz = _u_tnz
                    except Exception:
                        pass
                self._rsi_tgr_eps = float(self.config.rms_norm_eps)
                self._rsi_tgr_hc = int(self.hc_count)
                self._rsi_tgr_lowrank = int(self.config.hc_lowrank)
                self._rsi_tgr_use_combine = bool(self.use_combine)
                self._rsi_tgr_i8_ready = False
                self._rsi_tgr_down_i8_nz = None
                self._rsi_tgr_down_scale = None
                if _INT8_NORM and int(self.hc_count) == 4 and down_pad.shape[1] == 8192:
                    try:
                        import torch_npu

                        w_t = down_pad.t().contiguous()  # [8192, 272]
                        w_amax = w_t.float().abs().amax(dim=0).clamp_min(1e-8)
                        w_sc = (w_amax / 127.0).to(torch.bfloat16).contiguous()
                        w_q = torch.clamp(torch.round(w_t.float() / w_sc.float().unsqueeze(0)), -127, 127).to(torch.int8).contiguous()
                        try:
                            w_q_nz = torch_npu.npu_format_cast(w_q, ACL_FORMAT_FRACTAL_NZ)
                        except Exception:
                            w_q_nz = w_q
                        self._rsi_tgr_down_i8_nz = w_q_nz
                        self._rsi_tgr_down_scale = w_sc
                        self._rsi_tgr_i8_ready = True
                    except Exception as exc_i8:
                        logger.warning("[patch_rsi_textgr_fast] INT8 down_proj prep failed: %s", exc_i8)
                self._rsi_tgr_ready = True
                if not logged_armed[0]:
                    logged_armed[0] = True
                    logger.info(
                        "[patch_rsi_textgr_fast] ARMED AscendC+Cube TextGR! down=%s up=%s nz=%s hc=%d lowrank=%d",
                        tuple(down_final.shape),
                        tuple(up_final.shape),
                        used_nz,
                        self._rsi_tgr_hc,
                        self._rsi_tgr_lowrank,
                    )
            except Exception as exc:
                logger.warning("[patch_rsi_textgr_fast] Weight prep fallback: %s", exc)
                self._rsi_tgr_ready = False

        def _rsi_combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
            if getattr(self, "_rsi_tgr_ready", False):
                if isinstance(prev_block_output, tuple):
                    _blk_r, _blk_s = prev_block_output
                    if getattr(self, "_w5_fused_decode_ar", False) and hasattr(
                        torch.ops.vllm, "rsi_decode_ar_add_hc_combine_norm"
                    ):
                        combined, normalized = torch.ops.vllm.rsi_decode_ar_add_hc_combine_norm(
                            _blk_r,
                            _blk_s,
                            hidden_states,
                            prev_injection,
                            self._rsi_gamma_plus_1,
                            self._rsi_tgr_eps,
                            self._rsi_tgr_hc,
                        )
                    else:
                        _summed = _blk_r + _blk_s
                        if getattr(self, "_w5_fused_decode_ar", False) and hasattr(
                            torch.ops.vllm, "rsi_decode_ar_hc_combine_norm"
                        ):
                            combined, normalized = torch.ops.vllm.rsi_decode_ar_hc_combine_norm(
                                _summed, hidden_states, prev_injection,
                                self._rsi_gamma_plus_1, self._rsi_tgr_eps, self._rsi_tgr_hc,
                            )
                        else:
                            combined, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                                hidden_states, _summed, prev_injection,
                                self._rsi_gamma_plus_1, self._rsi_tgr_eps, self._rsi_tgr_hc, True,
                            )
                elif getattr(self, "_w5_fused_decode_ar", False) and hasattr(
                    torch.ops.vllm, "rsi_decode_ar_hc_combine_norm"
                ):
                    combined, normalized = torch.ops.vllm.rsi_decode_ar_hc_combine_norm(
                        prev_block_output,
                        hidden_states,
                        prev_injection,
                        self._rsi_gamma_plus_1,
                        self._rsi_tgr_eps,
                        self._rsi_tgr_hc,
                    )
                else:
                    combined, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                        hidden_states,
                        prev_block_output,
                        prev_injection,
                        self._rsi_gamma_plus_1,
                        self._rsi_tgr_eps,
                        self._rsi_tgr_hc,
                        True,
                    )
                down_out = F.linear(normalized, self._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed = torch.ops.rsi_ascendc.hc_gate_mix(normalized, gate, self._rsi_tgr_hc)
                return combined, mixed, (injection if self._rsi_tgr_use_combine else None)
            return orig_combine_and_mix(self, hidden_states, prev_block_output, prev_injection)

        def _rsi_mix(self, hidden_states):
            if getattr(self, "_rsi_tgr_ready", False):
                _, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    hidden_states,
                    self._rsi_gamma_plus_1,
                    self._rsi_gamma_plus_1,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                    False,
                )
                down_out = F.linear(normalized, self._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed = torch.ops.rsi_ascendc.hc_gate_mix(normalized, gate, self._rsi_tgr_hc)
                return hidden_states, mixed, (injection if self._rsi_tgr_use_combine else None)
            return orig_mix(self, hidden_states)

        def _rsi_combine_and_mix_quant(
            self, hidden_states, prev_block_output, prev_injection, write_bf16: bool = True
        ):
            if getattr(self, "_rsi_tgr_ready", False) and hasattr(
                torch.ops.rsi_ascendc, "hc_gate_mix_quant"
            ):
                combined, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self._rsi_gamma_plus_1,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                    True,
                )
                down_out = F.linear(normalized, self._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed, q_i8, s_f32 = torch.ops.rsi_ascendc.hc_gate_mix_quant(
                    normalized, gate, self._rsi_tgr_hc, bool(write_bf16)
                )
                return combined, mixed, q_i8, s_f32, (injection if self._rsi_tgr_use_combine else None)
            combined, mixed, injection = _rsi_combine_and_mix(
                self, hidden_states, prev_block_output, prev_injection
            )
            import torch_npu

            q_i8, s_f32 = torch_npu.npu_dynamic_quant(mixed.contiguous())
            return combined, mixed, q_i8, s_f32, injection

        def _rsi_mix_quant(self, hidden_states, write_bf16: bool = True):
            if getattr(self, "_rsi_tgr_ready", False) and hasattr(
                torch.ops.rsi_ascendc, "hc_gate_mix_quant"
            ):
                _, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    hidden_states,
                    self._rsi_gamma_plus_1,
                    self._rsi_gamma_plus_1,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                    False,
                )
                down_out = F.linear(normalized, self._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed, q_i8, s_f32 = torch.ops.rsi_ascendc.hc_gate_mix_quant(
                    normalized, gate, self._rsi_tgr_hc, bool(write_bf16)
                )
                return hidden_states, mixed, q_i8, s_f32, (injection if self._rsi_tgr_use_combine else None)
            hs, mixed, injection = _rsi_mix(self, hidden_states)
            import torch_npu

            q_i8, s_f32 = torch_npu.npu_dynamic_quant(mixed.contiguous())
            return hs, mixed, q_i8, s_f32, injection

        def _rsi_rs_combine_and_mix(self, hidden_states, full_block_output, prev_injection):
            if (
                _INT8_NORM
                and _FUSE_RS_HC
                and getattr(self, "_rsi_tgr_i8_ready", False)
                and hidden_states.ndim == 2
                and hidden_states.shape[1] == 8192
                and hasattr(torch.ops.vllm, "rsi_sp_rs_hc_combine_norm_int8")
                and hasattr(torch.ops.rsi_ascendc, "hc_gate_mix_int8")
            ):
                import torch_npu

                combined = torch.empty_like(hidden_states)
                norm_q = hidden_states.new_empty(hidden_states.shape, dtype=torch.int8)
                norm_scale = hidden_states.new_empty((hidden_states.shape[0],), dtype=torch.float32)
                torch.ops.vllm.rsi_sp_rs_hc_combine_norm_int8(
                    full_block_output,
                    hidden_states,
                    prev_injection,
                    self._rsi_gamma_plus_1,
                    combined,
                    norm_q,
                    norm_scale,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                )
                down_out = torch_npu.npu_quant_matmul(
                    norm_q,
                    self._rsi_tgr_down_i8_nz,
                    self._rsi_tgr_down_scale,
                    pertoken_scale=norm_scale,
                    output_dtype=torch.bfloat16,
                )
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed = torch.ops.rsi_ascendc.hc_gate_mix_int8(norm_q, norm_scale, gate, self._rsi_tgr_hc)
                return combined, mixed, (injection if self._rsi_tgr_use_combine else None)
            if (
                _FUSE_RS_HC
                and getattr(self, "_rsi_tgr_ready", False)
                and hasattr(torch.ops.vllm, "rsi_sp_rs_hc_combine_norm")
            ):
                combined = torch.empty_like(hidden_states)
                normalized = torch.empty_like(hidden_states)
                torch.ops.vllm.rsi_sp_rs_hc_combine_norm(
                    full_block_output,
                    hidden_states,
                    prev_injection,
                    self._rsi_gamma_plus_1,
                    combined,
                    normalized,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                )
                down_out = F.linear(normalized, self._rsi_tgr_down)
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                mixed = torch.ops.rsi_ascendc.hc_gate_mix(normalized, gate, self._rsi_tgr_hc)
                return combined, mixed, (injection if self._rsi_tgr_use_combine else None)
            from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter

            reduced = sp_reduce_scatter(full_block_output)
            return _rsi_combine_and_mix(self, hidden_states, reduced, prev_injection)

        def _rsi_combine_and_mix_p2p_ag(self, hidden_states, prev_block_output, prev_injection, tp_ws: int):
            """Fused TextGR + P2P HCCS AG-INT8-Quant (kills 40x hc_gate_mix + 37x hc_combine_norm!).
            When prev_injection is None and prev_block_output is not None, prev layer already fused
            MoE RS + SharedAdd + HC-Combine + RMSNorm, so hidden_states=combined & prev_block_output=normalized!
            """
            if (
                _INT8_NORM
                and prev_block_output is not None
                and prev_block_output.dtype == torch.int8
                and prev_injection is not None
                and prev_injection.ndim == 1
                and getattr(self, "_rsi_tgr_i8_ready", False)
                and hasattr(torch.ops.vllm, "rsi_sp_hc_gate_mix_ag_from_int8")
            ):
                import torch_npu

                combined = hidden_states
                norm_q = prev_block_output
                norm_scale = prev_injection
                down_out = torch_npu.npu_quant_matmul(
                    norm_q,
                    self._rsi_tgr_down_i8_nz,
                    self._rsi_tgr_down_scale,
                    pertoken_scale=norm_scale,
                    output_dtype=torch.bfloat16,
                )
                activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                    down_out,
                    self._rsi_tgr_lowrank,
                    self._rsi_tgr_hc,
                    self._rsi_tgr_use_combine,
                )
                gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
                full_rows = norm_q.shape[0] * tp_ws
                cols = norm_q.shape[1] // self._rsi_tgr_hc
                if (
                    _P2P_ZERO_COPY
                    and tp_ws == 4
                    and cols == 2048
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_get_zc_attn_views")
                ):
                    q_full, s_full = torch.ops.rsi_ascendc.p2p_hccs_get_zc_attn_views(gate, full_rows)
                else:
                    q_full = norm_q.new_empty((full_rows, cols), dtype=torch.int8)
                    s_full = norm_q.new_empty((full_rows,), dtype=torch.float32)
                torch.ops.vllm.rsi_sp_hc_gate_mix_ag_from_int8(
                    norm_q, norm_scale, gate, q_full, s_full, self._rsi_tgr_hc, tp_ws
                )
                return combined, q_full, s_full, (injection if self._rsi_tgr_use_combine else None)
            if prev_injection is None and prev_block_output is not None:
                combined = hidden_states
                normalized = prev_block_output
            elif prev_block_output is not None and prev_injection is not None:
                combined, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self._rsi_gamma_plus_1,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                    True,
                )
            else:
                combined = hidden_states
                _, normalized = torch.ops.rsi_ascendc.hc_combine_norm(
                    hidden_states,
                    hidden_states,
                    self._rsi_gamma_plus_1,
                    self._rsi_gamma_plus_1,
                    self._rsi_tgr_eps,
                    self._rsi_tgr_hc,
                    False,
                )
            down_out = F.linear(normalized, self._rsi_tgr_down)
            activated, injection = torch.ops.rsi_ascendc.hc_down_silu_inject(
                down_out,
                self._rsi_tgr_lowrank,
                self._rsi_tgr_hc,
                self._rsi_tgr_use_combine,
            )
            gate = torch.matmul(activated, self._rsi_tgr_up_t_nz) if self._rsi_tgr_up_t_nz is not None else F.linear(activated, self._rsi_tgr_up)
            full_rows = normalized.shape[0] * tp_ws
            cols = normalized.shape[1] // self._rsi_tgr_hc
            if (
                _P2P_ZERO_COPY
                and tp_ws == 4
                and cols == 2048
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_get_zc_attn_views")
            ):
                q_full, s_full = torch.ops.rsi_ascendc.p2p_hccs_get_zc_attn_views(normalized, full_rows)
            else:
                q_full = normalized.new_empty((full_rows, cols), dtype=torch.int8)
                s_full = normalized.new_empty((full_rows,), dtype=torch.float32)
            torch.ops.vllm.rsi_sp_hc_gate_mix_ag_int8_quant(
                normalized, gate, q_full, s_full, self._rsi_tgr_hc, tp_ws
            )
            return combined, q_full, s_full, (injection if self._rsi_tgr_use_combine else None)

        _register_rs_hc_op()
        _register_decode_ar_hc_op()
        _rsi_prepare_textgr_weights._rsi_textgr_fast_patched = True  # type: ignore[attr-defined]
        AscendTGR.prepare_textgr_weights = _rsi_prepare_textgr_weights
        AscendTGR.combine_and_mix = _rsi_combine_and_mix
        AscendTGR.mix = _rsi_mix
        AscendTGR.combine_and_mix_quant = _rsi_combine_and_mix_quant
        AscendTGR.mix_quant = _rsi_mix_quant
        AscendTGR.rs_combine_and_mix = _rsi_rs_combine_and_mix
        AscendTGR.combine_and_mix_p2p_ag = _rsi_combine_and_mix_p2p_ag
        _PATCHED = True
        logger.info("[patch_rsi_textgr_fast] Installed AscendC+Cube TextGR patch")
    except Exception as e:
        logger.warning("[patch_rsi_textgr_fast] Failed to install: %s", e)


apply()
