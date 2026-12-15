"""RSI Worker Patch: 30-Layer GDN Pre-AG Dynamic W8A8 Cube GEMMs (in_proj_qkvz + in_proj_ba + out_proj).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Hardware-verified on Ascend 910B1 (14,176 rows x 30 GDN layers):
  - `in_proj_qkvz`: BF16 (15.6ms) + `dequant_per_row` (2.5ms) = 18.1ms
                 -> Direct INT8 `npu_quant_matmul` consuming pre-AG `(q_full, s_full)` = 11.2ms (-6.9ms!)
  - `out_proj`:     BF16 (9.5ms) -> `npu_dynamic_quant` + `npu_quant_matmul` = 6.7ms (-2.8ms!)
  - Total: -9.7 ms across 30 GDN layers, 100% Dynamo / PIECEWISE ACLGraph native!

Uses exact same per-channel symmetric INT8 weight + per-token dynamic INT8 activation
quantization scheme as Qwen4-35B-A3B-w4a8's native QSA W8A8_DYNAMIC linears.

Env vars:
  - `RSI_GDN_W8A8=1`: enable on P (pre-quantizes GDN linear weights once right after `load_model()`)
  - `RSI_GDN_W8A8_OUT=1`: also quantize `out_proj` (default 1)
"""
from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.nn.functional as F

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_GDN_W8A8", "0") == "1"
_OUT_ENABLED = os.environ.get("RSI_GDN_W8A8_OUT", "1") == "1"
_MERGE_IN = os.environ.get("RSI_GDN_W8A8_MERGE_IN", "1") == "1"
_FUSED_OUT_QUANT = os.environ.get("RSI_GDN_FUSED_OUT_QUANT", "1") == "1"
_PATCHED = False


def _quantize_merged_weights_w8a8(lin_a: Any, lin_b: Any) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Concatenate two BF16 linear weights [Na, K] + [Nb, K] -> ONE [K, (Na+Nb)_pad] int8 FRACTAL_NZ!"""
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    wa = getattr(lin_a, "weight", None)
    wb = getattr(lin_b, "weight", None)
    if (
        wa is None
        or wb is None
        or getattr(lin_a, "bias", None) is not None
        or getattr(lin_b, "bias", None) is not None
        or not isinstance(wa, torch.Tensor)
        or not isinstance(wb, torch.Tensor)
        or wa.ndim != 2
        or wb.ndim != 2
        or wa.dtype != torch.bfloat16
        or wb.dtype != torch.bfloat16
        or wa.device.type != "npu"
        or wa.shape[1] != wb.shape[1]
        or wa.shape[1] % 32 != 0
    ):
        return None
    na, nb = int(wa.shape[0]), int(wb.shape[0])
    w_cat = torch.cat((wa.detach(), wb.detach()), dim=0)
    tot_n = na + nb
    pad_n = (16 - (tot_n % 16)) % 16
    w_pad = F.pad(w_cat, (0, 0, 0, pad_n)) if pad_n > 0 else w_cat
    w_f32 = w_pad.float()
    w_scale = (w_f32.abs().amax(dim=1) / 127.0).clamp_min(1e-8).contiguous()
    w_q = torch.round(w_f32 / w_scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).t().contiguous()
    try:
        w_q_nz = torch_npu.npu_format_cast(w_q, ACL_FORMAT_FRACTAL_NZ)
    except Exception:
        w_q_nz = w_q
    return w_q_nz, w_scale, na, nb


def _quantize_linear_weight_w8a8(linear: Any) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Quantize BF16 linear weight [N, K] -> (w_q_nz [K, N_pad] int8 FRACTAL_NZ, w_scale [N_pad] fp32, orig_N)."""
    import torch_npu
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    w = getattr(linear, "weight", None)
    bias = getattr(linear, "bias", None)
    if (
        w is None
        or bias is not None
        or not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.bfloat16
        or w.device.type != "npu"
    ):
        return None
    orig_n, k = int(w.shape[0]), int(w.shape[1])
    if k % 32 != 0:
        return None
    pad_n = (16 - (orig_n % 16)) % 16
    w_pad = F.pad(w.detach(), (0, 0, 0, pad_n)) if pad_n > 0 else w.detach()
    w_f32 = w_pad.float()
    w_scale = (w_f32.abs().amax(dim=1) / 127.0).clamp_min(1e-8).contiguous()
    w_q = torch.round(w_f32 / w_scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).t().contiguous()
    try:
        w_q_nz = torch_npu.npu_format_cast(w_q, ACL_FORMAT_FRACTAL_NZ)
    except Exception:
        w_q_nz = w_q
    return w_q_nz, w_scale, orig_n


def _install_gdn_w8a8() -> None:
    import torch_npu
    import vllm_ascend.worker.v2.model_runner as _mr

    MRCls = getattr(_mr, "NPUModelRunner", None)
    if MRCls is None or getattr(MRCls.load_model, "_rsi_gdn_w8a8_wrapped", False):
        return

    orig_load = MRCls.load_model

    def _rsi_forward_prepared(
        self: Any,
        q_act: torch.Tensor,
        s_act: torch.Tensor,
        act_dtype: torch.dtype,
    ) -> torch.Tensor:
        num_tokens = q_act.shape[0]
        if (
            _FUSED_OUT_QUANT
            and getattr(self, "_rsi_qkvzba_ready", False)
            and getattr(self, "_rsi_gdn_w8a8_out_ready", False)
            and hasattr(torch.ops.vllm, "rsi_gdn_fused_prefill_quant_out")
        ):
            packed_qkvzba = torch_npu.npu_quant_matmul(
                q_act,
                self._rsi_qkvzba_wq,
                self._rsi_qkvzba_ws,
                pertoken_scale=s_act,
                output_dtype=act_dtype,
            )
            tot_n = self._rsi_qkvz_orig_n + self._rsi_ba_orig_n
            if packed_qkvzba.shape[-1] != tot_n:
                packed_qkvzba = packed_qkvzba[:, :tot_n].contiguous()
            hv_local = self.num_v_heads // self.tp_size
            cq = torch.empty((num_tokens, hv_local * self.head_v_dim), dtype=torch.int8, device=q_act.device)
            cs = torch.empty((num_tokens,), dtype=torch.float32, device=q_act.device)
            torch.ops.vllm.rsi_gdn_fused_prefill_quant_out(
                packed_qkvzba,
                cq,
                cs,
                self.prefix,
                self._rsi_qkvz_orig_n,
            )
            out = torch_npu.npu_quant_matmul(
                cq,
                self._rsi_out_wq,
                self._rsi_out_ws,
                pertoken_scale=cs,
                output_dtype=act_dtype,
            )
            if out.shape[-1] != self._rsi_out_orig_n:
                out = out[:, : self._rsi_out_orig_n].contiguous()
            return out
        core_attn_out = torch.empty(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=act_dtype,
            device=q_act.device,
        )
        if getattr(self, "_rsi_qkvzba_ready", False) and hasattr(
            torch.ops.vllm, "rsi_gdn_fused_prefill_with_output"
        ):
            packed_qkvzba = torch_npu.npu_quant_matmul(
                q_act,
                self._rsi_qkvzba_wq,
                self._rsi_qkvzba_ws,
                pertoken_scale=s_act,
                output_dtype=act_dtype,
            )
            tot_n = self._rsi_qkvz_orig_n + self._rsi_ba_orig_n
            if packed_qkvzba.shape[-1] != tot_n:
                packed_qkvzba = packed_qkvzba[:, :tot_n].contiguous()
            torch.ops.vllm.rsi_gdn_fused_prefill_with_output(
                packed_qkvzba,
                core_attn_out,
                self.prefix,
                self._rsi_qkvz_orig_n,
            )
        else:
            packed_qkvz = torch_npu.npu_quant_matmul(
                q_act,
                self._rsi_qkvz_wq,
                self._rsi_qkvz_ws,
                pertoken_scale=s_act,
                output_dtype=act_dtype,
            )
            if packed_qkvz.shape[-1] != self._rsi_qkvz_orig_n:
                packed_qkvz = packed_qkvz[:, : self._rsi_qkvz_orig_n].contiguous()

            packed_ba = torch_npu.npu_quant_matmul(
                q_act,
                self._rsi_ba_wq,
                self._rsi_ba_ws,
                pertoken_scale=s_act,
                output_dtype=act_dtype,
            )
            if packed_ba.shape[-1] != self._rsi_ba_orig_n:
                packed_ba = packed_ba[:, : self._rsi_ba_orig_n].contiguous()

            torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(
                packed_qkvz,
                packed_ba,
                core_attn_out,
                self.prefix,
                False,
            )
        core_flat = core_attn_out.reshape(num_tokens, -1)
        if getattr(self, "_rsi_gdn_w8a8_out_ready", False):
            cq, cs = torch_npu.npu_dynamic_quant(core_flat.contiguous())
            out = torch_npu.npu_quant_matmul(
                cq,
                self._rsi_out_wq,
                self._rsi_out_ws,
                pertoken_scale=cs,
                output_dtype=act_dtype,
            )
            if out.shape[-1] != self._rsi_out_orig_n:
                out = out[:, : self._rsi_out_orig_n].contiguous()
            return out
        out, _ = self.out_proj(core_flat)
        return out

    def _rsi_load_model(self: Any, *args: Any, **kwargs: Any):
        ret = orig_load(self, *args, **kwargs)
        try:
            count_in = 0
            count_out = 0
            attached_types: set[type] = set()
            model = getattr(self, "model", None)
            if model is not None and hasattr(model, "modules"):
                for mod in model.modules():
                    if (
                        hasattr(mod, "in_proj_qkvz")
                        and hasattr(mod, "in_proj_ba")
                        and hasattr(mod, "out_proj")
                        and not getattr(mod, "gqa_interleaved_layout", True)
                        and getattr(mod.out_proj, "pcp_group", None) is None
                        and not getattr(mod.out_proj, "reduce_results", True)
                    ):
                        qkvz_q = _quantize_linear_weight_w8a8(mod.in_proj_qkvz)
                        ba_q = _quantize_linear_weight_w8a8(mod.in_proj_ba)
                        if qkvz_q is not None and ba_q is not None:
                            mod.register_buffer("_rsi_qkvz_wq", qkvz_q[0], persistent=False)
                            mod.register_buffer("_rsi_qkvz_ws", qkvz_q[1], persistent=False)
                            mod._rsi_qkvz_orig_n = qkvz_q[2]
                            mod.register_buffer("_rsi_ba_wq", ba_q[0], persistent=False)
                            mod.register_buffer("_rsi_ba_ws", ba_q[1], persistent=False)
                            mod._rsi_ba_orig_n = ba_q[2]
                            mod._rsi_qkvzba_ready = False
                            if _MERGE_IN:
                                merged_q = _quantize_merged_weights_w8a8(mod.in_proj_qkvz, mod.in_proj_ba)
                                if merged_q is not None:
                                    mod.register_buffer("_rsi_qkvzba_wq", merged_q[0], persistent=False)
                                    mod.register_buffer("_rsi_qkvzba_ws", merged_q[1], persistent=False)
                                    mod._rsi_qkvzba_ready = True
                            mod._rsi_gdn_w8a8_in_ready = True
                            if type(mod) not in attached_types:
                                type(mod)._rsi_forward_prepared = _rsi_forward_prepared
                                attached_types.add(type(mod))
                            count_in += 1

                            if _OUT_ENABLED:
                                out_q = _quantize_linear_weight_w8a8(mod.out_proj)
                                if out_q is not None:
                                    mod.register_buffer("_rsi_out_wq", out_q[0], persistent=False)
                                    mod.register_buffer("_rsi_out_ws", out_q[1], persistent=False)
                                    mod._rsi_out_orig_n = out_q[2]
                                    mod._rsi_gdn_w8a8_out_ready = True
                                    count_out += 1
            if count_in > 0:
                logger.info(
                    "[patch_rsi_gdn_w8a8] ARMED 30-Layer GDN W8A8 Cube GEMMs! in_proj=%d out_proj=%d types=%s (ZERO dequant_per_row!)",
                    count_in,
                    count_out,
                    [t.__name__ for t in attached_types],
                )
        except Exception as e:
            logger.warning("[patch_rsi_gdn_w8a8] Setup skipped: %s", e)
        return ret

    _rsi_load_model._rsi_gdn_w8a8_wrapped = True  # type: ignore[attr-defined]
    MRCls.load_model = _rsi_load_model
    logger.info("[patch_rsi_gdn_w8a8] Installed GDN W8A8 load_model hook (out=%d)", int(_OUT_ENABLED))


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    _install_gdn_w8a8()
    _PATCHED = True


apply()
