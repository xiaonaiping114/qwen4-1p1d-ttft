"""RSI Worker Patch: 48-AIV Double-Buffered AscendC Dilated PLE Short Conv Prefill (8.64ms -> ~0.7ms).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Replaces Triton `_ple_conv_kernel` (which launches T * (C/512) ~= 234,576 programs,
each doing a binary search and 4x redundant HBM reads, taking 8.64ms for 1 call!)
with our 48-AIV AscendC double-buffered sliding-window UB kernel `torch.ops.rsi_ascendc.ple_conv_prefill`
(TILE_C=1024, BUF_NUM=2, 1x HBM read + 1x HBM write, 48 tiles across 48 AIV cores, ZERO D2H sync).
Keeps `_ple_conv_writeback_kernel` for the 12-row state writeback (~0.02ms).

Env var:
  - `RSI_ASCENDC_PLE_CONV=1`
"""
from __future__ import annotations

import logging
import os

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_ASCENDC_PLE_CONV", "0") == "1"
_PATCHED = False


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        from vllm.triton_utils import triton
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
        from vllm_ascend.patch.worker.patch_rsi_ascendc_ops import _ensure_lib_loaded
        import vllm_ascend.ops.triton_ple as _triton_ple
        import vllm_ascend.models.qwen4_exp.ple as _qwen4_ple

        _ensure_lib_loaded()

        orig_prefill = _triton_ple.ple_conv_prefill
        if getattr(orig_prefill, "_rsi_ascendc_ple_wrapped", False):
            _PATCHED = True
            return

        logged_hit = [False]
        logged_miss = [False]

        def _rsi_ple_conv_prefill(
            inputs: torch.Tensor,
            residual: torch.Tensor,
            conv_state: torch.Tensor,
            conv_weights: torch.Tensor,
            state_indices: torch.Tensor,
            outer_residual: torch.Tensor | None,
            *,
            dilation: int,
            query_start_loc: torch.Tensor | None = None,
            has_initial_states: torch.Tensor | None = None,
            token_indices: torch.Tensor | None = None,
        ) -> None:
            has_op = hasattr(torch.ops, "rsi_ascendc") and hasattr(torch.ops.rsi_ascendc, "ple_conv_prefill")
            if (
                has_op
                and token_indices is None
                and query_start_loc is not None
                and has_initial_states is not None
                and state_indices.numel() == 1
                and dilation in (3, 4)
                and conv_weights.shape[1] == 4
                and inputs.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and conv_state.dtype == torch.bfloat16
                and inputs.dim() == 2
                and inputs.shape[0] >= 256
                and inputs.shape[1] % 1024 == 0
                and conv_state.stride(2) == 1
            ):
                T, C = inputs.shape
                K = conv_weights.shape[1]
                state_len = (K - 1) * dilation
                if conv_state.shape[2] == C and conv_state.shape[1] >= state_len:
                    if not logged_hit[0]:
                        logged_hit[0] = True
                        logger.info(
                            "[patch_rsi_ple_conv] HIT 48-AIV AscendC v2 ple_conv_prefill T=%d C=%d K=%d dilation=%d outer=%s",
                            T,
                            C,
                            K,
                            dilation,
                            outer_residual is not None,
                        )
                    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
                    if outer_residual is None:
                        # In Qwen4Exp SP mode, residual starts as zeros; AscendC writes silu(conv) directly!
                        torch.ops.rsi_ascendc.ple_conv_prefill(
                            inputs,
                            conv_state,
                            weights_by_tap,
                            residual,
                            state_indices,
                            query_start_loc,
                            has_initial_states,
                            int(NULL_BLOCK_ID),
                            int(dilation),
                        )
                    else:
                        # Non-SP path: residual = residual + silu(conv) + outer_residual
                        conv_tmp = torch.empty_like(residual)
                        torch.ops.rsi_ascendc.ple_conv_prefill(
                            inputs,
                            conv_state,
                            weights_by_tap,
                            conv_tmp,
                            state_indices,
                            query_start_loc,
                            has_initial_states,
                            int(NULL_BLOCK_ID),
                            int(dilation),
                        )
                        residual.add_(conv_tmp)
                        residual.add_(outer_residual)

                    # Keep exact 12-row state writeback (~0.02ms)
                    state_bs, state_ws, state_cs = conv_state.stride()
                    _triton_ple._ple_conv_writeback_kernel[(1, triton.cdiv(C, _triton_ple.PLE_BLOCK_C))](
                        inputs,
                        conv_state,
                        state_indices,
                        query_start_loc,
                        has_initial_states,
                        state_indices,
                        False,
                        state_indices.stride(0),
                        state_bs,
                        state_ws,
                        state_cs,
                        C=C,
                        BLOCK_C=_triton_ple.PLE_BLOCK_C,
                        STATE_LEN=state_len,
                        NULL_STATE_ID=NULL_BLOCK_ID,
                        num_warps=_triton_ple.PLE_NUM_WARPS,
                    )
                    return

            if not logged_miss[0] and inputs.shape[0] >= 256:
                logged_miss[0] = True
                logger.info(
                    "[patch_rsi_ple_conv] MISS fallback: has_op=%s outer=%s tok_idx=%s n_reqs=%d dil=%d w=%s in=%s st=%s st_stride=%s",
                    has_op,
                    outer_residual is not None,
                    token_indices is not None,
                    int(state_indices.numel()),
                    int(dilation),
                    tuple(conv_weights.shape),
                    tuple(inputs.shape),
                    tuple(conv_state.shape),
                    tuple(conv_state.stride()),
                )

            orig_prefill(
                inputs,
                residual,
                conv_state,
                conv_weights,
                state_indices,
                outer_residual,
                dilation=dilation,
                query_start_loc=query_start_loc,
                has_initial_states=has_initial_states,
                token_indices=token_indices,
            )

        _rsi_ple_conv_prefill._rsi_ascendc_ple_wrapped = True  # type: ignore[attr-defined]
        _triton_ple.ple_conv_prefill = _rsi_ple_conv_prefill
        _qwen4_ple.ple_conv_prefill = _rsi_ple_conv_prefill
        _PATCHED = True
        logger.info("[patch_rsi_ple_conv] Installed 48-AIV AscendC v2 ple_conv_prefill patch")
    except Exception as e:
        logger.warning("[patch_rsi_ple_conv] Failed to install: %s", e)


apply()
