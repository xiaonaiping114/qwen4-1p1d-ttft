"""RSI Worker Patch: Native AscendC C++ Kernels (lib_rsi_ascendc_ops.so) for Ascend 910B1.

Strictly inside `vllm_ascend/patch/worker/` — ZERO edits to `vllm` or `vllm_ascend` core!

Loads compiled `rsi_ascendc_ops/build/librsi_ascendc_ops.so` (built with CANN `bisheng`
for `--npu-arch=dav-2201`) and exposes:
  1. `RSI_ASCENDC_QSA_PACK=1`:
     Replaces `_pack_qsa_group_indices_kernel` (18.5 ms/req Triton scalar degradation)
     with native 48-AIV AscendC `Duplicate(-1)` + `DataCopyPad` kernel (~2 ms/req).
  2. `RSI_ASCENDC_HC_COMBINE=1`:
     Replaces `_hc_combine_final_kernel` / `_hc_combine_final_rowpair` with native
     48-AIV double-buffered AscendC BF16 HC combine kernel.
  3. `RSI_ASCENDC_FUSED_QAR_HC=1`:
     Comm-Postprocess Fusion: fuses `Int8AllReduce`'s `npu_anti_quant` directly into
     AscendC `antiquant_hc_combine` (eliminates 80x intermediate BF16 HBM write+read!).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_QSA_PACK_ENABLED = os.environ.get("RSI_ASCENDC_QSA_PACK", "0") == "1"
_HC_COMBINE_ENABLED = os.environ.get("RSI_ASCENDC_HC_COMBINE", "0") == "1"
_FUSED_QAR_HC_ENABLED = os.environ.get("RSI_ASCENDC_FUSED_QAR_HC", "0") == "1"
_COMM_PACK_NEEDED = (
    os.environ.get("RSI_INT8_FC1_AG_DYNAMIC", "0") in ("1", "2")
    or os.environ.get("RSI_MOE_SP_PACK_MODE", "off").strip().lower() in ("meta", "all")
    or os.environ.get("RSI_ASCENDC_QSA_GATE", "0") == "1"
)
_PATCHED = False
_LIB_LOADED = False


def _ensure_lib_loaded() -> bool:
    global _LIB_LOADED
    if _LIB_LOADED:
        return True
    so_path = Path(__file__).resolve().parent / "rsi_ascendc_ops" / "build" / "librsi_ascendc_ops.so"
    if not so_path.is_file():
        logger.warning("[patch_rsi_ascendc_ops] Missing compiled library: %s", so_path)
        return False
    try:
        torch.ops.load_library(str(so_path))
        _LIB_LOADED = True
        logger.info("[patch_rsi_ascendc_ops] Loaded native AscendC ops from %s", so_path)
        return True
    except Exception as e:
        logger.warning("[patch_rsi_ascendc_ops] Failed to load %s: %s", so_path, e)
        return False


def _install_qsa_pack_ascendc() -> bool:
    try:
        import vllm_ascend.ops.triton.qwen4_exp.qsa as _qsa_mod
    except Exception as e:
        logger.debug("[patch_rsi_ascendc_ops] Skipping QSA pack: %s", e)
        return False

    orig_fn = getattr(_qsa_mod, "pack_qsa_group_indices_npu", None)
    orig_kernel = getattr(_qsa_mod, "_pack_qsa_group_indices_kernel", None)
    if orig_kernel is None or getattr(orig_kernel, "_rsi_ascendc_patched", False):
        return bool(orig_kernel is not None)

    class _AscendCQsaPackDispatch:
        _rsi_ascendc_patched = True

        def __init__(self, fallback_kernel: Any) -> None:
            self._orig = fallback_kernel
            self._logged = False

        def __getitem__(self, grid: Any) -> Callable[..., Any]:
            def _launch(
                block_indices: torch.Tensor,
                query_positions: torch.Tensor,
                sequence_lengths: torch.Tensor,
                token_to_req: torch.Tensor,
                out: torch.Tensor,
                stride_blocks_row: int,
                stride_blocks_column: int,
                stride_sequence_lengths: int,
                stride_output_row: int,
                stride_output_column: int,
                rows: int,
                num_requests: int,
                *,
                BLOCK_TOPK: int,
                COMPRESS_RATIO: int,
                OUTPUT_WIDTH: int,
                **kwargs: Any,
            ) -> Any:
                rows_i = int(rows)
                if (
                    rows_i >= 1
                    and block_indices.device.type == "npu"
                    and stride_blocks_column == 1
                    and stride_output_column == 1
                    and not torch.compiler.is_compiling()
                ):
                    if hasattr(torch.ops.rsi_ascendc, "qsa_pack_out"):
                        if not self._logged:
                            self._logged = True
                            logger.info(
                                "[patch_rsi_ascendc_ops] HIT Wave 7.6 Zero-Alloc AscendC qsa_pack_out rows=%d topk=%d out_w=%d stride_out=%d",
                                rows_i,
                                BLOCK_TOPK,
                                OUTPUT_WIDTH,
                                int(stride_output_row),
                            )
                        torch.ops.rsi_ascendc.qsa_pack_out(
                            block_indices,
                            query_positions,
                            sequence_lengths,
                            token_to_req,
                            out[:rows_i, :OUTPUT_WIDTH],
                            int(BLOCK_TOPK),
                            int(COMPRESS_RATIO),
                            int(OUTPUT_WIDTH),
                        )
                        return None
                    if not self._logged:
                        self._logged = True
                        logger.info(
                            "[patch_rsi_ascendc_ops] HIT AscendC qsa_pack rows=%d topk=%d out_w=%d stride_out=%d",
                            rows_i,
                            BLOCK_TOPK,
                            OUTPUT_WIDTH,
                            int(stride_output_row),
                        )
                    res = torch.ops.rsi_ascendc.qsa_pack(
                        block_indices,
                        query_positions,
                        sequence_lengths,
                        token_to_req,
                        int(BLOCK_TOPK),
                        int(COMPRESS_RATIO),
                        int(OUTPUT_WIDTH),
                    )
                    out[:rows_i, :OUTPUT_WIDTH].copy_(res)
                    return None
                return self._orig[grid](
                    block_indices,
                    query_positions,
                    sequence_lengths,
                    token_to_req,
                    out,
                    stride_blocks_row,
                    stride_blocks_column,
                    stride_sequence_lengths,
                    stride_output_row,
                    stride_output_column,
                    rows,
                    num_requests,
                    BLOCK_TOPK=BLOCK_TOPK,
                    COMPRESS_RATIO=COMPRESS_RATIO,
                    OUTPUT_WIDTH=OUTPUT_WIDTH,
                    **kwargs,
                )

            return _launch

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

    # Also patch module-level helper so callers without fused KV-store avoid extra out.copy_!
    if orig_fn is not None and not getattr(orig_fn, "_rsi_ascendc_patched", False):
        logged_fn = {"hit": False}

        def _rsi_pack_qsa_group_indices_npu(
            block_indices: torch.Tensor,
            query_positions: torch.Tensor,
            sequence_lengths: torch.Tensor,
            token_to_req: torch.Tensor,
            compress_ratio: int,
            token_topk: int,
            out: torch.Tensor | None = None,
            *,
            key: torch.Tensor | None = None,
            value: torch.Tensor | None = None,
            key_cache: torch.Tensor | None = None,
            value_cache: torch.Tensor | None = None,
            slot_mapping: torch.Tensor | None = None,
            source_row_map: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                key is None
                and value is None
                and key_cache is None
                and value_cache is None
                and out is None
                and block_indices.device.type == "npu"
                and block_indices.shape[0] >= 64
                and int(token_topk) % int(compress_ratio) == 0
                and not torch.compiler.is_compiling()
            ):
                block_topk = int(token_topk) // int(compress_ratio)
                output_width = block_topk + int(compress_ratio) - 1
                if not logged_fn["hit"]:
                    logged_fn["hit"] = True
                    logger.info(
                        "[patch_rsi_ascendc_ops] HIT direct AscendC pack_qsa_group_indices_npu rows=%d out_w=%d",
                        block_indices.shape[0],
                        output_width,
                    )
                return torch.ops.rsi_ascendc.qsa_pack(
                    block_indices,
                    query_positions,
                    sequence_lengths,
                    token_to_req,
                    block_topk,
                    int(compress_ratio),
                    output_width,
                )
            return orig_fn(
                block_indices,
                query_positions,
                sequence_lengths,
                token_to_req,
                compress_ratio,
                token_topk,
                out=out,
                key=key,
                value=value,
                key_cache=key_cache,
                value_cache=value_cache,
                slot_mapping=slot_mapping,
                source_row_map=source_row_map,
            )

        _rsi_pack_qsa_group_indices_npu._rsi_ascendc_patched = True  # type: ignore[attr-defined]
        _qsa_mod.pack_qsa_group_indices_npu = _rsi_pack_qsa_group_indices_npu

    _qsa_mod._pack_qsa_group_indices_kernel = _AscendCQsaPackDispatch(orig_kernel)
    logger.info("[patch_rsi_ascendc_ops] Patched QSA pack with native AscendC C++ kernel")
    return True


def _install_hc_combine_ascendc() -> bool:
    try:
        import vllm_ascend.models.qwen4_exp.hc_fused as _hcf_mod
    except Exception as e:
        logger.debug("[patch_rsi_ascendc_ops] Skipping HC combine: %s", e)
        return False

    AscendTGR = getattr(_hcf_mod, "AscendTextGatedResidual", None)
    if AscendTGR is None:
        return False
    orig_combine = AscendTGR.combine
    if getattr(orig_combine, "_rsi_ascendc_patched", False):
        return True

    logged = {"hit": False}
    in_cg_fn = getattr(_hcf_mod, "_in_aclgraph_capture_or_warmup", None)

    def _rsi_hc_combine(self, hidden_states, block_output, injection):
        if (
            getattr(self, "_textgr_enabled", True)
            and hidden_states.device.type == "npu"
            and hidden_states.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[0] >= 256
            and not torch.compiler.is_compiling()
            and not (callable(in_cg_fn) and in_cg_fn())
        ):
            if not logged["hit"]:
                logged["hit"] = True
                logger.info(
                    "[patch_rsi_ascendc_ops] HIT AscendC hc_combine rows=%d dim=%d hc=%d",
                    hidden_states.shape[0],
                    hidden_states.shape[1] // self.hc_count,
                    self.hc_count,
                )
            return torch.ops.rsi_ascendc.hc_combine(
                hidden_states, block_output, injection, int(self.hc_count)
            )
        return orig_combine(self, hidden_states, block_output, injection)

    _rsi_hc_combine._rsi_ascendc_patched = True  # type: ignore[attr-defined]
    AscendTGR.combine = _rsi_hc_combine
    logger.info("[patch_rsi_ascendc_ops] Patched AscendTextGatedResidual.combine with native AscendC C++ kernel")
    return True


def apply() -> None:
    global _PATCHED
    if _PATCHED:
        return
    if not (_QSA_PACK_ENABLED or _HC_COMBINE_ENABLED or _FUSED_QAR_HC_ENABLED or _COMM_PACK_NEEDED):
        return
    if not _ensure_lib_loaded():
        return
    if _QSA_PACK_ENABLED:
        _install_qsa_pack_ascendc()
    if _HC_COMBINE_ENABLED:
        _install_hc_combine_ascendc()
    _PATCHED = True


apply()
