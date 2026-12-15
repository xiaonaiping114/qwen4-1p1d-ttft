"""RSI Worker Patch: Ascend 910B (A2) Vectorized Triton Kernels & lm_head Prefetch (Iter 6).

Strictly inside `vllm_ascend/patch/worker/` — ZERO edits to `vllm` source!

Directly targets the Top Triton/Memory bottlenecks measured in B1 `b3_off_c1` & `iter_002_c1` profiling:
  1. `_pack_qsa_group_indices_kernel` (`qsa.py`, 303.0 ms in `iter_002_c1`, `aiv_vec_ratio=0.026`!):
     - Root cause on 910B (Mem-based arch, `cannbot-knowledge/scalar_degradation_avoidance.md`):
       Stock kernel performs 4 `int32` vector `<`/`>=` comparisons (`columns < BLOCK_TOPK`,
       `columns < complete_groups`, `tail_offset >= 0`, `tail_offset < valid_tail_count`),
       forcing `HIVMLowerToLoopsPass` to lower the vector body into element-by-element scalar
       loops, AND launches `(rows,)` = `(16,215,)` single-row blocks across 48 AIV cores!
     - Fix (`RSI_TRITON_KERNEL_OPT=1`):
       * Intercepts `_qsa_mod._pack_qsa_group_indices_kernel` via `__getitem__` dispatch
         (works even when callers like `lightning_indexer.py` imported `pack_qsa_group_indices_npu` by value!).
       * Single `cols_f = columns.to(tl.float32)` + host constexpr `BLOCK_TOPK_F` eliminates ALL 4
         `int32` `<`/`>=` scalar lowerings (100% exact for all `OUTPUT_WIDTH <= 2^24`).
       * Uses exact `tl.arange(0, OUTPUT_WIDTH)` (zero OOB risk on Triton-Ascend address check,
         zero wasted padding lanes, unmasked store!).
       * 48-AIV persistent grid loop (`grid = (min(rows, num_aiv),)`) slashes launch overhead.
  2. `_hc_combine_final_kernel` (ODD rows: **866.8 ms** = 4.65% of Prefill in `iter_002_c1`!)
     + `_hc_combine_final_rowpair_kernel` (EVEN rows: **293.2 ms** = 1.57% -> **1,160 ms total = 6.22%!**):
     - Root cause:
       * Stock `_hc_combine_final` ONLY calls `_hc_combine_final_rowpair` when `rows % 2 == 0`,
         so ~75% of single-chunked 14k–16k Prefill batches (odd lengths like 14,171 / 16,215)
         fall back to `_hc_combine_final_kernel[(rows, 4, 2)]` (129,720 tiny blocks reloading
         `block_output` 4× per row — 2.3× slower!).
       * Even `_hc_combine_final_rowpair_kernel` launches `(cdiv(rows, 2),)` tiny 2-row blocks
         with masked loads/stores despite `GROUP_DIM=2048` being an exact power of 2!
     - Fix (`RSI_TRITON_KERNEL_OPT=1`):
       * Intercepts BOTH `_hc_mod._hc_combine_final_rowpair` (even rows) AND
         `_hc_mod._hc_combine_final_kernel` via `__getitem__` dispatch (odd rows inside the
         already-registered `torch.ops.vllm.qwen4_exp_ascend_hc_combine_final` custom op —
         zero graph breaks, 100% ACLGraph compatible!).
       * 48-AIV persistent grid (`grid = (min(rows, num_aiv),)`), loads `block_output` ONCE
         per row across all `HC_COUNT` channels, unmasked contiguous pow2 loads/stores,
         exact FP32 accumulation & `enable_fp_fusion=False` bit-exactness!
  3. Decode `lm_head` MatMulV2 (`aic_mte2_ratio=0.964` — 96.4% HBM weight-load bound):
     - Optional `RSI_LM_HEAD_PREFETCH=1`: `torch_npu.npu_prefetch(weight.data, hidden_states, bytes, 0)`
       on small Decode batches (`num_tokens <= 64`) per `cann-recipes-docs/prefetch_principles.md`.

Env gates (default OFF unless enabled in candidate config):
  - `RSI_HC_COMBINE_OPT=1` (PROVEN -374.2ms / -32.3% in Iter 6 Profiling; ODD+EVEN 48-AIV pow2!)
  - `RSI_QSA_PACK_OPT=1` (optional QSA pack kernel; independent from HC combine)
  - `RSI_TRITON_KERNEL_OPT=1` (legacy umbrella switch: enables both unless explicitly overridden)
  - `RSI_LM_HEAD_PREFETCH=1`
  - `RSI_LM_HEAD_PREFETCH_MB=64`
  - `RSI_LM_HEAD_PREFETCH_MAX_TOKENS=8` (default 8 -> C1 speedup without C16 batch contention!)
"""
from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Callable

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("patch_rsi_triton_kernels")
except Exception:
    logger = logging.getLogger("patch_rsi_triton_kernels")

_TRITON_OPT_ENABLED = os.environ.get("RSI_TRITON_KERNEL_OPT", "0") == "1"
_HC_COMBINE_OPT_ENABLED = os.environ.get(
    "RSI_HC_COMBINE_OPT", "1" if _TRITON_OPT_ENABLED else "0"
) == "1"
_QSA_PACK_OPT_ENABLED = os.environ.get(
    "RSI_QSA_PACK_OPT", "1" if _TRITON_OPT_ENABLED else "0"
) == "1"
_LM_HEAD_PREFETCH_ENABLED = os.environ.get("RSI_LM_HEAD_PREFETCH", "0") == "1"
_LM_HEAD_PREFETCH_BYTES = int(os.environ.get("RSI_LM_HEAD_PREFETCH_MB", "64")) * 1024 * 1024
_LM_HEAD_PREFETCH_MAX_TOKENS = int(os.environ.get("RSI_LM_HEAD_PREFETCH_MAX_TOKENS", "8"))
_PATCHED = False

# Ascend 910B1 (A2) hardware constants from cannbot-knowledge/platforms/concepts/ascend_910b.md
ASCEND_910B_NUM_AIC = 24
ASCEND_910B_NUM_AIV = 48
ASCEND_910B_UB_BYTES = 192 * 1024
ASCEND_910B_ALIGN_BYTES = 32
ASCEND_910B_FP32_EXACT_INT_MAX = 1 << 24  # 16,777,216


def get_aiv_core_count(default: int = ASCEND_910B_NUM_AIV) -> int:
    """Query NPU vector core count safely (falls back to 48 on 910B1)."""
    try:
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

        n = int(get_vectorcore_num())
        if n > 0:
            return n
    except Exception:
        pass
    return default


def persistent_aiv_grid(num_work_items: int, max_cores: int | None = None) -> tuple[int]:
    """Compute optimal 1D persistent grid for Ascend 910B AIV kernels (<= 48 blocks)."""
    cores = max_cores if (max_cores and max_cores > 0) else get_aiv_core_count()
    return (max(1, min(int(num_work_items), cores)),)


def check_910b_fp32_cmp_safe(max_index_val: int) -> bool:
    """Return True if max integer index fits exactly in IEEE-754 fp32 (<= 2^24)."""
    return 0 <= int(max_index_val) <= ASCEND_910B_FP32_EXACT_INT_MAX


# ---------------------------------------------------------------------------
# 1. Optimized 910B Triton Kernel for QSA Group Index Packing
#    (Intercepts _pack_qsa_group_indices_kernel directly so value-imported
#     callers like lightning_indexer.py ALWAYS hit it! Eliminates all 4 int32
#     `<`/`>=` scalar lowerings + exact OUTPUT_WIDTH + 48-AIV persistent grid)
# ---------------------------------------------------------------------------
def _install_qsa_pack_patch() -> bool:
    try:
        from vllm.triton_utils import HAS_TRITON, tl, triton
        import vllm_ascend.ops.triton.qwen4_exp.qsa as _qsa_mod
    except Exception as e:
        logger.debug("[patch_rsi_triton_kernels] Skipping QSA pack patch: %s", e)
        return False

    if not HAS_TRITON:
        return False

    orig_kernel = getattr(_qsa_mod, "_pack_qsa_group_indices_kernel", None)
    if orig_kernel is None or getattr(orig_kernel, "_rsi_triton_patched", False):
        return bool(orig_kernel is not None)

    @triton.jit
    def _rsi_pack_qsa_group_indices_persistent_kernel(
        block_indices_ptr,
        query_positions_ptr,
        sequence_lengths_ptr,
        token_to_req_ptr,
        output_ptr,
        stride_blocks_row,
        stride_blocks_column,
        stride_sequence_lengths,
        stride_output_row,
        stride_output_column,
        rows,
        num_requests,
        BLOCK_TOPK: tl.constexpr,
        BLOCK_TOPK_F: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        OUTPUT_WIDTH: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)

        # Precompute vector constants ONCE outside the persistent row loop.
        # Uses exact OUTPUT_WIDTH (zero OOB risk on Triton-Ascend address check,
        # unmasked store) and float32 comparisons to eliminate ALL 4 int32 `<`/`>=`
        # scalar lowerings on 910B (HIVMLowerToLoopsPass)!
        columns = tl.arange(0, OUTPUT_WIDTH)
        cols_f = columns.to(tl.float32)
        is_group = cols_f < BLOCK_TOPK_F
        is_tail_slot = ~is_group
        safe_group_column = tl.minimum(columns, BLOCK_TOPK - 1)
        tail_offset_i32 = (columns - BLOCK_TOPK).to(tl.int32)
        tail_offset_f32 = cols_f - BLOCK_TOPK_F

        for row in range(pid, rows, num_progs):
            query_position = tl.load(query_positions_ptr + row)
            request = tl.load(token_to_req_ptr + row)
            safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
            req_valid = (request >= 0) & (request < num_requests)
            sequence_length = tl.load(
                sequence_lengths_ptr + safe_request * stride_sequence_lengths,
                mask=req_valid,
                other=0,
            )
            complete_groups = tl.minimum(
                tl.minimum(
                    (query_position + 1) // COMPRESS_RATIO,
                    sequence_length // COMPRESS_RATIO,
                ),
                BLOCK_TOPK,
            )
            complete_groups_f = tl.maximum(complete_groups, 0).to(tl.float32)
            group_mask = is_group & (cols_f < complete_groups_f)
            group = tl.load(
                block_indices_ptr + row * stride_blocks_row + safe_group_column * stride_blocks_column,
                mask=group_mask,
                other=-1,
            )

            tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
            tail_count = tl.minimum((query_position + 1) - tail_start, COMPRESS_RATIO - 1)
            valid_tail_count_f = tl.maximum(
                tl.minimum(tail_count, sequence_length - tail_start), 0
            ).to(tl.float32)
            tail = tail_start.to(tl.int32) + tail_offset_i32
            valid_tail = is_tail_slot & (tail_offset_f32 < valid_tail_count_f)
            packed = tl.where(is_group, group, tl.where(valid_tail, tail, -1))
            tl.store(
                output_ptr + row * stride_output_row + columns * stride_output_column,
                packed,
            )

    class _RsiPackQsaKernelDispatch:
        _rsi_triton_patched = True

        def __init__(self, fallback_kernel: Any) -> None:
            self._orig = fallback_kernel
            self._logged_hit = False

        def __getitem__(self, grid: Any) -> Callable[..., Any]:
            def _launch(
                block_indices: Any,
                query_positions: Any,
                sequence_lengths: Any,
                token_to_req: Any,
                out: Any,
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
                if rows_i > 0 and check_910b_fp32_cmp_safe(OUTPUT_WIDTH):
                    pgrid = persistent_aiv_grid(rows_i)
                    if not self._logged_hit and rows_i >= 64:
                        self._logged_hit = True
                        logger.info(
                            "[patch_rsi_triton_kernels] HIT qsa_pack persistent fp32-cmp "
                            "rows=%d grid=%s output_width=%d",
                            rows_i,
                            pgrid,
                            OUTPUT_WIDTH,
                        )
                    return _rsi_pack_qsa_group_indices_persistent_kernel[pgrid](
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
                        rows_i,
                        num_requests,
                        BLOCK_TOPK=BLOCK_TOPK,
                        BLOCK_TOPK_F=float(BLOCK_TOPK),
                        COMPRESS_RATIO=COMPRESS_RATIO,
                        OUTPUT_WIDTH=OUTPUT_WIDTH,
                        **kwargs,
                    )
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

    _qsa_mod._pack_qsa_group_indices_kernel = _RsiPackQsaKernelDispatch(orig_kernel)
    logger.info(
        "[patch_rsi_triton_kernels] Patched qsa._pack_qsa_group_indices_kernel "
        "(910B fp32 vector cmp + exact OUTPUT_WIDTH + %d-AIV persistent grid)",
        get_aiv_core_count(),
    )
    return True


# ---------------------------------------------------------------------------
# 2. Optimized 910B Triton Kernel for HyperConnection Combine Final
#    (Covers BOTH EVEN rows via _hc_combine_final_rowpair AND ODD rows via
#     _hc_combine_final_kernel inside the registered custom op!
#     48-AIV persistent grid + single block_output load + unmasked pow2!)
# ---------------------------------------------------------------------------
def _can_use_fast_hc_pow2(
    residual: Any,
    block_output: Any,
    injection_or_res: Any,
    rows: int,
    group_dim: int,
    block_rows: int,
    hc_count: int,
    has_injection: bool,
    output: Any | None = None,
) -> bool:
    is_pow2 = group_dim > 0 and (group_dim & (group_dim - 1)) == 0
    if not (
        rows >= 16
        and is_pow2
        and group_dim <= 4096
        and block_rows == rows
        and 0 < hc_count <= 8
        and residual.ndim == 2
        and residual.stride(1) == 1
        and block_output.ndim == 2
        and block_output.stride(1) == 1
    ):
        return False
    if output is not None and (output.ndim != 2 or output.stride(1) != 1):
        return False
    if has_injection and (
        injection_or_res is None
        or injection_or_res.ndim != 2
        or injection_or_res.stride(1) != 1
    ):
        return False
    return True


def _install_hc_combine_final_patch() -> bool:
    try:
        import torch
        from vllm.triton_utils import HAS_TRITON, tl, triton
        import vllm_ascend.ops.triton.qwen4_exp.hc as _hc_mod
    except Exception as e:
        logger.debug("[patch_rsi_triton_kernels] Skipping HC combine patch: %s", e)
        return False

    if not HAS_TRITON:
        return False

    orig_rowpair = getattr(_hc_mod, "_hc_combine_final_rowpair", None)
    orig_kernel = getattr(_hc_mod, "_hc_combine_final_kernel", None)
    if orig_rowpair is None and orig_kernel is None:
        return False
    if (orig_rowpair is None or getattr(orig_rowpair, "_rsi_triton_patched", False)) and (
        orig_kernel is None or getattr(orig_kernel, "_rsi_triton_patched", False)
    ):
        return True

    @triton.jit
    def _rsi_hc_combine_final_persistent_pow2_kernel(
        residual_ptr,
        block_output_ptr,
        injection_ptr,
        output_ptr,
        rows,
        stride_residual_row,
        stride_block_row,
        stride_injection_row,
        stride_output_row,
        GROUP_DIM: tl.constexpr,
        HC_COUNT: tl.constexpr,
        HAS_INJECTION: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offsets = tl.arange(0, GROUP_DIM)

        for row in range(pid, rows, num_progs):
            r_base = residual_ptr + row * stride_residual_row
            b_base = block_output_ptr + row * stride_block_row
            o_base = output_ptr + row * stride_output_row
            # Load block_output ONCE per row and reuse across all HC_COUNT streams (zero mask!)
            block_out = tl.load(b_base + offsets).to(tl.float32)
            if HAS_INJECTION:
                i_base = injection_ptr + row * stride_injection_row
                for ch in tl.static_range(HC_COUNT):
                    ch_off = ch * GROUP_DIM + offsets
                    res = tl.load(r_base + ch_off).to(tl.float32)
                    mult = tl.load(i_base + ch).to(tl.float32)
                    tl.store(o_base + ch_off, res + block_out * mult)
            else:
                for ch in tl.static_range(HC_COUNT):
                    ch_off = ch * GROUP_DIM + offsets
                    res = tl.load(r_base + ch_off).to(tl.float32)
                    tl.store(o_base + ch_off, res + block_out)

    hit_state = {"even": False, "odd": False}

    if orig_rowpair is not None and not getattr(orig_rowpair, "_rsi_triton_patched", False):
        def _rsi_hc_combine_final_rowpair(
            residual: torch.Tensor,
            block_output: torch.Tensor,
            injection: torch.Tensor | None,
            hc_count: int,
        ) -> torch.Tensor:
            hc_count_i = int(hc_count)
            rows = int(residual.shape[0])
            group_dim = int(residual.shape[1]) // hc_count_i if (residual.ndim == 2 and hc_count_i > 0) else 0
            if _can_use_fast_hc_pow2(
                residual,
                block_output,
                injection,
                rows,
                group_dim,
                int(block_output.shape[0]),
                hc_count_i,
                injection is not None,
            ):
                output = residual.new_empty(residual.shape)
                grid = persistent_aiv_grid(rows)
                if not hit_state["even"] and rows >= 64:
                    hit_state["even"] = True
                    logger.info(
                        "[patch_rsi_triton_kernels] HIT hc_combine_final EVEN rows=%d grid=%s dim=%d hc=%d",
                        rows,
                        grid,
                        group_dim,
                        hc_count_i,
                    )
                _rsi_hc_combine_final_persistent_pow2_kernel[grid](
                    residual,
                    block_output,
                    residual if injection is None else injection,
                    output,
                    rows,
                    residual.stride(0),
                    block_output.stride(0),
                    0 if injection is None else injection.stride(0),
                    output.stride(0),
                    GROUP_DIM=group_dim,
                    HC_COUNT=hc_count_i,
                    HAS_INJECTION=injection is not None,
                    enable_fp_fusion=False,
                )
                return output
            return orig_rowpair(residual, block_output, injection, hc_count)

        _rsi_hc_combine_final_rowpair._rsi_triton_patched = True  # type: ignore[attr-defined]
        _hc_mod._hc_combine_final_rowpair = _rsi_hc_combine_final_rowpair

    if orig_kernel is not None and not getattr(orig_kernel, "_rsi_triton_patched", False):
        class _RsiHcCombineFinalKernelDispatch:
            _rsi_triton_patched = True

            def __init__(self, fallback_kernel: Any) -> None:
                self._orig = fallback_kernel

            def __getitem__(self, grid: Any) -> Callable[..., Any]:
                def _launch(
                    residual: Any,
                    block_output: Any,
                    injection_or_res: Any,
                    output: Any,
                    stride_residual_row: int,
                    stride_block_row: int,
                    stride_injection_row: int,
                    stride_output_row: int,
                    block_rows: int,
                    *,
                    GROUP_DIM: int,
                    HC_COUNT: int,
                    HAS_INJECTION: bool,
                    BLOCK_SIZE: int,
                    **kwargs: Any,
                ) -> Any:
                    rows = int(grid[0]) if (isinstance(grid, tuple) and len(grid) >= 1 and isinstance(grid[0], int)) else 0
                    if _can_use_fast_hc_pow2(
                        residual,
                        block_output,
                        injection_or_res,
                        rows,
                        int(GROUP_DIM),
                        int(block_rows),
                        int(HC_COUNT),
                        bool(HAS_INJECTION),
                        output=output,
                    ):
                        pgrid = persistent_aiv_grid(rows)
                        if not hit_state["odd"] and rows >= 64:
                            hit_state["odd"] = True
                            logger.info(
                                "[patch_rsi_triton_kernels] HIT hc_combine_final ODD rows=%d grid=%s dim=%d hc=%d",
                                rows,
                                pgrid,
                                GROUP_DIM,
                                HC_COUNT,
                            )
                        return _rsi_hc_combine_final_persistent_pow2_kernel[pgrid](
                            residual,
                            block_output,
                            injection_or_res,
                            output,
                            rows,
                            stride_residual_row,
                            stride_block_row,
                            stride_injection_row,
                            stride_output_row,
                            GROUP_DIM=int(GROUP_DIM),
                            HC_COUNT=int(HC_COUNT),
                            HAS_INJECTION=bool(HAS_INJECTION),
                            enable_fp_fusion=False,
                        )
                    return self._orig[grid](
                        residual,
                        block_output,
                        injection_or_res,
                        output,
                        stride_residual_row,
                        stride_block_row,
                        stride_injection_row,
                        stride_output_row,
                        block_rows,
                        GROUP_DIM=GROUP_DIM,
                        HC_COUNT=HC_COUNT,
                        HAS_INJECTION=HAS_INJECTION,
                        BLOCK_SIZE=BLOCK_SIZE,
                        **kwargs,
                    )

                return _launch

            def __getattr__(self, name: str) -> Any:
                return getattr(self._orig, name)

        _hc_mod._hc_combine_final_kernel = _RsiHcCombineFinalKernelDispatch(orig_kernel)

    logger.info(
        "[patch_rsi_triton_kernels] Patched hc._hc_combine_final_{rowpair,kernel} "
        "(ODD+EVEN rows >= 16, unmasked pow2 + %d-AIV persistent grid)",
        get_aiv_core_count(),
    )
    return True


# ---------------------------------------------------------------------------
# 3. Decode lm_head HBM -> L2 Async Weight Prefetch (cann-recipes-docs)
# ---------------------------------------------------------------------------
def _install_lm_head_prefetch_patch() -> bool:
    """Wrap Qwen4 compute_logits to issue non-blocking torch_npu.npu_prefetch for Decode batches."""
    try:
        import torch_npu
    except Exception:
        return False

    prefetch_fn = getattr(torch_npu, "npu_prefetch", None)
    if not callable(prefetch_fn):
        logger.debug("[patch_rsi_triton_kernels] torch_npu.npu_prefetch unavailable; skipping")
        return False

    candidate_specs = [
        ("vllm_ascend.models.qwen4_exp", "AscendQwen4ExpForConditionalGeneration"),
        ("vllm_ascend.models.qwen4_exp", "AscendQwen4ExpForCausalLM"),
        ("vllm_ascend.models.qwen4", "AscendQwen4ForConditionalGeneration"),
        ("vllm_ascend.models.qwen4", "AscendQwen4ForCausalLM"),
    ]
    patched_any = False
    for mod_name, cls_name in candidate_specs:
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
            if cls is None or not hasattr(cls, "compute_logits"):
                continue
            orig_compute_logits = cls.compute_logits
            if getattr(orig_compute_logits, "_rsi_prefetch_wrapped", False):
                patched_any = True
                continue

            def _make_wrapper(orig_fn):
                def _rsi_compute_logits(self, hidden_states, *args, **kwargs):
                    try:
                        if hidden_states is not None and hidden_states.shape[0] <= _LM_HEAD_PREFETCH_MAX_TOKENS:
                            lm_head = getattr(self, "lm_head", None)
                            if lm_head is None and hasattr(self, "language_model"):
                                lm_head = getattr(self.language_model, "lm_head", None)
                            weight = getattr(lm_head, "weight", None)
                            if weight is not None and hasattr(weight, "data"):
                                w_bytes = weight.numel() * weight.element_size()
                                p_bytes = min(w_bytes, _LM_HEAD_PREFETCH_BYTES)
                                if p_bytes > 0:
                                    prefetch_fn(weight.data, hidden_states, p_bytes, 0)
                    except Exception:
                        pass
                    return orig_fn(self, hidden_states, *args, **kwargs)

                _rsi_compute_logits._rsi_prefetch_wrapped = True  # type: ignore[attr-defined]
                return _rsi_compute_logits

            cls.compute_logits = _make_wrapper(orig_compute_logits)
            patched_any = True
            logger.info(
                "[patch_rsi_triton_kernels] Installed lm_head HBM->L2 prefetch on %s.%s (max=%d MiB)",
                mod_name,
                cls_name,
                _LM_HEAD_PREFETCH_BYTES // (1024 * 1024),
            )
        except Exception:
            continue
    return patched_any


def apply() -> None:
    global _PATCHED
    if _PATCHED:
        return
    if _QSA_PACK_OPT_ENABLED or _HC_COMBINE_OPT_ENABLED:
        n = 0
        if _QSA_PACK_OPT_ENABLED and _install_qsa_pack_patch():
            n += 1
        if _HC_COMBINE_OPT_ENABLED and _install_hc_combine_final_patch():
            n += 1
        logger.info(
            "[patch_rsi_triton_kernels] 910B Triton kernel optimizer active "
            "(hc_combine=%s, qsa_pack=%s, patched=%d)",
            _HC_COMBINE_OPT_ENABLED,
            _QSA_PACK_OPT_ENABLED,
            n,
        )
    if _LM_HEAD_PREFETCH_ENABLED:
        _install_lm_head_prefetch_patch()
    _PATCHED = True


apply()
