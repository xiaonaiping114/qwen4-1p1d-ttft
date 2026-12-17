"""RSI Worker Patch: QSA 2-Way Query-SP (GBSA GQA 4->8) + Equal-Area 4-Way Indexer-SP.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Why this delivers ~65-75 ms pure hardware speedup on Ascend 910B1 (A2) TP=4 (Qwen4-35B-A3B):
  Qwen4-35B-A3B has 16 Q heads and 2 KV heads. Under TP=4 (1 KV head per rank):
    - KV head 0 is REPLICATED identically on TP ranks (0, 1).
    - KV head 1 is REPLICATED identically on TP ranks (2, 3).
    - LightningIndexerV2 (compressed K) is REPLICATED identically on ALL 4 TP ranks!
  In Exp 7 vs Exp 9 real 910B1 profiling (14k tokens):
    - GBSA at [14171, 4Q, 1KV] took 69.6-90.0 ms (memory-bound at GQA=4).
    - GBSA at [ 7086, 8Q, 1KV] took 30.7 ms (3.0x faster at GQA=8 -> ~-45ms!).
    - LightningIndexerV2 at 14171 rows took 30.1 ms; with EQUAL-CAUSAL-AREA sqrt(k/4) split
      (each rank gets exactly 25.0% of the causal triangle as a contiguous suffix!) -> ~8ms (~-22ms!).

Fixes from Exp 11 diagnostic:
  1. `QSAIndexerMetadata` exposes `num_decodes` and `num_prefills` (NOT `num_reqs`).
  2. `AscendQSAImpl._dispatch_qsa` has `qsa_request_plan` set even for single fresh prefills;
     do NOT bail on `request_plan is not None` when `num_decodes == 0 and num_prefills == 1`.
  3. Indexer-SP uses equal-causal-area contiguous split `b_k = round(rows * sqrt(k / ws))` so
     rank 3 doesn't do 7/16 = 43.75% of the causal triangle (true 4.0x load balance!).

100% mathematically bit-exact on single-request contiguous prefills; automatically
falls back to original path on decode / multi-request / chunk-continuation batches.

Env vars:
  - `RSI_QSA_QUERY_SP=1`
  - `RSI_QSA_INDEXER_SP=1`
  - `RSI_QSA_SP_MIN_ROWS=1024`
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_QUERY_SP = os.environ.get("RSI_QSA_QUERY_SP", "0") == "1"
_QUERY_SP_INT8 = os.environ.get("RSI_QSA_QSP_INT8", "0") == "1"
_QUERY_SP_ALT_BLOCK = int(os.environ.get("RSI_QSA_QSP_ALT_BLOCK", "256"))
_QUERY_SP_ASYNC_OVERLAP = os.environ.get("RSI_QSA_QSP_ASYNC_OVERLAP", "1") == "1"
_INDEXER_SP = os.environ.get("RSI_QSA_INDEXER_SP", "0") == "1"
_INDEXER_ZIGZAG = os.environ.get("RSI_QSA_INDEXER_ZIGZAG", "0") == "1"
_INDEXER_DIRECT_PACK = os.environ.get("RSI_QSA_INDEXER_DIRECT_PACK", "1") == "1"
_MIN_ROWS = int(os.environ.get("RSI_QSA_SP_MIN_ROWS", "1024"))
_PATCHED = False
_IN_QSA_NPUGRAPH_CAPTURE = False
_CAPTURED_LOCAL_COMPACT_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_CAPTURED_COMPACT_FULL_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_CAPTURED_COMPACT_SUB_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_LOCAL_COMPACT_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_COMPACT_FULL_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_COMPACT_SUB_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_COMPACT_TOPK_HANDOFF: dict[int, tuple[Any, ...]] = {}


def _get_compact_sub(dev: torch.device, local_rows: int, packed_width: int) -> torch.Tensor:
    key = (str(dev), local_rows, packed_width)
    buf = _CAPTURED_COMPACT_SUB_CACHE.get(key)
    if buf is not None:
        return buf
    buf = _COMPACT_SUB_CACHE.get(key)
    if buf is None:
        if not _IN_QSA_NPUGRAPH_CAPTURE and len(_COMPACT_SUB_CACHE) >= 4:
            _COMPACT_SUB_CACHE.clear()
        buf = torch.empty((local_rows, packed_width), dtype=torch.int32, device=dev)
        if _IN_QSA_NPUGRAPH_CAPTURE:
            _CAPTURED_COMPACT_SUB_CACHE[key] = buf
        else:
            _COMPACT_SUB_CACHE[key] = buf
    elif _IN_QSA_NPUGRAPH_CAPTURE:
        _CAPTURED_COMPACT_SUB_CACHE[key] = buf
    return buf


def _balanced_alt_split(num_tokens: int, blk: int) -> tuple[int, int, int, int, int, int]:
    """Causal-balanced alternating blk-row split (tail0 bias offsets subRank 1's +blk KV shift in [0..2048]!)."""
    n_pairs = num_tokens // (2 * blk)
    pair_end = n_pairs * 2 * blk
    rem = num_tokens - pair_end
    tail0 = min(blk, rem)
    tail1 = max(0, rem - blk)
    len0 = n_pairs * blk + tail0
    len1 = n_pairs * blk + tail1
    return n_pairs, pair_end, tail0, tail1, len0, len1


def _get_local_compact(dev: torch.device, max_chunk: int, packed_width: int) -> torch.Tensor:
    key = (str(dev), max_chunk, packed_width)
    buf = _CAPTURED_LOCAL_COMPACT_CACHE.get(key)
    if buf is not None:
        return buf
    buf = _LOCAL_COMPACT_CACHE.get(key)
    if buf is None:
        if not _IN_QSA_NPUGRAPH_CAPTURE and len(_LOCAL_COMPACT_CACHE) >= 4:
            _LOCAL_COMPACT_CACHE.clear()
        buf = torch.empty((max_chunk, packed_width), dtype=torch.int32, device=dev)
        if _IN_QSA_NPUGRAPH_CAPTURE:
            _CAPTURED_LOCAL_COMPACT_CACHE[key] = buf
        else:
            _LOCAL_COMPACT_CACHE[key] = buf
    elif _IN_QSA_NPUGRAPH_CAPTURE:
        _CAPTURED_LOCAL_COMPACT_CACHE[key] = buf
    return buf


def _get_compact_full(dev: torch.device, rows: int, packed_width: int) -> torch.Tensor:
    key = (str(dev), rows, packed_width)
    buf = _CAPTURED_COMPACT_FULL_CACHE.get(key)
    if buf is not None:
        return buf
    buf = _COMPACT_FULL_CACHE.get(key)
    if buf is None:
        if not _IN_QSA_NPUGRAPH_CAPTURE and len(_COMPACT_FULL_CACHE) >= 4:
            _COMPACT_FULL_CACHE.clear()
        buf = torch.empty((rows, packed_width), dtype=torch.int32, device=dev)
        if _IN_QSA_NPUGRAPH_CAPTURE:
            _CAPTURED_COMPACT_FULL_CACHE[key] = buf
        else:
            _COMPACT_FULL_CACHE[key] = buf
    elif _IN_QSA_NPUGRAPH_CAPTURE:
        _CAPTURED_COMPACT_FULL_CACHE[key] = buf
    return buf


def _is_single_req_fresh_prefill(
    num_tokens: int,
    attn_metadata: Any,
    logical_positions: torch.Tensor | None = None,
) -> bool:
    """Fast check that batch is 1 fresh contiguous prefill [0..T-1].

    Uses CPU-only checks first (zero D2H sync for decode / multi-req / dummy profiling),
    then caches `logical_positions[0] == 0` ONCE per step on `attn_metadata` (~5us across 10 layers).
    """
    if num_tokens < _MIN_ROWS:
        return False
    if not _IN_QSA_NPUGRAPH_CAPTURE:
        try:
            if torch.npu.is_current_stream_capturing():
                return False
        except Exception:
            pass
    max_q = getattr(attn_metadata, "max_query_len", None)
    if max_q is None or int(max_q) != num_tokens:
        return False
    num_decodes = getattr(attn_metadata, "num_decodes", None)
    num_prefills = getattr(attn_metadata, "num_prefills", None)
    if num_decodes is not None and int(num_decodes) != 0:
        return False
    if num_prefills is not None and int(num_prefills) != 1:
        return False
    cached = getattr(attn_metadata, "_rsi_is_pos0", None)
    if cached is not None:
        return bool(cached)
    # Fallback ONLY if metadata builder hook wasn't hit (e.g. unit test); avoid D2H sync in hot path!
    lpos = logical_positions if logical_positions is not None else getattr(attn_metadata, "logical_positions", None)
    if lpos is None or lpos.numel() == 0:
        cached = False
    else:
        cached = bool(int(lpos[0].item()) == 0)
    try:
        setattr(attn_metadata, "_rsi_is_pos0", cached)
    except Exception:
        pass
    return bool(cached)


def _install_metadata_pos0_hook() -> None:
    """Stamp `_rsi_is_pos0` using pure CPU metadata in BOTH QSAIndexerMetadataBuilder & AscendQSAMetadataBuilder — ZERO D2H .item() sync!"""
    try:
        import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod

        hooked_names: list[str] = []
        for cls_name in ("QSAIndexerMetadataBuilder", "AscendQSAMetadataBuilder"):
            BuilderCls = getattr(_qsa_mod, cls_name, None)
            if BuilderCls is None:
                continue
            orig_build = BuilderCls.build
            if getattr(orig_build, "_rsi_pos0_hooked", False):
                continue

            def _make_build(fn):
                def _rsi_build(self: Any, common_prefix_len: Any, common_attn_metadata: Any, *args: Any, **kwargs: Any):
                    meta = fn(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
                    try:
                        num_reqs = int(getattr(common_attn_metadata, "num_reqs", 0) or 0)
                        max_q = int(getattr(common_attn_metadata, "max_query_len", 0) or 0)
                        seq_cpu = getattr(common_attn_metadata, "seq_lens_cpu", None)
                        if seq_cpu is None:
                            seq_cpu = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                        if num_reqs == 1 and max_q >= _MIN_ROWS and seq_cpu is not None and len(seq_cpu) >= 1:
                            meta._rsi_is_pos0 = bool(int(seq_cpu[0]) == max_q)
                        else:
                            meta._rsi_is_pos0 = False
                    except Exception:
                        pass
                    return meta

                _rsi_build._rsi_pos0_hooked = True  # type: ignore[attr-defined]
                return _rsi_build

            BuilderCls.build = _make_build(orig_build)  # type: ignore[method-assign]
            hooked_names.append(cls_name)
        if hooked_names:
            logger.info("[patch_rsi_qsa_sp] Hooked %s.build for ZERO-sync CPU pos0 check", hooked_names)
    except Exception as e:
        logger.warning("[patch_rsi_qsa_sp] Could not hook QSA metadata builders: %s", e)


def _equal_area_bounds(rows: int, ws: int) -> list[int]:
    """Contiguous boundaries [0, b_1, ..., rows] with equal causal triangle area (b_k = rows * sqrt(k/ws))."""
    bounds = [0]
    for k in range(1, ws):
        b = int(round(rows * math.sqrt(k / ws)))
        b = max(bounds[-1], min(rows, b))
        bounds.append(b)
    bounds.append(rows)
    return bounds


def _install_indexer_sp() -> None:
    if not _INDEXER_SP:
        return
    _install_metadata_pos0_hook()
    try:
        import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod
        from vllm.distributed import get_tp_group
        from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
        from vllm_ascend.models.qwen4_exp.lightning_indexer import (
            qsa_select_paged_tokens_lightning_v2,
        )

        # When use_qsa_hotpath()=True (RSI_QWEN4_QSA_HOTPATH=1), keep native main KV store
        # separate from pack_qsa_group_indices_npu so 4-way Equal-Area Indexer-SP STILL fires!
        try:
            AttnCls = getattr(_qsa_mod, "AscendQwen4ExpQSAAttention", None)
            if AttnCls is not None and hasattr(AttnCls, "_can_fuse_main_kv_store"):
                orig_can_fuse = AttnCls._can_fuse_main_kv_store
                if not getattr(orig_can_fuse, "_rsi_idxsp_wrapped", False):
                    def _rsi_no_fuse_for_idxsp(self_attn, *a, **kw):
                        return False
                    _rsi_no_fuse_for_idxsp._rsi_idxsp_wrapped = True  # type: ignore[attr-defined]
                    AttnCls._can_fuse_main_kv_store = _rsi_no_fuse_for_idxsp
                    logger.info("[patch_rsi_qsa_sp] Separated main KV store so QSA Hotpath + 4-way Indexer-SP compose!")
        except Exception:
            pass

        orig_select = _qsa_mod.AscendQSAIndexer._select
        if getattr(orig_select, "_rsi_indexer_sp_wrapped", False):
            return

        logged_hit = [False]
        logged_skip = [False]

        def _rsi_indexer_select(
            self: Any,
            query: torch.Tensor,
            metadata: Any,
            out: torch.Tensor | None,
            *,
            main_key: torch.Tensor | None = None,
            main_value: torch.Tensor | None = None,
            main_key_cache: torch.Tensor | None = None,
            main_value_cache: torch.Tensor | None = None,
            main_slot_mapping: torch.Tensor | None = None,
            main_source_row_map: torch.Tensor | None = None,
        ) -> torch.Tensor:
            try:
                from vllm_ascend.patch.worker import patch_rsi_prefill_mtp_cache_only as _pmtp

                if getattr(_pmtp._TLS, "mtp_kv_store_only", False) and out is not None:
                    return out
            except Exception:
                pass
            rows = int(query.shape[0])
            fused_main_store = use_qsa_hotpath() and main_key is not None
            if fused_main_store or not _is_single_req_fresh_prefill(rows, metadata):
                if rows >= _MIN_ROWS and not logged_skip[0]:
                    logged_skip[0] = True
                    logger.info(
                        "[patch_rsi_qsa_sp] SKIP Indexer-SP: rows=%d fused_main=%s dec=%s pre=%s max_q=%s max_s=%s",
                        rows,
                        fused_main_store,
                        getattr(metadata, "num_decodes", None),
                        getattr(metadata, "num_prefills", None),
                        getattr(metadata, "max_query_len", None),
                        getattr(metadata, "max_seq_len", None),
                    )
                return orig_select(
                    self,
                    query,
                    metadata,
                    out,
                    main_key=main_key,
                    main_value=main_value,
                    main_key_cache=main_key_cache,
                    main_value_cache=main_value_cache,
                    main_slot_mapping=main_slot_mapping,
                    main_source_row_map=main_source_row_map,
                )

            tp_grp = get_tp_group()
            ws = tp_grp.world_size
            rank = tp_grp.rank_in_group
            if ws <= 1 or rows < ws * 256:
                return orig_select(self, query, metadata, out)

            packed_width = self.token_topk // self.compress_ratio + self.compress_ratio - 1
            if out is None or out.ndim != 2 or out.shape[0] < rows:
                return orig_select(self, query, metadata, out)

            if _INDEXER_ZIGZAG and rows >= ws * 512:
                # Ring-Attention Zig-Zag pairing: each rank owns 2 symmetric segments
                # [seg[r]:seg[r+1]] and [seg[2*ws-1-r]:seg[2*ws-r]] -> 2x smaller AG!
                # When ws==4 and RSI_QSA_INDEXER_ZIGZAG_BALANCED=1, empirically reweight the
                # 4 rank pairs (rank 0 has max_kv=T vs rank 3 max_kv=5T/8 -> 1.35x slower in Exp 30:
                # tp0=7.50ms, tp1=6.63ms, tp2=6.00ms, tp3=5.57ms) to equalize wall time across ranks!
                n_seg = 2 * ws
                if ws == 4 and os.environ.get("RSI_QSA_INDEXER_ZIGZAG_BALANCED", "1") == "1":
                    # Symmetric weights summing to 1.0: [w0, w1, w2, w3, w3, w2, w1, w0] / 2
                    # Tuned from Exp 31 4-rank trace (r0=6.11, r1=6.61, r2=5.86, r3=5.79ms) -> ~6.08ms balanced!
                    half_w = (0.106, 0.114, 0.136, 0.144, 0.144, 0.136, 0.114, 0.106)
                    seg = [0]
                    acc = 0.0
                    for wi in half_w[:-1]:
                        acc += wi
                        seg.append(int(round(rows * acc)))
                    seg.append(rows)
                else:
                    seg = [int(round(rows * k / n_seg)) for k in range(n_seg + 1)]
                s1, e1 = seg[rank], seg[rank + 1]
                s2, e2 = seg[n_seg - 1 - rank], seg[n_seg - rank]
                l1, l2 = e1 - s1, e2 - s2
                local_rows = l1 + l2
                max_chunk = max(
                    (seg[r + 1] - seg[r]) + (seg[n_seg - r] - seg[n_seg - 1 - r]) for r in range(ws)
                )
                # Align max_chunk to multiple of 16 so local_compact.nbytes (i32 and i16) % 32 == 0 for P2P HCCS!
                max_chunk = ((max_chunk + 15) // 16) * 16

                if not logged_hit[0]:
                    logged_hit[0] = True
                    logger.info(
                        "[patch_rsi_qsa_sp] HIT %d-way ZIG-ZAG QSA Indexer-SP! rows=%d rank=%d segs=[%d:%d]+[%d:%d] (%d rows, max_chunk=%d -> 2x smaller AG!) packed_width=%d",
                        ws,
                        rows,
                        rank,
                        s1,
                        e1,
                        s2,
                        e2,
                        local_rows,
                        max_chunk,
                        packed_width,
                    )

                cache_key = f"_rsi_idx_zz_meta_{rows}_{rank}"
                sub_meta = getattr(metadata, cache_key, None)
                if sub_meta is None:
                    device = query.device
                    sub_seq_lens = torch.empty((2,), dtype=metadata.seq_lens.dtype, device=device)
                    sub_seq_lens[0].fill_(e1)
                    sub_seq_lens[1].fill_(e2)
                    sub_q_start = torch.zeros((3,), dtype=metadata.query_start_loc.dtype, device=device)
                    sub_q_start[1].fill_(l1)
                    sub_q_start[2].fill_(local_rows)
                    sub_tok2req = torch.zeros((local_rows,), dtype=metadata.token_to_req.dtype, device=device)
                    if l2 > 0:
                        sub_tok2req[l1:].fill_(1)
                    sub_lpos = torch.cat([metadata.logical_positions[s1:e1], metadata.logical_positions[s2:e2]], dim=0)
                    sub_bt = metadata.block_table[:1].expand(2, -1).contiguous()
                    sub_slot = torch.cat([metadata.slot_mapping[s1:e1], metadata.slot_mapping[s2:e2]], dim=0)

                    class _SubMetaZZ:
                        pass

                    sm = _SubMetaZZ()
                    sm.num_actual_tokens = local_rows
                    sm.num_decodes = 0
                    sm.num_prefills = 2
                    sm.max_query_len = max(l1, l2)
                    sm.max_seq_len = e2
                    sm.block_table = sub_bt
                    sm.slot_mapping = sub_slot
                    sm.token_to_req = sub_tok2req
                    sm.logical_positions = sub_lpos
                    sm.query_start_loc = sub_q_start
                    sm.seq_lens = sub_seq_lens
                    try:
                        from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import (
                            prepare_qsa_lightning_v2_inputs,
                        )
                        import cann_ops_transformer  # noqa: F401

                        q_dummy = torch.cat([query[s1:e1], query[s2:e2]], dim=0)
                        w, cu_q, cmp_len, res_len = prepare_qsa_lightning_v2_inputs(
                            q_dummy, sub_seq_lens, sub_q_start, self.compress_ratio
                        )
                        sm.qsa_num_live_tokens = local_rows
                        sm.qsa_score_weights = w
                        sm.qsa_cu_seqlens_q = cu_q
                        sm.qsa_compressed_lengths = cmp_len
                        sm.qsa_residual_lengths = res_len
                        sm.qsa_lightning_v2_metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                            q_dummy.shape[1],
                            1,
                            128,
                            self.token_topk // self.compress_ratio,
                            batch_size=2,
                            cu_seqlens_q=cu_q,
                            seqused_k=cmp_len,
                            cmp_residual_k=res_len,
                            layout_q="TND",
                            layout_k="PA_BBND",
                            mask_mode=3,
                            cmp_ratio=self.compress_ratio,
                        )
                    except Exception:
                        pass
                    setattr(metadata, cache_key, sm)
                    sub_meta = sm

                local_compact = _get_local_compact(query.device, max_chunk, packed_width)
                if local_rows > 0:
                    q_sub = torch.cat([query[s1:e1], query[s2:e2]], dim=0).contiguous()
                    did_direct = False
                    if (
                        _INDEXER_DIRECT_PACK
                        and getattr(sub_meta, "qsa_lightning_v2_metadata", None) is not None
                        and hasattr(torch.ops, "cann_ops_transformer")
                        and hasattr(torch.ops, "rsi_ascendc")
                        and hasattr(torch.ops.rsi_ascendc, "qsa_pack")
                        and int(self.token_topk) % int(self.compress_ratio) == 0
                    ):
                        try:
                            from vllm_ascend.models.qwen4_exp.lightning_indexer import canonicalize_singleton_dim_strides

                            ck_cache = canonicalize_singleton_dim_strides(self.compressed_key_cache.kv_cache)
                            block_topk = int(self.token_topk) // int(self.compress_ratio)
                            groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
                                q_sub,
                                ck_cache,
                                sub_meta.qsa_score_weights,
                                block_topk,
                                block_table=sub_meta.block_table[:2],
                                metadata=sub_meta.qsa_lightning_v2_metadata,
                                return_value=0,
                                cu_seqlens_q=sub_meta.qsa_cu_seqlens_q,
                                seqused_k=sub_meta.qsa_compressed_lengths,
                                cmp_residual_k=sub_meta.qsa_residual_lengths,
                                layout_q="TND",
                                layout_k="PA_BBND",
                                mask_mode=3,
                                cmp_ratio=self.compress_ratio,
                            )
                            packed_local = torch.ops.rsi_ascendc.qsa_pack(
                                groups.squeeze(1),
                                sub_meta.logical_positions,
                                sub_meta.seq_lens,
                                sub_meta.token_to_req,
                                block_topk,
                                int(self.compress_ratio),
                                packed_width,
                            )
                            local_compact[:local_rows].copy_(packed_local)
                            did_direct = True
                            if not getattr(_rsi_indexer_select, "_logged_direct_pack", False):
                                _rsi_indexer_select._logged_direct_pack = True  # type: ignore[attr-defined]
                                logger.info(
                                    "[patch_rsi_qsa_sp] HIT Zero-Alloc Direct lightning_indexer + AscendC qsa_pack! local_rows=%d W=%d (kills 580MB fill+copy!)",
                                    local_rows,
                                    packed_width,
                                )
                        except Exception as exc:
                            if not getattr(_rsi_indexer_select, "_logged_direct_err", False):
                                _rsi_indexer_select._logged_direct_err = True  # type: ignore[attr-defined]
                                logger.warning("[patch_rsi_qsa_sp] Direct qsa_pack fallback: %s", exc)
                    if not did_direct:
                        if out.shape[1] == packed_width:
                            qsa_select_paged_tokens_lightning_v2(
                                q_sub,
                                self.compressed_key_cache.kv_cache,
                                sub_meta,
                                self.token_topk,
                                self.compress_ratio,
                                local_compact[:local_rows],
                            )
                        else:
                            local_out = torch.full((local_rows, out.shape[1]), -1, dtype=torch.int32, device=query.device)
                            qsa_select_paged_tokens_lightning_v2(
                                q_sub,
                                self.compressed_key_cache.kv_cache,
                                sub_meta,
                                self.token_topk,
                                self.compress_ratio,
                                local_out,
                            )
                            local_compact[:local_rows].copy_(local_out[:, :packed_width])

                use_p2p_i16 = False
                if (
                    ws == 4
                    and out.shape[1] >= packed_width
                    and packed_width <= 4096
                    and out.is_contiguous()
                    and os.environ.get("RSI_QSA_INDEXER_P2P_I16", "0") == "1"
                    and os.environ.get("RSI_P2P_HCCS", "0") == "1"
                    and (rows // max(1, int(self.compress_ratio)) + 64) < 32767
                    and ((max_chunk * packed_width + 15) & ~15) * 4 * 2
                    <= int(os.environ.get("RSI_P2P_HCCS_SLOT_MB", "40")) * 1024 * 1024
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allgather_i32_as_i16_zigzag_out")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        use_p2p_i16 = True
                if use_p2p_i16:
                    seg1_starts = [seg[r] for r in range(ws)]
                    seg1_lens = [seg[r + 1] - seg[r] for r in range(ws)]
                    seg2_starts = [seg[n_seg - 1 - r] for r in range(ws)]
                    seg2_lens = [seg[n_seg - r] - seg[n_seg - 1 - r] for r in range(ws)]
                    # When Query-SP alt-block is active on the same single-req fresh prefill, scatter ONLY
                    # mySubRank's rows directly into compact_sub -> 50% less HBM write + ZERO 10x ViewCopy!
                    qsp_blk = _QUERY_SP_ALT_BLOCK
                    if (
                        _QUERY_SP
                        and qsp_blk >= 8
                        and (qsp_blk % 8 == 0)
                        and rows >= 2 * qsp_blk
                        and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allgather_i32_as_i16_zigzag_sub_out")
                    ):
                        _, _, _, _, l0_qsp, l1_qsp = _balanced_alt_split(rows, qsp_blk)
                        sub_rows = l0_qsp if (rank % 2 == 0) else l1_qsp
                        compact_sub = _get_compact_sub(query.device, sub_rows, packed_width)
                        torch.ops.rsi_ascendc.p2p_hccs_allgather_i32_as_i16_zigzag_sub_out(
                            local_compact,
                            compact_sub,
                            seg1_starts,
                            seg1_lens,
                            seg2_starts,
                            seg2_lens,
                            int(qsp_blk),
                            int(rows),
                        )
                        _COMPACT_TOPK_HANDOFF[out.data_ptr()] = ("sub", rows, qsp_blk, compact_sub)
                        if not getattr(_rsi_indexer_select, "_logged_p2p_i16", False):
                            _rsi_indexer_select._logged_p2p_i16 = True  # type: ignore[attr-defined]
                            logger.info(
                                "[patch_rsi_qsa_sp] HIT V2.10 Half-Traffic Direct-to-compact_sub P2P HCCS i32->i16 Zig-Zag! shape=%s compact_sub=%s blk=%d (ZERO ViewCopy!)",
                                tuple(local_compact.shape),
                                tuple(compact_sub.shape),
                                qsp_blk,
                            )
                        return out
                    if _QUERY_SP and out.shape[1] > packed_width:
                        compact_full = _get_compact_full(query.device, rows, packed_width)
                        torch.ops.rsi_ascendc.p2p_hccs_allgather_i32_as_i16_zigzag_out(
                            local_compact,
                            compact_full,
                            seg1_starts,
                            seg1_lens,
                            seg2_starts,
                            seg2_lens,
                        )
                        _COMPACT_TOPK_HANDOFF[out.data_ptr()] = ("full", rows, compact_full)
                        if not getattr(_rsi_indexer_select, "_logged_p2p_i16", False):
                            _rsi_indexer_select._logged_p2p_i16 = True  # type: ignore[attr-defined]
                            logger.info(
                                "[patch_rsi_qsa_sp] HIT 48-AIV 3-Link P2P HCCS i32->i16 CONTIGUOUS Zig-Zag AG+Scatter! shape=%s compact_full=%s (flat 1D path!)",
                                tuple(local_compact.shape),
                                tuple(compact_full.shape),
                            )
                        return out
                    if not getattr(_rsi_indexer_select, "_logged_p2p_i16", False):
                        _rsi_indexer_select._logged_p2p_i16 = True  # type: ignore[attr-defined]
                        logger.info(
                            "[patch_rsi_qsa_sp] HIT 48-AIV 3-Link P2P HCCS i32->i16 Zig-Zag AG+Scatter for Indexer-SP! shape=%s i16_bytes=%.2fMB outCols=%d",
                            tuple(local_compact.shape),
                            (local_compact.numel() * 2) / (1024.0 * 1024.0),
                            int(out.shape[1]),
                        )
                    torch.ops.rsi_ascendc.p2p_hccs_allgather_i32_as_i16_zigzag_out(
                        local_compact,
                        out[:rows],
                        seg1_starts,
                        seg1_lens,
                        seg2_starts,
                        seg2_lens,
                    )
                    return out

                use_p2p_idx = False
                if (
                    ws == 4
                    and os.environ.get("RSI_QSA_INDEXER_P2P_AG", "0") == "1"
                    and os.environ.get("RSI_P2P_HCCS", "0") == "1"
                    and local_compact.nbytes % 32 == 0
                    and local_compact.nbytes * 4 <= int(os.environ.get("RSI_P2P_HCCS_SLOT_MB", "40")) * 1024 * 1024
                    and hasattr(torch.ops, "rsi_ascendc")
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allgather_bytes")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        use_p2p_idx = True
                if use_p2p_idx:
                    if not getattr(_rsi_indexer_select, "_logged_p2p_ag", False):
                        _rsi_indexer_select._logged_p2p_ag = True  # type: ignore[attr-defined]
                        logger.info(
                            "[patch_rsi_qsa_sp] HIT 48-AIV 3-Link P2P HCCS p2p_hccs_allgather_bytes for Indexer-SP! shape=%s bytes=%.2fMB",
                            tuple(local_compact.shape),
                            local_compact.nbytes / (1024.0 * 1024.0),
                        )
                    gathered = torch.ops.rsi_ascendc.p2p_hccs_allgather_bytes(local_compact)
                else:
                    gathered = torch.empty((ws * max_chunk, packed_width), dtype=torch.int32, device=query.device)
                    dist.all_gather_into_tensor(gathered, local_compact, group=tp_grp.device_group)

                for r in range(ws):
                    rs1, re1 = seg[r], seg[r + 1]
                    rs2, re2 = seg[n_seg - 1 - r], seg[n_seg - r]
                    rl1, rl2 = re1 - rs1, re2 - rs2
                    base = r * max_chunk
                    if rl1 > 0:
                        out[rs1:re1, :packed_width].copy_(gathered[base : base + rl1])
                    if rl2 > 0:
                        out[rs2:re2, :packed_width].copy_(gathered[base + rl1 : base + rl1 + rl2])
                return out

            bounds = _equal_area_bounds(rows, ws)
            start = bounds[rank]
            end = bounds[rank + 1]
            local_rows = end - start
            max_chunk = max(bounds[i + 1] - bounds[i] for i in range(ws))

            if not logged_hit[0]:
                logged_hit[0] = True
                logger.info(
                    "[patch_rsi_qsa_sp] HIT %d-way Equal-Area QSA Indexer-SP! rows=%d rank=%d range=[%d:%d] (%d rows) bounds=%s packed_width=%d",
                    ws,
                    rows,
                    rank,
                    start,
                    end,
                    local_rows,
                    bounds,
                    packed_width,
                )

            # Build & cache lightweight per-rank metadata view across all 10 QSA layers in this step!
            # Use pure device full/zeros (ZERO blocking torch.tensor(..., device=dev) H2D sync!)
            cache_key = f"_rsi_idx_sp_meta_{rows}_{rank}"
            sub_meta = getattr(metadata, cache_key, None)
            if sub_meta is None:
                device = query.device
                sub_seq_lens = torch.full((1,), end, dtype=metadata.seq_lens.dtype, device=device)
                sub_q_start = torch.zeros((2,), dtype=metadata.query_start_loc.dtype, device=device)
                sub_q_start[1].fill_(local_rows)
                sub_tok2req = metadata.token_to_req[start:end]
                sub_lpos = metadata.logical_positions[start:end]
                sub_bt = metadata.block_table[:1]

                class _SubMeta:
                    pass

                sm = _SubMeta()
                sm.num_actual_tokens = local_rows
                sm.num_decodes = 0
                sm.num_prefills = 1
                sm.max_query_len = local_rows
                sm.max_seq_len = end
                sm.block_table = sub_bt
                sm.slot_mapping = metadata.slot_mapping[start:end]
                sm.token_to_req = sub_tok2req
                sm.logical_positions = sub_lpos
                sm.query_start_loc = sub_q_start
                sm.seq_lens = sub_seq_lens
                # Precompute lightning_v2 inputs + schedule ONCE per step (reused across all 10 QSA layers!)
                try:
                    from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import (
                        prepare_qsa_lightning_v2_inputs,
                    )
                    import cann_ops_transformer  # noqa: F401

                    q_dummy = query[start:end]
                    w, cu_q, cmp_len, res_len = prepare_qsa_lightning_v2_inputs(
                        q_dummy, sub_seq_lens, sub_q_start, self.compress_ratio
                    )
                    sm.qsa_num_live_tokens = local_rows
                    sm.qsa_score_weights = w
                    sm.qsa_cu_seqlens_q = cu_q
                    sm.qsa_compressed_lengths = cmp_len
                    sm.qsa_residual_lengths = res_len
                    sm.qsa_lightning_v2_metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                        q_dummy.shape[1],
                        1,
                        128,
                        self.token_topk // self.compress_ratio,
                        batch_size=1,
                        cu_seqlens_q=cu_q,
                        seqused_k=cmp_len,
                        cmp_residual_k=res_len,
                        layout_q="TND",
                        layout_k="PA_BBND",
                        mask_mode=3,
                        cmp_ratio=self.compress_ratio,
                    )
                except Exception:
                    pass
                setattr(metadata, cache_key, sm)
                sub_meta = sm

            # Compute local compact indices into padded [max_chunk, packed_width]
            local_compact = torch.full((max_chunk, packed_width), -1, dtype=torch.int32, device=query.device)
            if local_rows > 0:
                q_sub = query[start:end].contiguous()
                if out.shape[1] == packed_width:
                    qsa_select_paged_tokens_lightning_v2(
                        q_sub,
                        self.compressed_key_cache.kv_cache,
                        sub_meta,
                        self.token_topk,
                        self.compress_ratio,
                        local_compact[:local_rows],
                    )
                else:
                    local_out = torch.full((local_rows, out.shape[1]), -1, dtype=torch.int32, device=query.device)
                    qsa_select_paged_tokens_lightning_v2(
                        q_sub,
                        self.compressed_key_cache.kv_cache,
                        sub_meta,
                        self.token_topk,
                        self.compress_ratio,
                        local_out,
                    )
                    local_compact[:local_rows].copy_(local_out[:, :packed_width])

            # All-gather compact [max_chunk, 515] int32 indices across TP=4
            gathered = torch.empty((ws * max_chunk, packed_width), dtype=torch.int32, device=query.device)
            dist.all_gather_into_tensor(gathered, local_compact, group=tp_grp.device_group)

            # Unpack each rank's contiguous slice [bounds[r]:bounds[r+1]] into `out`
            for r in range(ws):
                rs, re = bounds[r], bounds[r + 1]
                rlen = re - rs
                if rlen > 0:
                    out[rs:re, :packed_width].copy_(gathered[r * max_chunk : r * max_chunk + rlen])
            return out

        _rsi_indexer_select._rsi_indexer_sp_wrapped = True  # type: ignore[attr-defined]
        _qsa_mod.AscendQSAIndexer._select = _rsi_indexer_select  # type: ignore[method-assign]
        logger.info("[patch_rsi_qsa_sp] Installed 4-way Equal-Area QSA Indexer-SP patch (min_rows=%d)", _MIN_ROWS)
    except Exception as e:
        logger.warning("[patch_rsi_qsa_sp] Failed to install Indexer-SP: %s", e)


def _install_query_sp() -> None:
    if not _QUERY_SP:
        return
    try:
        import vllm_ascend.models.qwen4_exp.qsa as _qsa_mod
        from vllm.config import get_current_vllm_config
        from vllm.distributed import get_tp_group
        from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
        from vllm_ascend.models.qwen4_exp.attention_dispatch import QSAUnionPreparedBatch
        from vllm_ascend.models.qwen4_exp.gbsa_union import (
            BLOCK_Y,
            GBSA_PAGE_SIZE,
            UNION_SIZE,
            build_qsa_union_inputs_from_compact,
            qsa_union_gbsa_attention,
        )

        orig_dispatch = _qsa_mod.AscendQSAImpl._dispatch_qsa
        if getattr(orig_dispatch, "_rsi_query_sp_wrapped", False):
            return

        logged_hit = [False]
        logged_skip = [False]
        pair_groups_cache: dict[int, Any] = {}

        def _get_pair_group(ws: int, rank: int):
            pg = pair_groups_cache.get(ws)
            if pg is not None:
                return pg
            # All ranks create pair subgroups in identical order: [0,1], [2,3], ...
            my_pg = None
            for base in range(0, ws, 2):
                grp = dist.new_group(ranks=[base, base + 1])
                if rank == base or rank == base + 1:
                    my_pg = grp
            pair_groups_cache[ws] = my_pg
            return my_pg

        def _use_int8_a2a(t: torch.Tensor) -> bool:
            return bool(
                _QUERY_SP_INT8
                and t.dtype == torch.bfloat16
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "dequant_per_row")
            )

        def _pair_all_to_all_launch(send_4d: torch.Tensor, pair_g: Any, async_op: bool = False):
            # send_4d: [2, chunk, heads, dim] BF16 -> uniform 2-rank all_to_all_single!
            if _use_int8_a2a(send_4d):
                import torch_npu

                orig_shape = send_4d.shape
                flat = send_4d.reshape(2 * orig_shape[1], orig_shape[2] * orig_shape[3]).contiguous()
                q, s = torch_npu.npu_dynamic_quant(flat)
                q_r = torch.empty_like(q)
                s_r = torch.empty_like(s)
                wq = dist.all_to_all_single(q_r, q, group=pair_g, async_op=async_op)
                ws_op = dist.all_to_all_single(s_r, s, group=pair_g, async_op=async_op)
                return ("int8", q_r, s_r, orig_shape, wq, ws_op)
            recv_4d = torch.empty_like(send_4d)
            w = dist.all_to_all_single(recv_4d, send_4d, group=pair_g, async_op=async_op)
            return ("bf16", recv_4d, None, send_4d.shape, w, None)

        def _pair_all_to_all_finish(handle) -> torch.Tensor:
            kind, buf1, buf2, orig_shape, w1, w2 = handle
            if w1 is not None:
                w1.wait()
            if w2 is not None:
                w2.wait()
            if kind == "int8":
                return torch.ops.rsi_ascendc.dequant_per_row(buf1, buf2).view(orig_shape)
            return buf1

        def _pair_all_to_all(send_4d: torch.Tensor, pair_g: Any) -> torch.Tensor:
            return _pair_all_to_all_finish(_pair_all_to_all_launch(send_4d, pair_g, async_op=False))

        def _rsi_dispatch_qsa(
            self: Any,
            layer: torch.nn.Module,
            query: torch.Tensor,
            kv_cache: Any,
            attn_metadata: Any,
            output: torch.Tensor,
            token_to_req: torch.Tensor,
            logical_positions: torch.Tensor,
            seq_lens: torch.Tensor,
        ) -> torch.Tensor:
            num_tokens = int(attn_metadata.num_actual_tokens)
            if (
                getattr(layer.indexer, "skip_topk", False)
                or getattr(attn_metadata, "pcp_full_graph", False)
                or not _is_single_req_fresh_prefill(num_tokens, attn_metadata, logical_positions)
            ):
                if num_tokens >= _MIN_ROWS and not logged_skip[0]:
                    logged_skip[0] = True
                    logger.info(
                        "[patch_rsi_qsa_sp] SKIP Query-SP: rows=%d skip_topk=%s pcp=%s dec=%s pre=%s max_q=%s max_s=%s",
                        num_tokens,
                        getattr(layer.indexer, "skip_topk", False),
                        getattr(attn_metadata, "pcp_full_graph", False),
                        getattr(attn_metadata, "num_decodes", None),
                        getattr(attn_metadata, "num_prefills", None),
                        getattr(attn_metadata, "max_query_len", None),
                        getattr(attn_metadata, "max_seq_len", None),
                    )
                return orig_dispatch(
                    self, layer, query, kv_cache, attn_metadata, output, token_to_req, logical_positions, seq_lens
                )

            tp_grp = get_tp_group()
            ws = tp_grp.world_size
            rank = tp_grp.rank_in_group
            total_kv_heads = int(getattr(layer, "total_num_kv_heads", 0) or 0)
            if total_kv_heads <= 0:
                try:
                    total_kv_heads = int(get_current_vllm_config().model_config.get_total_num_kv_heads())
                except Exception:
                    total_kv_heads = 0
            if ws <= 1 or total_kv_heads <= 0 or ws <= total_kv_heads or ws % total_kv_heads != 0:
                return orig_dispatch(
                    self, layer, query, kv_cache, attn_metadata, output, token_to_req, logical_positions, seq_lens
                )

            replicas = ws // total_kv_heads
            if replicas != 2:
                return orig_dispatch(
                    self, layer, query, kv_cache, attn_metadata, output, token_to_req, logical_positions, seq_lens
                )

            if output.shape[0] > num_tokens:
                output[num_tokens:].zero_()

            q_live = query[:num_tokens]  # [T, 4, 256]
            _, heads, dim = q_live.shape
            pair_g = _get_pair_group(ws, rank)
            sub_rank = rank % 2

            # Alternating B-row blocks (B=256, multiple of UNION_SIZE=8) guarantee exact 50/50 GBSA
            # workload balance across Rank 0 and Rank 1 regardless of prompt length or image placement!
            blk = _QUERY_SP_ALT_BLOCK
            use_alt = blk >= 8 and (blk % 8 == 0) and num_tokens >= 2 * blk

            if use_alt:
                n_pairs, pair_end, tail0, tail1, len0, len1 = _balanced_alt_split(num_tokens, blk)
                chunk = ((max(len0, len1) + 7) // 8) * 8
                local_rows = len0 if sub_rank == 0 else len1
            else:
                token_topk = int(getattr(layer.indexer, "token_topk", 2048))
                if num_tokens > token_topk:
                    split_pt = (num_tokens + token_topk // 2) // 2
                else:
                    split_pt = (num_tokens + 1) // 2
                len0 = split_pt
                len1 = num_tokens - split_pt
                chunk = ((max(len0, len1) + 7) // 8) * 8
                start = 0 if sub_rank == 0 else split_pt
                end = split_pt if sub_rank == 0 else num_tokens
                local_rows = end - start

            if not logged_hit[0]:
                logged_hit[0] = True
                logger.info(
                    "[patch_rsi_qsa_sp] HIT 2-Way Pair-Subgroup UNION GBSA Query-SP "
                    "(GQA %d->%d, int8=%d, alt_blk=%d, async_ovl=%d)! T=%d split=[%d,%d] chunk=%d rank=%d",
                    heads,
                    heads * 2,
                    int(_QUERY_SP_INT8),
                    blk if use_alt else 0,
                    int(_QUERY_SP_ASYNC_OVERLAP),
                    num_tokens,
                    len0,
                    len1,
                    chunk,
                    rank,
                )

            # 1. Exchange Q within pair subgroup {0,1}/{2,3}
            use_p2p_qsp = False
            if (
                use_alt
                and _QUERY_SP_INT8
                and ws == 4
                and q_live.dtype == torch.bfloat16
                and (heads * dim) % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_pair_qsp_pre")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_pair_qsp_post_out")
            ):
                try:
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    use_p2p_qsp = is_p2p_hccs_ready(ws)
                except Exception:
                    use_p2p_qsp = False

            if use_p2p_qsp:
                owned_q = torch.ops.rsi_ascendc.p2p_hccs_pair_qsp_pre(
                    q_live.reshape(num_tokens, heads * dim).contiguous(), blk
                ).view(local_rows, 2 * heads, dim)
                a2a_q_handle = None
            else:
                # Pack Q into uniform [2, chunk, 4, 256] and launch pair_a2a(Q) (ASYNC when overlap enabled!)
                send_q = torch.empty((2, chunk, heads, dim), dtype=q_live.dtype, device=q_live.device)
                if use_alt:
                    half_pairs = n_pairs * blk
                    send_q[:, :half_pairs].copy_(
                        q_live[:pair_end].view(n_pairs, 2, blk, heads, dim).transpose(0, 1).reshape(2, half_pairs, heads, dim)
                    )
                    if tail0 > 0:
                        send_q[0, half_pairs : len0].copy_(q_live[pair_end : pair_end + tail0])
                    if tail1 > 0:
                        send_q[1, half_pairs : len1].copy_(q_live[pair_end + tail0 : num_tokens])
                else:
                    send_q[0, :len0].copy_(q_live[:len0])
                    send_q[1, :len1].copy_(q_live[split_pt:num_tokens])

                a2a_q_handle = _pair_all_to_all_launch(send_q, pair_g, async_op=_QUERY_SP_ASYNC_OVERLAP)

            # 2. CONCURRENTLY prepare compact_sub + Union GBSA metadata WHILE pair_a2a(Q) is in flight!
            selected_indices = layer.topk_indices_buffer[:num_tokens]
            packed_width = layer.indexer.token_topk // layer.indexer.compress_ratio + layer.indexer.compress_ratio - 1
            handoff = _COMPACT_TOPK_HANDOFF.pop(layer.topk_indices_buffer.data_ptr(), None)
            if (
                handoff is not None
                and handoff[0] == "sub"
                and use_alt
                and handoff[1] == num_tokens
                and handoff[2] == blk
                and handoff[3].shape == (local_rows, packed_width)
            ):
                compact_sub = handoff[3]
            else:
                if handoff is not None and handoff[0] == "full" and handoff[1] == num_tokens and handoff[2].shape == (num_tokens, packed_width):
                    selected_compact = handoff[2]
                else:
                    selected_compact = selected_indices[:, :packed_width]
                if use_alt:
                    compact_sub = torch.empty((local_rows, packed_width), dtype=selected_compact.dtype, device=selected_compact.device)
                    half_pairs = n_pairs * blk
                    compact_sub[:half_pairs].copy_(
                        selected_compact[:pair_end].view(n_pairs, 2, blk, packed_width)[:, sub_rank].reshape(half_pairs, packed_width)
                    )
                    if sub_rank == 0 and tail0 > 0:
                        compact_sub[half_pairs:len0].copy_(selected_compact[pair_end : pair_end + tail0])
                    elif sub_rank == 1 and tail1 > 0:
                        compact_sub[half_pairs:len1].copy_(selected_compact[pair_end + tail0 : num_tokens])
                else:
                    compact_sub = selected_compact[start:end].contiguous()

            key_cache, value_cache = kv_cache
            key_cache = canonicalize_singleton_dim_strides(key_cache)
            value_cache = canonicalize_singleton_dim_strides(value_cache)

            # Cache Union GBSA metadata ONCE per step across all QSA layers (100% on-NPU, ZERO sync!)
            meta_key = f"_rsi_qsp_union_{num_tokens}_{sub_rank}_{blk if use_alt else 0}"
            sub_info = getattr(attn_metadata, meta_key, None)
            if sub_info is None:
                device = query.device
                sub_cu_q = torch.zeros((2,), dtype=torch.int64, device=device)
                sub_cu_q[1].fill_(local_rows)
                sub_seq_lens = torch.empty((1,), dtype=seq_lens.dtype, device=device)
                sub_seq_lens[0].fill_(num_tokens if use_alt else end)
                sub_bt = attn_metadata.block_table[:1]
                if use_alt:
                    base_starts = (torch.arange(n_pairs, dtype=torch.int32, device=device) * 2 + sub_rank) * blk
                    offsets = torch.arange(1, blk + 1, dtype=torch.int32, device=device)
                    vis_main = (base_starts.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
                    if sub_rank == 0 and tail0 > 0:
                        vis_tail = torch.arange(pair_end + 1, pair_end + tail0 + 1, dtype=torch.int32, device=device)
                        vis_lens = torch.cat((vis_main, vis_tail), dim=0)
                    elif sub_rank == 1 and tail1 > 0:
                        vis_tail = torch.arange(pair_end + tail0 + 1, num_tokens + 1, dtype=torch.int32, device=device)
                        vis_lens = torch.cat((vis_main, vis_tail), dim=0)
                    else:
                        vis_lens = vis_main
                    sub_t2r = token_to_req[:local_rows]
                    sub_lpos = vis_lens - 1
                else:
                    sub_t2r = token_to_req[start:end]
                    sub_lpos = logical_positions[start:end]
                    vis_lens = torch.arange(start + 1, end + 1, dtype=torch.int32, device=device)
                groups = (local_rows + 7) // 8
                g_idx = torch.arange(groups * 8, dtype=torch.int32, device=device)
                g_map = torch.where(g_idx < local_rows, g_idx, -1).view(groups, 8)
                sub_prepared = QSAUnionPreparedBatch(
                    visible_lengths=vis_lens,
                    cu_q=sub_cu_q,
                    seq_lens=sub_seq_lens,
                    block_table=sub_bt,
                    group_row_map=g_map,
                    max_query_length=local_rows,
                )
                sub_info = (sub_prepared, sub_bt, sub_t2r, sub_lpos, sub_seq_lens)
                setattr(attn_metadata, meta_key, sub_info)
            sub_prepared, sub_bt, sub_t2r, sub_lpos, sub_seq_lens = sub_info

            owned_out = torch.empty((local_rows, 2 * heads, dim), dtype=query.dtype, device=query.device)

            if not use_p2p_qsp and _QUERY_SP_ASYNC_OVERLAP:
                # Run QsaUnionInputs (593us) + GBSA metadata (123us) BEFORE waiting on pair_a2a(Q)!
                from vllm_ascend.ops import gbsa as union_ops

                union_inputs = build_qsa_union_inputs_from_compact(
                    compact_sub, sub_prepared.visible_lengths, sub_prepared.group_row_map
                )
                kv_heads = key_cache.shape[2]
                q_heads_ex = 2 * heads
                if kv_heads > 1:
                    union_inputs = tuple(t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs)
                union_idx, union_count, exact = union_inputs
                common_gbsa = dict(
                    cu_seqlens_q=sub_prepared.cu_q,
                    seqused_kv=sub_prepared.seq_lens,
                    layout_q="TND",
                    layout_kv="PA_BBND",
                    layout_sparse_pattern=4,
                    mask_mode=3,
                    quant_mode=0,
                    softmax_precision=0,
                    win_left=-1,
                    win_right=-1,
                    residual_block_mode=0,
                    is_consistent_topk=False,
                )
                gbsa_shape = [UNION_SIZE, BLOCK_Y]
                gbsa_meta = union_ops.generic_block_sparse_attention_metadata(
                    union_idx,
                    union_count,
                    q_heads_ex,
                    kv_heads,
                    dim,
                    gbsa_shape,
                    max_seqlen_q=sub_prepared.max_query_length,
                    max_seqlen_kv=sub_prepared.block_table.shape[1] * GBSA_PAGE_SIZE,
                    **common_gbsa,
                )
                # NOW wait for pair_a2a(Q) -> dequant -> permute -> GBSA!
                recv_q = _pair_all_to_all_finish(a2a_q_handle)
                owned_q = recv_q[:, :local_rows].permute(1, 0, 2, 3).contiguous().view(local_rows, q_heads_ex, dim)
                result_gbsa, _ = union_ops.generic_block_sparse_attention(
                    owned_q,
                    key_cache,
                    value_cache,
                    union_idx,
                    union_count,
                    gbsa_shape,
                    metadata=gbsa_meta,
                    block_table=sub_prepared.block_table.contiguous(),
                    attn_mask=exact,
                    softmax_scale=dim**-0.5,
                    return_softmax_lse=False,
                    out=owned_out,
                    **common_gbsa,
                )
                if result_gbsa is not owned_out:
                    owned_out.copy_(result_gbsa)
            else:
                if not use_p2p_qsp:
                    recv_q = _pair_all_to_all_finish(a2a_q_handle)
                    owned_q = recv_q[:, :local_rows].permute(1, 0, 2, 3).contiguous().view(local_rows, 2 * heads, dim)
                qsa_union_gbsa_attention(
                    owned_q,
                    key_cache,
                    value_cache,
                    compact_sub,
                    sub_bt,
                    sub_t2r,
                    sub_lpos,
                    sub_seq_lens,
                    owned_out,
                    request_index=0,
                    prepared=sub_prepared,
                )

            # 3. Swap outputs back within pair subgroup to each rank's original 4 Q heads across all T rows
            if use_p2p_qsp:
                out_2d = output[:num_tokens].reshape(num_tokens, heads * dim)
                if out_2d.is_contiguous():
                    torch.ops.rsi_ascendc.p2p_hccs_pair_qsp_post_out(
                        owned_out.reshape(local_rows, 2 * heads * dim).contiguous(), out_2d, blk
                    )
                else:
                    tmp_out = torch.empty((num_tokens, heads * dim), dtype=output.dtype, device=output.device)
                    torch.ops.rsi_ascendc.p2p_hccs_pair_qsp_post_out(
                        owned_out.reshape(local_rows, 2 * heads * dim).contiguous(), tmp_out, blk
                    )
                    output[:num_tokens].copy_(tmp_out.view(num_tokens, heads, dim))
                return output[:num_tokens]

            send_back = torch.empty((2, chunk, heads, dim), dtype=query.dtype, device=query.device)
            send_back[:, :local_rows].copy_(owned_out.view(local_rows, 2, heads, dim).permute(1, 0, 2, 3))
            restored = _pair_all_to_all(send_back, pair_g)  # [2, chunk, heads, dim]
            if use_alt:
                half_pairs = n_pairs * blk
                output[:pair_end].view(n_pairs, 2, blk, heads, dim).copy_(
                    restored[:, :half_pairs].view(2, n_pairs, blk, heads, dim).transpose(0, 1)
                )
                if tail0 > 0:
                    output[pair_end : pair_end + tail0].copy_(restored[0, half_pairs : len0])
                if tail1 > 0:
                    output[pair_end + tail0 : num_tokens].copy_(restored[1, half_pairs : len1])
            else:
                output[:len0].copy_(restored[0, :len0])
                output[split_pt:num_tokens].copy_(restored[1, :len1])
            return output[:num_tokens]

        _rsi_dispatch_qsa._rsi_query_sp_wrapped = True  # type: ignore[attr-defined]
        _qsa_mod.AscendQSAImpl._dispatch_qsa = _rsi_dispatch_qsa  # type: ignore[method-assign]
        logger.info("[patch_rsi_qsa_sp] Installed 2-way QSA Query-SP patch (min_rows=%d)", _MIN_ROWS)
    except Exception as e:
        logger.warning("[patch_rsi_qsa_sp] Failed to install Query-SP: %s", e)


def apply() -> None:
    global _PATCHED
    if _PATCHED or (not _QUERY_SP and not _INDEXER_SP):
        return
    _install_indexer_sp()
    _install_query_sp()
    _PATCHED = True


apply()
