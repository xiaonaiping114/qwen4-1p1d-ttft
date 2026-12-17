"""RSI Worker Patch: Pre-Forward IDLE Eliminator + Async ViT Pre-Launch + Replicated Embedding.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Eliminates the 47.8ms Pre-Layer-0 NPU IDLE + last 2 `hcom_allReduce` calls found in Exp 21 Rank 0 profiler:
  1. `RSI_PRE_FWD_UNION_NPU=1` (-7.6ms):
     Replaces `attention_dispatch.prepare_qsa_union_batches`'s 14k-element Python tuple loop +
     synchronous `torch.tensor(..., pin_memory=True)` (`aclrtMallocHost` sync!) with direct
     on-NPU `torch.arange` (single-req) or vectorized NumPy + reusable pinned staging (multi-req).
  2. `RSI_PRE_FWD_MM_NO_PIN_ALLOC=1` (-8.2ms):
     Avoids per-step synchronous `aclrtMallocHost` (`pin_memory=True`) inside
     `EncoderRunner.execute_mm_encoder -> group_and_batch_mm_kwargs`.
  3. `RSI_PRE_FWD_VIT_PRELAUNCH=1` (-20 to -30ms):
     Launches `ViT` (`execute_mm_encoder`) at the VERY START of `NPUModelRunner.execute_model()`
     (before `add_requests`, `apply_staged_writes`, `prepare_inputs`, `prepare_attn`,
     `LightningIndexerV2Metadata`) so the NPU immediately executes 40ms of ViT ACLGraph while
     CPU runs ~25-30ms of Python metadata prep completely concurrently!
  4. `RSI_REPLICATE_EMBED=1` (-4.35ms):
     Replicates `AscendVocabParallelEmbedding` weight table ONCE across TP ranks (shared across
     main model + MTP via weight `data_ptr`, +760MB HBM on P), replacing `2x 2.2ms` sharded
     Gather + `hcom_allReduce` with `2x 30us` local `F.embedding` (ZERO `hcom_allReduce` left!).

Env var master switch:
  - `RSI_PRE_FWD_OPT=1`
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_PRE_FWD_OPT", "0") == "1"
_UNION_NPU = os.environ.get("RSI_PRE_FWD_UNION_NPU", "1") == "1"
_MM_NO_PIN = os.environ.get("RSI_PRE_FWD_MM_NO_PIN_ALLOC", "1") == "1"
_VIT_PRELAUNCH = os.environ.get("RSI_PRE_FWD_VIT_PRELAUNCH", "1") == "1"
_REPLICATE_EMBED = os.environ.get("RSI_REPLICATE_EMBED", "1") == "1"
_PREL0_PROF = os.environ.get("RSI_PREL0_PROF", "0") == "1"
_PATCHED = False

# Reusable pre-allocated pinned staging buffers (ZERO per-step aclrtMallocHost sync!)
_PIN_I32_BUF: dict[int, torch.Tensor] = {}
_PIN_I64_BUF: dict[int, torch.Tensor] = {}


def _stage_i32_to_npu(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    n = int(arr.size)
    buf = _PIN_I32_BUF.get(0)
    if buf is None or buf.numel() < n:
        buf = torch.empty(max(n, 65536), dtype=torch.int32, pin_memory=True)
        _PIN_I32_BUF[0] = buf
    view = buf[:n].view(arr.shape)
    view.copy_(torch.from_numpy(arr))
    return view.to(device=device, non_blocking=True)


def _stage_i64_to_npu(vals: tuple[int, ...], device: torch.device) -> torch.Tensor:
    n = len(vals)
    buf = _PIN_I64_BUF.get(0)
    if buf is None or buf.numel() < n:
        buf = torch.empty(max(n, 1024), dtype=torch.int64, pin_memory=True)
        _PIN_I64_BUF[0] = buf
    arr = np.asarray(vals, dtype=np.int64)
    view = buf[:n]
    view.copy_(torch.from_numpy(arr))
    return view.to(device=device, non_blocking=True)


def _patch_qsa_union_batches() -> None:
    if not _UNION_NPU:
        return
    import vllm_ascend.models.qwen4_exp.attention_dispatch as _ad

    orig_fn = _ad.prepare_qsa_union_batches
    if getattr(orig_fn, "_rsi_union_npu_wrapped", False):
        return
    QSAUnionPreparedBatch = _ad.QSAUnionPreparedBatch
    logged = [False]

    def _rsi_prepare_qsa_union_batches(
        request_plan,
        visible_lengths: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
    ):
        dev = visible_lengths.device
        if dev.type != "npu":
            return orig_fn(request_plan, visible_lengths, seq_lens, block_table)

        prepared = []
        for batch in request_plan.union_batches:
            qstarts = batch.query_starts
            rows = batch.query_end - batch.query_start
            if len(qstarts) == 2 and qstarts[0] == 0:
                # Single-request fast path: 100% on-NPU (2us, ZERO Python loop, ZERO aclrtMallocHost!)
                r = int(qstarts[1])
                groups = (r + 7) // 8
                idx = torch.arange(groups * 8, dtype=torch.int32, device=dev)
                group_row_map = torch.where(idx < r, idx, -1).view(groups, 8)
            else:
                # Multi-request vectorized NumPy + reusable pinned staging (ZERO dynamic aclrtMallocHost!)
                chunks = []
                for start, end in zip(qstarts, qstarts[1:]):
                    length = end - start
                    g = (length + 7) // 8
                    a = np.arange(start, start + g * 8, dtype=np.int32)
                    a[length:] = -1
                    chunks.append(a.reshape(g, 8))
                mat = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                group_row_map = _stage_i32_to_npu(mat, dev)

            cu_q = _stage_i64_to_npu(qstarts, dev)
            request_indices = batch.request_indices
            first = request_indices[0]
            if request_indices == tuple(range(first, first + len(request_indices))):
                selected_lengths = seq_lens[first : first + len(request_indices)]
                selected_table = block_table[first : first + len(request_indices)]
            else:
                selected = _stage_i64_to_npu(request_indices, seq_lens.device)
                selected_lengths = seq_lens.index_select(0, selected)
                selected_table = block_table.index_select(0, selected)

            prepared.append(
                QSAUnionPreparedBatch(
                    visible_lengths=visible_lengths[batch.query_start : batch.query_end],
                    cu_q=cu_q,
                    seq_lens=selected_lengths,
                    block_table=selected_table,
                    group_row_map=group_row_map,
                    max_query_length=max(b - a for a, b in zip(qstarts, qstarts[1:])),
                )
            )
            if int(group_row_map.shape[0]) * 8 < rows:
                raise RuntimeError("Union group map does not cover every query row")

        if not logged[0] and prepared:
            logged[0] = True
            logger.info(
                "[patch_rsi_pre_forward_opt] HIT Zero-Sync On-NPU prepare_qsa_union_batches batches=%d",
                len(prepared),
            )
        return replace(request_plan, prepared_union_batches=tuple(prepared))

    _rsi_prepare_qsa_union_batches._rsi_union_npu_wrapped = True  # type: ignore[attr-defined]
    _ad.prepare_qsa_union_batches = _rsi_prepare_qsa_union_batches
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            if getattr(mod, "prepare_qsa_union_batches", None) is orig_fn:
                setattr(mod, "prepare_qsa_union_batches", _rsi_prepare_qsa_union_batches)
        except Exception:
            pass
    logger.info("[patch_rsi_pre_forward_opt] Installed Zero-Sync On-NPU prepare_qsa_union_batches")


def _patch_mm_encoder_no_pin() -> None:
    if not _MM_NO_PIN:
        return
    import vllm.v1.worker.gpu.mm.encoder_runner as _er

    # IMPORTANT: Do NOT overwrite EncoderRunner.execute_mm_encoder because
    # patch_mm_opt.phase2 already wraps it for parallel DP-selective /dev/shm loading!
    # Simply disabling _er.PIN_MEMORY avoids per-step dynamic aclrtMallocHost NPU syncs
    # while preserving phase2's sidecar loader 100% intact.
    if getattr(_er, "PIN_MEMORY", False):
        _er.PIN_MEMORY = False
        logger.info("[patch_rsi_pre_forward_opt] Set encoder_runner.PIN_MEMORY=False (preserves patch_mm_opt.phase2!)")


def _patch_vit_prelaunch() -> None:
    if not _VIT_PRELAUNCH:
        return
    import vllm_ascend.worker.v2.model_runner as _mr
    import vllm.v1.worker.gpu.model_states.interface as _msi

    MRCls = getattr(_mr, "NPUModelRunner", None)
    MSCls = getattr(_msi, "ModelState", None)
    if MRCls is None or MSCls is None:
        return
    if getattr(MRCls.execute_model, "_rsi_vit_prelaunch_wrapped", False):
        return

    orig_exec_model = MRCls.execute_model
    orig_exec_mm = MSCls.execute_mm_encoder
    logged_pre = [False]
    prof_shots = [0]

    def _rsi_ms_execute_mm_encoder(self, scheduled_encoder_inputs):
        # Fast-skip if all scheduled encoder inputs were already pre-launched and cached!
        if scheduled_encoder_inputs and self.encoder_cache is not None:
            enc_outs = self.encoder_cache.encoder_outputs
            mm_feats = self.encoder_cache.mm_features
            all_cached = True
            for req_id, input_ids in scheduled_encoder_inputs.items():
                feats = mm_feats.get(req_id)
                if feats is None:
                    all_cached = False
                    break
                for iid in input_ids:
                    if feats[iid].identifier not in enc_outs:
                        all_cached = False
                        break
                if not all_cached:
                    break
            if all_cached:
                return
        return orig_exec_mm(self, scheduled_encoder_inputs)

    def _rsi_execute_model(
        self,
        scheduler_output,
        intermediate_tensors=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ):
        import time as _t

        do_prof = (
            _PREL0_PROF
            and prof_shots[0] < 5
            and not dummy_run
            and not is_profile
            and int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0) >= 4096
        )
        t0 = _t.perf_counter() if do_prof else 0.0
        t_vit_end = t0
        if (
            not dummy_run
            and not is_profile
            and getattr(self, "encoder_cache", None) is not None
            and getattr(self, "model_state", None) is not None
            and getattr(scheduler_output, "total_num_scheduled_tokens", 0) > 0
            and getattr(scheduler_output, "scheduled_encoder_inputs", None)
        ):
            try:
                # 1. Pre-register new requests' mm_features & updates in encoder_cache (pure CPU dict, ~20us)
                for new_req_data in scheduler_output.scheduled_new_reqs:
                    self.encoder_cache.add_request(new_req_data.req_id, new_req_data.mm_features)
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
                # 2. Launch ViT IMMEDIATELY on NPU before 25-35ms of CPU add_requests/block_tables/prepare_attn!
                self.model_state.execute_mm_encoder(scheduler_output.scheduled_encoder_inputs)
                if not logged_pre[0]:
                    logged_pre[0] = True
                    logger.info(
                        "[patch_rsi_pre_forward_opt] HIT Async Pre-Launch ViT before metadata prep! reqs=%d",
                        len(scheduler_output.scheduled_encoder_inputs),
                    )
            except Exception as e:
                logger.warning("[patch_rsi_pre_forward_opt] ViT pre-launch fallback: %s", e)
        if do_prof:
            t_vit_end = _t.perf_counter()

        out = orig_exec_model(
            self,
            scheduler_output,
            intermediate_tensors=intermediate_tensors,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            is_profile=is_profile,
            context_len=context_len,
            valid_dummy_state_slots=valid_dummy_state_slots,
            randomize_inputs=randomize_inputs,
        )
        if do_prof:
            t_end = _t.perf_counter()
            prof_shots[0] += 1
            logger.info(
                "[RSI_PREL0_PROF] shot=%d pid=%d T=%d vit_launch_ms=%.2f exec_model_cpu_ms=%.2f total_cpu_ms=%.2f",
                prof_shots[0],
                os.getpid(),
                int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0),
                (t_vit_end - t0) * 1000.0,
                (t_end - t_vit_end) * 1000.0,
                (t_end - t0) * 1000.0,
            )
        return out

    _rsi_execute_model._rsi_vit_prelaunch_wrapped = True  # type: ignore[attr-defined]
    MSCls.execute_mm_encoder = _rsi_ms_execute_mm_encoder
    MRCls.execute_model = _rsi_execute_model
    logger.info("[patch_rsi_pre_forward_opt] Installed Async Pre-Launch ViT on NPUModelRunner.execute_model")


def _patch_replicated_embedding() -> None:
    if not _REPLICATE_EMBED:
        return
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding
    import vllm_ascend.worker.v2.model_runner as _mr

    orig_fwd = AscendVocabParallelEmbedding.forward
    if getattr(orig_fwd, "_rsi_rep_embed_wrapped", False):
        return

    # Pre-gather replicated embedding weights ONCE right after load_model() (100% outside torch.compile!)
    MRCls = getattr(_mr, "NPUModelRunner", None)
    if MRCls is not None and not getattr(MRCls.load_model, "_rsi_rep_embed_load_wrapped", False):
        orig_load = MRCls.load_model

        def _rsi_load_model(self, *args, **kwargs):
            ret = orig_load(self, *args, **kwargs)
            try:
                tp_group = get_tp_group()
                if tp_group.world_size > 1:
                    full_weight_cache: dict[tuple[int, int, int], torch.Tensor] = {}
                    count = 0
                    for root in (
                        getattr(self, "model", None),
                        getattr(self, "speculator", None),
                        getattr(getattr(self, "speculator", None), "model", None),
                    ):
                        if root is None or not hasattr(root, "modules"):
                            continue
                        for mod in root.modules():
                            if (
                                type(mod).__name__ == "AscendVocabParallelEmbedding"
                                and mod.tp_size > 1
                                and getattr(mod, "num_added_embeddings", 0) == 0
                                and mod.weight.dtype in (torch.bfloat16, torch.float16)
                                and mod.num_embeddings_padded <= 300000
                                and mod.embedding_dim <= 4096
                                and not getattr(mod, "quant_config", None)
                            ):
                                key = (
                                    int(mod.weight.data_ptr()),
                                    int(mod.weight.shape[0]),
                                    int(mod.weight.shape[1]),
                                )
                                full_w = full_weight_cache.get(key)
                                if full_w is None:
                                    shard = mod.weight.detach().contiguous()
                                    gathered = torch.empty(
                                        (mod.tp_size * shard.shape[0], shard.shape[1]),
                                        dtype=shard.dtype,
                                        device=shard.device,
                                    )
                                    dist.all_gather_into_tensor(gathered, shard, group=tp_group.device_group)
                                    full_w = gathered
                                    full_weight_cache[key] = full_w
                                mod._rsi_full_weight = full_w
                                count += 1
                    if count > 0:
                        logger.info(
                            "[patch_rsi_pre_forward_opt] HIT Replicated Embedding! modules=%d unique_tables=%d (ZERO hcom_allReduce!)",
                            count,
                            len(full_weight_cache),
                        )
            except Exception as e:
                logger.warning("[patch_rsi_pre_forward_opt] Replicated Embedding setup skipped: %s", e)
            return ret

        _rsi_load_model._rsi_rep_embed_load_wrapped = True  # type: ignore[attr-defined]
        MRCls.load_model = _rsi_load_model

    # Pure Dynamo-traceable forward (zero non-traceable calls!)
    def _rsi_embed_forward(self, input_: torch.Tensor) -> torch.Tensor:
        full_w = getattr(self, "_rsi_full_weight", None)
        if full_w is not None:
            return F.embedding(input_, full_w)
        return orig_fwd(self, input_)

    _rsi_embed_forward._rsi_rep_embed_wrapped = True  # type: ignore[attr-defined]
    AscendVocabParallelEmbedding.forward = _rsi_embed_forward
    logger.info("[patch_rsi_pre_forward_opt] Installed Replicated VocabParallelEmbedding (kills last 2 hcom_allReduce)")


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        _patch_qsa_union_batches()
        _patch_mm_encoder_no_pin()
        _patch_vit_prelaunch()
        _patch_replicated_embedding()
        _PATCHED = True
    except Exception as e:
        logger.warning("[patch_rsi_pre_forward_opt] Failed to install: %s", e)


apply()
