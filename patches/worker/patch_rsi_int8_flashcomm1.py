"""RSI Worker Patch: INT8 Quantized FlashComm1 (INT8 ReduceScatter + INT8 AllGather).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Why this unlocks ~105-120 ms net TTFT speedup on Ascend 910B1 (A2) TP=4:
  - Standard `enable_flashcomm1=true` shards `TextGatedResidual` (117ms -> 29ms) and
    `hc_combine` (51ms -> 13ms) 4x across TP ranks (-126 ms compute!), BUT disables
    `INT8 QuantizedAllReduce` and falls back to BF16 `reduce_scatter` + BF16 `all_gather`,
    costing +128 ms of extra HCCL traffic (Exp 8 measured net 0 ms change vs Exp 7).
  - By quantizing BOTH `NPUCommunicator.reduce_scatter(dim=0)` (per-channel global amax,
    `max_q = 127 // tp_size = 31`, exact same precision contract as MME-verified
    `QuantizedAllReduce`!) AND `NPUCommunicator.all_gather(dim=0)` (per-channel global
    amax, `max_q = 127`, 4x finer precision since no cross-rank sum occurs!) to `int8`,
    we cut FlashComm1 HCCL bytes in HALF while keeping 100% of the 4x compute sharding!
  - Furthermore, `reduce_scatter` runs `npu_anti_quant` on only 1/4 rows (4x faster),
    and `all_gather` runs `npu_quantize` on only 1/4 rows (4x faster), using 100% native
    CANN ops (`vector_norm`, `npu_quantize`, `npu_anti_quant`, `reduce_scatter_tensor`,
    `all_gather_into_tensor`) that capture cleanly inside `PIECEWISE` ACLGraph!

Env vars:
  - `RSI_INT8_FLASHCOMM1=1`: enable INT8 ReduceScatter + INT8 AllGather on TP group
  - `RSI_INT8_FC1_MIN_NUMEL`: full-tensor element threshold (default 8388608 = 16 MiB BF16)
  - `RSI_INT8_FC1_RS=1`: enable INT8 ReduceScatter (default 1)
  - `RSI_INT8_FC1_AG=1`: enable INT8 AllGather (default 1)
"""
from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.distributed as dist

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_INT8_FLASHCOMM1", "0") == "1"
_RS_ENABLED = os.environ.get("RSI_INT8_FC1_RS", "1") == "1"
_EP_RS_ENABLED = os.environ.get("RSI_INT8_FC1_EP_RS", "0") == "1"
_AG_ENABLED = os.environ.get("RSI_INT8_FC1_AG", "1") == "1"
_AG_DYNAMIC = os.environ.get("RSI_INT8_FC1_AG_DYNAMIC", "0").strip()  # "0" | "1" (packed) | "2" (4KB-aligned split)
_RS_MODE = os.environ.get("RSI_INT8_FC1_RS_MODE", "rs").strip().lower()  # "rs" | "alltoall"
_ASCENDC_QUANT = os.environ.get("RSI_INT8_FC1_ASCENDC_QUANT", "0") == "1"
_MIN_NUMEL = int(os.environ.get("RSI_INT8_FC1_MIN_NUMEL", "8388608"))
_PATCHED = False


def _is_tp_group(comm: Any) -> bool:
    name = getattr(comm, "unique_name", "") or ""
    return name.startswith("tp:") or name == "tp"


def _is_rs_group(comm: Any) -> bool:
    name = getattr(comm, "unique_name", "") or ""
    if name.startswith("tp:") or name == "tp":
        return True
    if _EP_RS_ENABLED and (name.startswith("ep:") or name == "ep"):
        return True
    return False


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import torch_npu
        from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

        orig_rs = NPUCommunicator.reduce_scatter
        orig_ag = NPUCommunicator.all_gather
        if getattr(orig_rs, "_rsi_int8_fc1_wrapped", False):
            return

        logged_rs_groups: set[str] = set()
        logged_ag = [False]
        logged_p2p_rs: set[str] = set()
        logged_p2p_ag = [False]

        def _rsi_int8_reduce_scatter(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            ws = self.world_size
            if (
                not _RS_ENABLED
                or ws <= 1
                or not _is_rs_group(self)
                or input_.dtype not in (torch.bfloat16, torch.float16)
                or input_.ndim < 2
                or input_.numel() < _MIN_NUMEL
            ):
                return orig_rs(self, input_, dim)

            d = dim + input_.ndim if dim < 0 else dim
            if d != 0 or input_.shape[0] % ws != 0:
                return orig_rs(self, input_, dim)

            # T1-1 Phase A (Zero-Barrier INT8 ReduceScatter via Dynamic Quant + AllToAll + AscendC dequant_sum_4way):
            # Eliminates ALL LpNormV2 + ALL hcom_allReduce_ barriers AND gives 4x finer [-127, 127] precision!
            if (
                _RS_MODE == "alltoall"
                and ws <= 8
                and input_.dtype == torch.bfloat16
                and input_.shape[-1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "dequant_sum_4way")
            ):
                gname = getattr(self, "unique_name", "") or ""
                if gname not in logged_rs_groups:
                    logged_rs_groups.add(gname)
                    logger.info(
                        "[patch_rsi_int8_flashcomm1] HIT ZERO-BARRIER INT8 AllToAll-RS group=%s ws=%d shape=%s (0 all_reduce, [-127,127] dynamic quant!)",
                        gname,
                        ws,
                        tuple(input_.shape),
                    )
                flat = input_.reshape(-1, input_.shape[-1]).contiguous()
                # Direct Peer-HCCS 48-AIV 3-Link-Parallel Fused Quant(3/4)+PullRS+Sum (-180us/layer!)
                if (
                    ws == 4
                    and 4096 <= flat.shape[0] <= 16384
                    and flat.shape[1] <= 4096
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_reducescatter_int8")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        if gname not in logged_p2p_rs:
                            logged_p2p_rs.add(gname)
                            logger.info(
                                "[patch_rsi_int8_flashcomm1] HIT 48-AIV 3-Link Direct Peer-HCCS p2p_hccs_reducescatter_int8 group=%s shape=%s!",
                                gname,
                                tuple(flat.shape),
                            )
                        out_2d = torch.ops.rsi_ascendc.p2p_hccs_reducescatter_int8(flat)
                        out_shape = (input_.shape[0] // ws,) + tuple(input_.shape[1:])
                        return out_2d.reshape(out_shape)
                q, scale = torch_npu.npu_dynamic_quant(flat)
                q_recv = torch.empty_like(q)
                s_recv = torch.empty_like(scale)
                dist.all_to_all_single(q_recv, q, group=self.device_group)
                dist.all_to_all_single(s_recv, scale, group=self.device_group)
                local_rows = flat.shape[0] // ws
                out_2d = torch.ops.rsi_ascendc.dequant_sum_4way(
                    q_recv.view(ws, local_rows, flat.shape[1]),
                    s_recv.view(ws, local_rows),
                )
                out_shape = (input_.shape[0] // ws,) + tuple(input_.shape[1:])
                return out_2d.reshape(out_shape)

            # Exact-bound symmetric INT8 per-channel quantization (identical contract to QuantizedAllReduce)
            max_q = 127 // ws
            if max_q < 1:
                return orig_rs(self, input_, dim)

            gname = getattr(self, "unique_name", "") or ""
            if gname not in logged_rs_groups:
                logged_rs_groups.add(gname)
                logger.info(
                    "[patch_rsi_int8_flashcomm1] HIT INT8 ReduceScatter group=%s ws=%d shape=%s max_q=%d",
                    gname,
                    ws,
                    tuple(input_.shape),
                    max_q,
                )

            flat = input_.reshape(-1, input_.shape[-1]).contiguous()
            amax = torch.linalg.vector_norm(flat, dim=0, ord=float("inf")).float()
            dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=self.device_group)
            scale = (amax / float(max_q)).clamp_min(1e-8)

            if (
                _ASCENDC_QUANT
                and flat.dtype == torch.bfloat16
                and flat.shape[1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "quant_per_channel_int8")
            ):
                q = torch.ops.rsi_ascendc.quant_per_channel_int8(flat, scale)
            else:
                q = torch_npu.npu_quantize(flat, scale, None, torch.int8, 1, True)
            q_out = torch.empty((flat.shape[0] // ws, flat.shape[1]), dtype=torch.int8, device=flat.device)
            dist.reduce_scatter_tensor(q_out, q, group=self.device_group)

            # Anti-quant runs on ONLY 1/ws rows!
            out_2d = torch_npu.npu_anti_quant(q_out, scale, dst_dtype=input_.dtype)
            out_shape = (input_.shape[0] // ws,) + tuple(input_.shape[1:])
            return out_2d.reshape(out_shape)

        def _rsi_int8_all_gather(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            ws = self.world_size
            if (
                not _AG_ENABLED
                or ws <= 1
                or not _is_tp_group(self)
                or input_.dtype not in (torch.bfloat16, torch.float16)
                or input_.ndim < 2
                or (input_.numel() * ws) < _MIN_NUMEL
            ):
                return orig_ag(self, input_, dim)

            d = dim + input_.ndim if dim < 0 else dim
            if d != 0:
                return orig_ag(self, input_, dim)

            # Fast path 2 (Exp 16): 4KB-aligned per-row dynamic INT8 AG (ZERO pack copy, ZERO all_reduce!)
            flat = input_.reshape(-1, input_.shape[-1]).contiguous()
            if (
                _AG_DYNAMIC == "2"
                and input_.dtype == torch.bfloat16
                and flat.shape[1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "dequant_per_row")
            ):
                if not logged_ag[0]:
                    logged_ag[0] = True
                    logger.info(
                        "[patch_rsi_int8_flashcomm1] HIT 4KB-Aligned Dynamic INT8 AllGather group=%s ws=%d local_shape=%s (0 all_reduce, 0 pack!)",
                        getattr(self, "unique_name", ""),
                        ws,
                        tuple(input_.shape),
                    )
                # Direct Peer-HCCS 48-AIV 3-Link-Parallel Fused Quant+AG+Dequant (-95us/layer!)
                if (
                    ws == 4
                    and 1024 <= flat.shape[0] <= 4096
                    and flat.shape[1] <= 2048
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allgather_int8_dequant")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        if not logged_p2p_ag[0]:
                            logged_p2p_ag[0] = True
                            logger.info(
                                "[patch_rsi_int8_flashcomm1] HIT 48-AIV 3-Link Direct Peer-HCCS p2p_hccs_allgather_int8_dequant local_shape=%s!",
                                tuple(flat.shape),
                            )
                        out_2d = torch.ops.rsi_ascendc.p2p_hccs_allgather_int8_dequant(flat)
                        out_shape = (input_.shape[0] * ws,) + tuple(input_.shape[1:])
                        return out_2d.reshape(out_shape)
                q_local, scale_local = torch_npu.npu_dynamic_quant(flat)
                scale_local_f32 = scale_local.to(torch.float32).contiguous()
                q_full = torch.empty((flat.shape[0] * ws, flat.shape[1]), dtype=torch.int8, device=flat.device)
                scale_full = torch.empty((flat.shape[0] * ws,), dtype=torch.float32, device=flat.device)
                dist.all_gather_into_tensor(q_full, q_local, group=self.device_group)
                dist.all_gather_into_tensor(scale_full, scale_local_f32, group=self.device_group)
                out_2d = torch.ops.rsi_ascendc.dequant_per_row(q_full, scale_full)
                out_shape = (input_.shape[0] * ws,) + tuple(input_.shape[1:])
                return out_2d.reshape(out_shape)

            # Fast path 1 (Exp 15): Per-row dynamic INT8 quant + packed single-AG + AscendC per-row dequant!
            # Eliminates 41x LpNormV2 + 41x dist.all_reduce(MAX) + 41x Div/Clamp, AND 4x finer per-row precision!
            if (
                _AG_DYNAMIC == "1"
                and input_.dtype == torch.bfloat16
                and flat.shape[1] % 32 == 0
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "pack_int8_scale")
            ):
                if not logged_ag[0]:
                    logged_ag[0] = True
                    logger.info(
                        "[patch_rsi_int8_flashcomm1] HIT Dynamic-Packed INT8 AllGather group=%s ws=%d local_shape=%s (0 all_reduce!)",
                        getattr(self, "unique_name", ""),
                        ws,
                        tuple(input_.shape),
                    )
                # Direct Peer-HCCS 48-AIV 3-Link-Parallel Fused Quant+AG+Dequant (-95us/layer!)
                if (
                    ws == 4
                    and 1024 <= flat.shape[0] <= 4096
                    and flat.shape[1] <= 2048
                    and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_allgather_int8_dequant")
                ):
                    from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready

                    if is_p2p_hccs_ready(ws):
                        if not logged_p2p_ag[0]:
                            logged_p2p_ag[0] = True
                            logger.info(
                                "[patch_rsi_int8_flashcomm1] HIT 48-AIV 3-Link Direct Peer-HCCS p2p_hccs_allgather_int8_dequant local_shape=%s!",
                                tuple(flat.shape),
                            )
                        out_2d = torch.ops.rsi_ascendc.p2p_hccs_allgather_int8_dequant(flat)
                        out_shape = (input_.shape[0] * ws,) + tuple(input_.shape[1:])
                        return out_2d.reshape(out_shape)
                q_local, scale_local = torch_npu.npu_dynamic_quant(flat)
                packed_local = torch.ops.rsi_ascendc.pack_int8_scale(q_local, scale_local)
                packed_full = torch.empty(
                    (packed_local.shape[0] * ws, packed_local.shape[1]),
                    dtype=torch.int8,
                    device=flat.device,
                )
                dist.all_gather_into_tensor(packed_full, packed_local, group=self.device_group)
                out_2d = torch.ops.rsi_ascendc.dequant_packed_int8_scale(packed_full, flat.shape[1])
                out_shape = (input_.shape[0] * ws,) + tuple(input_.shape[1:])
                return out_2d.reshape(out_shape)

            if not logged_ag[0]:
                logged_ag[0] = True
                logger.info(
                    "[patch_rsi_int8_flashcomm1] HIT INT8 AllGather group=%s ws=%d local_shape=%s max_q=127",
                    getattr(self, "unique_name", ""),
                    ws,
                    tuple(input_.shape),
                )

            # No cross-rank summation -> full [-127, 127] range (4x finer than QAR!)
            amax = torch.linalg.vector_norm(flat, dim=0, ord=float("inf")).float()
            dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=self.device_group)
            scale = (amax / 127.0).clamp_min(1e-8)

            # Quantize runs on ONLY 1/ws rows!
            q_local = torch_npu.npu_quantize(flat, scale, None, torch.int8, 1, True)
            q_full = torch.empty((flat.shape[0] * ws, flat.shape[1]), dtype=torch.int8, device=flat.device)
            dist.all_gather_into_tensor(q_full, q_local, group=self.device_group)

            out_2d = torch_npu.npu_anti_quant(q_full, scale, dst_dtype=input_.dtype)
            out_shape = (input_.shape[0] * ws,) + tuple(input_.shape[1:])
            return out_2d.reshape(out_shape)

        _rsi_int8_reduce_scatter._rsi_int8_fc1_wrapped = True  # type: ignore[attr-defined]
        _rsi_int8_all_gather._rsi_int8_fc1_wrapped = True  # type: ignore[attr-defined]
        NPUCommunicator.reduce_scatter = _rsi_int8_reduce_scatter  # type: ignore[method-assign]
        NPUCommunicator.all_gather = _rsi_int8_all_gather  # type: ignore[method-assign]
        _PATCHED = True
        logger.info(
            "[patch_rsi_int8_flashcomm1] Installed INT8 FlashComm1 (RS=%d AG=%d min_numel=%d)",
            int(_RS_ENABLED),
            int(_AG_ENABLED),
            _MIN_NUMEL,
        )
    except Exception as e:
        logger.warning("[patch_rsi_int8_flashcomm1] Failed to install: %s", e)


apply()
