"""RSI Worker Patch: Kunpeng-920 NUMA-Local CPU Affinity Pinning (from DeepInfer bind.py).

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Pins each VLLMWorker process to 12 dedicated CPU cores on the exact NUMA node local to its
assigned Ascend 910B1 NPU (discovered from `npu-smi info -t topo` on B1):
  - NPU 0 -> CPUs 144-155   |   NPU 4 -> CPUs  96-107
  - NPU 1 -> CPUs   0-11    |   NPU 5 -> CPUs  48-59
  - NPU 2 -> CPUs 156-167   |   NPU 6 -> CPUs 108-119
  - NPU 3 -> CPUs  12-23    |   NPU 7 -> CPUs  60-71
Eliminates cross-NUMA PCIe/HBM/shm latency on 40M-row PLE table, ViT shm reads, and ACLGraph launch!

Env var:
  - `RSI_NUMA_BIND=1`
"""
from __future__ import annotations

import logging
import os

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_NUMA_BIND", "0") == "1"
_BOUND = False

# Avoid CPUs 0-3 (OS IRQs + Sidecar 0-1) and 144-145 (Sidecar) so Rank 1 never suffers +6ms Pre-L0 skew!
_B1_NPU_TO_CPUS: dict[int, list[int]] = {
    0: list(range(146, 156)),
    1: list(range(4, 14)),
    2: list(range(156, 168)),
    3: list(range(14, 24)),
    4: list(range(96, 108)),
    5: list(range(48, 60)),
    6: list(range(108, 120)),
    7: list(range(60, 72)),
}


def _bind_current_worker(local_rank: int) -> None:
    global _BOUND
    if _BOUND or not _ENABLED:
        return
    try:
        vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("ASCEND_VISIBLE_DEVICES") or "0,1,2,3"
        devs = [int(x.strip()) for x in vis.split(",") if x.strip().isdigit()]
        phys_npu = devs[local_rank] if 0 <= local_rank < len(devs) else local_rank
        cpus = _B1_NPU_TO_CPUS.get(phys_npu)
        if cpus:
            os.sched_setaffinity(0, set(cpus))
            _BOUND = True
            logger.info(
                "[patch_rsi_numa_bind] Pinned worker pid=%d local_rank=%d phys_npu=%d -> CPUs %d-%d",
                os.getpid(),
                local_rank,
                phys_npu,
                cpus[0],
                cpus[-1],
            )
    except Exception as e:
        logger.warning("[patch_rsi_numa_bind] Failed to bind affinity: %s", e)


def apply() -> None:
    if not _ENABLED:
        return
    try:
        import vllm_ascend.worker.worker as _worker_mod

        WorkerCls = getattr(_worker_mod, "NPUWorker", None)
        if WorkerCls is None or getattr(WorkerCls.init_device, "_rsi_numa_wrapped", False):
            return
        orig_init = WorkerCls.init_device

        def _rsi_init_device(self, *args, **kwargs):
            local_rank = getattr(self, "local_rank", 0)
            _bind_current_worker(int(local_rank))
            return orig_init(self, *args, **kwargs)

        _rsi_init_device._rsi_numa_wrapped = True  # type: ignore[attr-defined]
        WorkerCls.init_device = _rsi_init_device
    except Exception as e:
        logger.warning("[patch_rsi_numa_bind] Hook failed: %s", e)


apply()
