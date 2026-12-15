"""patch_mm_opt — Multi-process ZMQ Sidecar multimodal preprocessing optimization.

Migrated from InferTurbo/mallm (`ascend_vllm/patch/platform/patch_mm_opt`) and adapted
strictly inside `vllm_ascend/patch/platform/patch_mm_opt/` for B1 Qwen4 + vLLM v0.34.0
V2 ModelRunner (`EncoderRunner`) + `AscendQwen3_5VLProcessor` (zero edits to `vllm` source!).

Controlled via env vars:
  ENABLE_API_SERVER_MM_OPT=1
  VLLM_ASCEND_MM_SIDECAR_ENABLED=1
"""
from __future__ import annotations

import logging

from . import env_sidecar

logger = logging.getLogger("patch_mm_opt")


def apply() -> None:
    if not (env_sidecar._ENABLE_MM_OPT and env_sidecar._SIDECAR_ENABLED):
        return

    from . import perf, phase1

    perf.apply_perf_patches()
    phase1.apply_phase1_patch()
    logger.info(
        "[patch_mm_opt] Sidecar MM platform hooks active (mode=%s shm=%s workers=%d)",
        env_sidecar._V9_MODE,
        env_sidecar._HTTP_TEMP_DIR,
        env_sidecar._P6_NUM_PROCESSES,
    )


apply()
