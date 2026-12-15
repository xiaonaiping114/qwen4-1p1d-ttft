"""RSI Iter 4 Worker Patch: Vocab-parallel local argmax for Qwen4 MTP draft steps.

Ported from `InferTurbo/mallm/ascend_vllm/patch/worker/patch_qwen3_mtp_local_argmax.py`
and adapted for `AscendQwen4ExpMTP` / `Qwen4ExpMTP` (strictly inside `vllm_ascend/patch/worker/`).

Env var: `RSI_MTP_LOCAL_ARGMAX=1`
"""
from __future__ import annotations

import logging
import os

import torch
from torch import nn

logger = logging.getLogger("patch_rsi_mtp_local_argmax")

_ENABLED = os.environ.get("RSI_MTP_LOCAL_ARGMAX", "0") == "1"
_PATCHED = False


def _qwen4_mtp_get_top_tokens(
    self: nn.Module,
    hidden_states: torch.Tensor,
    spec_step_idx: int = 0,
) -> torch.Tensor:
    del spec_step_idx
    return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return

    patched_classes: list[str] = []
    candidates = [
        ("vllm_ascend.models.qwen4_exp", "AscendQwen4ExpMTP"),
        ("vllm.models.qwen4_exp.amd.mtp", "Qwen4ExpMTP"),
        ("vllm.model_executor.models.qwen3_5_mtp", "Qwen3_5MTP"),
    ]
    for mod_name, cls_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            if not hasattr(cls, "get_top_tokens"):
                cls.get_top_tokens = _qwen4_mtp_get_top_tokens
                patched_classes.append(cls_name)
        except Exception:
            continue

    _PATCHED = True
    if patched_classes:
        logger.info("[patch_rsi_mtp_local_argmax] Enabled get_top_tokens on %s", patched_classes)
    else:
        logger.info("[patch_rsi_mtp_local_argmax] Target MTP classes already have get_top_tokens or unavailable")


apply()
