"""RSI Worker Patch: 48-AIV 1-RTT P2P HCCS local argmax + MTP TLS marker for draft-only W8A8 lm_head."""
from __future__ import annotations
import functools, logging, os, threading
import torch
from torch import nn

logger = logging.getLogger("patch_rsi_mtp_local_argmax")
_ENABLED = os.environ.get("RSI_MTP_LOCAL_ARGMAX", "0") == "1"
_P2P_LOCAL_ARGMAX = os.environ.get("RSI_W7_P2P_LOCAL_ARGMAX", "1") == "1"
_PATCHED = False
_RSI_MTP_LM_TLS = threading.local()
_P2P_ARGMAX_LOGGED = False


def _qwen4_mtp_get_top_tokens(self: nn.Module, hidden_states: torch.Tensor, spec_step_idx: int = 0) -> torch.Tensor:
    del spec_step_idx
    _RSI_MTP_LM_TLS.in_mtp = True
    try:
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)
    finally:
        _RSI_MTP_LM_TLS.in_mtp = False


def _wrap_mtp_fn(orig_fn):
    @functools.wraps(orig_fn)
    def _wrapped(self, *args, **kwargs):
        _RSI_MTP_LM_TLS.in_mtp = True
        try:
            return orig_fn(self, *args, **kwargs)
        finally:
            _RSI_MTP_LM_TLS.in_mtp = False
    _wrapped._rsi_mtp_tls_wrapped = True
    return _wrapped


def _patch_logits_processor_p2p_argmax() -> bool:
    if not _P2P_LOCAL_ARGMAX:
        return False
    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        orig_get_top = getattr(LogitsProcessor, "get_top_tokens", None)
        if orig_get_top is None or getattr(orig_get_top, "_rsi_w7_p2p_wrapped", False):
            return False

        @functools.wraps(orig_get_top)
        def _fast_get_top_tokens(self, lm_head, hidden_states, embedding_bias=None):
            global _P2P_ARGMAX_LOGGED
            tp_size = int(getattr(lm_head, "tp_size", 1))
            if (
                tp_size == 4
                and getattr(self, "soft_cap", None) is None
                and float(getattr(self, "scale", 1.0)) == 1.0
                and hidden_states.device.type == "npu"
                and 0 < int(hidden_states.shape[0]) <= 256
                and hasattr(torch.ops, "rsi_ascendc")
                and hasattr(torch.ops.rsi_ascendc, "p2p_hccs_local_argmax_out")
            ):
                from vllm_ascend.patch.worker.patch_rsi_p2p_hccs import is_p2p_hccs_ready
                if is_p2p_hccs_ready(4):
                    logits = self._apply_head(lm_head, hidden_states, embedding_bias)
                    if not logits.is_contiguous():
                        logits = logits.contiguous()
                    if logits.ndim == 2 and logits.dtype in (torch.bfloat16, torch.float32):
                        si = lm_head.shard_indices
                        vocab_start = int(si.org_vocab_start_index)
                        valid_local = int(si.num_org_elements)
                        if 0 < valid_local <= int(logits.shape[1]):
                            out = torch.empty((logits.shape[0],), dtype=torch.int64, device=logits.device)
                            torch.ops.rsi_ascendc.p2p_hccs_local_argmax_out(
                                logits, out, vocab_start, valid_local
                            )
                            if not _P2P_ARGMAX_LOGGED:
                                _P2P_ARGMAX_LOGGED = True
                                logger.info(
                                    "[patch_rsi_mtp_local_argmax] HIT Wave 7.2 48-AIV 1-RTT P2P HCCS Local ArgMax! shape=%s start=%d valid=%d",
                                    tuple(logits.shape), vocab_start, valid_local,
                                )
                            return out
            return orig_get_top(self, lm_head, hidden_states, embedding_bias)

        _fast_get_top_tokens._rsi_w7_p2p_wrapped = True
        LogitsProcessor.get_top_tokens = _fast_get_top_tokens
        return True
    except Exception as exc:
        logger.warning("[patch_rsi_mtp_local_argmax] Failed to patch LogitsProcessor.get_top_tokens: %s", exc)
        return False


def apply() -> None:
    global _PATCHED
    _target_p2p = os.environ.get("RSI_W7_TARGET_P2P_GREEDY", "0") == "1"
    if _PATCHED or (not _ENABLED and not _target_p2p):
        return
    patched = []
    for mod_name, cls_name in (
        ("vllm_ascend.models.qwen4_exp", "AscendQwen4ExpMTP"),
        ("vllm.models.qwen4_exp.amd.mtp", "Qwen4ExpMTP"),
        ("vllm.model_executor.models.qwen3_5_mtp", "Qwen3_5MTP"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            if not hasattr(cls, "get_top_tokens"):
                cls.get_top_tokens = _qwen4_mtp_get_top_tokens
                patched.append(cls_name + ":added_get_top_tokens")
            elif not getattr(cls.get_top_tokens, "_rsi_mtp_tls_wrapped", False):
                cls.get_top_tokens = _wrap_mtp_fn(cls.get_top_tokens)
                patched.append(cls_name + ":wrapped_get_top_tokens")
            if hasattr(cls, "compute_logits") and not getattr(cls.compute_logits, "_rsi_mtp_tls_wrapped", False):
                cls.compute_logits = _wrap_mtp_fn(cls.compute_logits)
        except Exception:
            continue
    if _patch_logits_processor_p2p_argmax():
        patched.append("LogitsProcessor.get_top_tokens:P2P_HCCS_1RTT")
    _PATCHED = True
    logger.info("[patch_rsi_mtp_local_argmax] Armed MTP local argmax + TLS marker: %s", patched)


apply()
