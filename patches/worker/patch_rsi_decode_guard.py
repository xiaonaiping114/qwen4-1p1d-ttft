"""RSI Iter 4 Worker Patch: Steady-state ACLGraph decode skip_guard_eval_unsafe.

Adapted from `cannbot-knowledge/knowledge/model/inference/optimizations/rules/
aclgraph_decode_steady_state_skip_guard_reinplace.md`.

Env var: `RSI_DECODE_SKIP_GUARD=1`
Applies `torch.compiler.set_stance(skip_guard_eval_unsafe=True)` ONLY during steady-state
ACLGraph replay (never during warmup/capture), with automatic safe fallback if PyTorch
lacks `torch.compiler.set_stance`.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger("patch_rsi_decode_guard")

_ENABLED = os.environ.get("RSI_DECODE_SKIP_GUARD", "0") == "1"
_PATCHED = False


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return

    compiler = getattr(torch, "compiler", None)
    set_stance = getattr(compiler, "set_stance", None) if compiler is not None else None
    if set_stance is None:
        logger.info("[patch_rsi_decode_guard] torch.compiler.set_stance unavailable; skipping")
        _PATCHED = True
        return

    # Hook ACLGraph replay entrypoint if present in vllm_ascend.compilation
    targets = [
        ("vllm_ascend.compilation.acl_graph", "ACLGraphWrapper", "__call__"),
        ("vllm_ascend.worker.v2.aclgraph_manager", "AclGraphManager", "run"),
    ]
    patched = []
    for mod_name, cls_name, meth_name in targets:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None or not hasattr(cls, meth_name):
                continue
            orig_fn = getattr(cls, meth_name)
            if getattr(orig_fn, "_rsi_skip_guard_wrapped", False):
                continue

            def _make_wrapper(fn):
                def _wrapped(self, *args, **kwargs):
                    # Only skip guard eval once graphs are captured (steady-state replay)
                    is_capturing = getattr(self, "_is_capturing", False)
                    if is_capturing:
                        return fn(self, *args, **kwargs)
                    try:
                        with set_stance(skip_guard_eval_unsafe=True):
                            return fn(self, *args, **kwargs)
                    except TypeError:
                        # PyTorch variant where skip_guard_eval_unsafe kwarg is unsupported
                        return fn(self, *args, **kwargs)

                _wrapped._rsi_skip_guard_wrapped = True  # type: ignore[attr-defined]
                return _wrapped

            setattr(cls, meth_name, _make_wrapper(orig_fn))
            patched.append(f"{cls_name}.{meth_name}")
        except Exception:
            continue

    _PATCHED = True
    logger.info("[patch_rsi_decode_guard] Wrapped steady-state replay targets: %s", patched)


apply()
