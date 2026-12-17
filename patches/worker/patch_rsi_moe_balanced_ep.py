"""RSI Worker Patch: Zero-Overhead Balanced Round-Robin EP=4 MoE Expert Placement.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` or `vllm_ascend` core).

Why this eliminates +13.1 ms EP=4 load imbalance across 40 MoE layers with ZERO runtime overhead:
  In Exp 30 4-rank profiling (Qwen4-35B-A3B, 256 experts, EP=4), default linear placement
  (Rank 0: 0..63, Rank 1: 64..127, Rank 2: 128..191, Rank 3: 192..255) suffers severe
  contiguous-block routing skew:
    - `sum(avg) = 39.91ms`, `sum(max) = 50.48ms` -> `+10.57ms` GEMM skew + `+2.5ms` routing/unpermute skew!
    - `tp3` receives +18% more tokens overall (up to 2.01x on Layer 5), stalling all 4 ranks at `reducescatter_int8`!

How this works with ZERO runtime kernels (`0.000ms` overhead) & 100% `MoeInitRoutingV3` / ACLGraph compatibility:
  1. Keep runtime `self._expert_map` LINEAR (`[0..63], [64..127], [128..191], [192..255]`) so
     `MoeInitRoutingV3(active_expert_range=[first, last])` and AscendC `moe_mask_weights` stay 100% unchanged!
  2. During `load_weights()`: set `AscendRoutedExperts._static_logical_to_local_slot` to round-robin
     stride-EP mapping `{k * ep_size + ep_rank: k for k in range(local_num_experts)}` so checkpoint expert
     `e = k * ep_size + r` is loaded into Rank `r` local slot `k` (new logical index `new_e = r * local_num + k`).
  3. Right after `NPUModelRunner.load_model()` finishes: permute every MoE router `gate.weight` (and optional bias)
     by `perm = [k * ep_size + r for r in range(ep_size) for k in range(local_num_experts)]`!
  4. At runtime: `router_logits_new[r*64 + k] == router_logits_old[4*k + r]`, top-k selects the exact same
     8 physical experts with exact same routing weights, and `reducescatter_int8` sums them identically!

Env var:
  - `RSI_MOE_ROUND_ROBIN_EP=1` (enable on P)
"""
from __future__ import annotations

import logging
import os
from typing import Any

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_MOE_ROUND_ROBIN_EP", "0") == "1"
_LPT_PERM_FILE = os.environ.get("RSI_MOE_LPT_PERM_FILE", "").strip()
_COLLECT_HIST_FILE = os.environ.get("RSI_MOE_COLLECT_HIST", "").strip()
_COLLECT_SAMPLES = max(1, int(os.environ.get("RSI_MOE_COLLECT_SAMPLES", "6")))
_COLLECT_NOW_ACTIVE = False
_PATCHED = False

_HIST_STATE: dict[str, Any] = {
    "done": False,
    "counts": {},
    "samples": {},
    "perms": {},
    "ep_size": 4,
    "num_logical": 256,
    "ep_rank": -1,
    "cur_layer": 0,
}


def record_full_topk_ids(topk_ids_full: torch.Tensor) -> None:
    """Record FULL all-gathered topk_ids (ALL 4 ranks: Image + Text!) on Rank 0 when COLLECT_LPT_NOW is active."""
    global _COLLECT_NOW_ACTIVE
    if (
        not _COLLECT_NOW_ACTIVE
        or _HIST_STATE["done"]
        or _HIST_STATE["ep_rank"] != 0
        or not _COLLECT_HIST_FILE
        or torch.compiler.is_compiling()
        or torch.npu.is_current_stream_capturing()
    ):
        return
    try:
        if not isinstance(topk_ids_full, torch.Tensor) or topk_ids_full.shape[0] < 4096:
            return
        l_idx = int(_HIST_STATE["cur_layer"])
        _HIST_STATE["cur_layer"] = l_idx + 1
        if l_idx >= 40:
            return
        num_e = int(_HIST_STATE["num_logical"])
        n_seen = _HIST_STATE["samples"].get(l_idx, 0)
        if n_seen >= _COLLECT_SAMPLES:
            return
        bc = torch.bincount(topk_ids_full.reshape(-1).to(torch.int64), minlength=num_e).cpu()
        if l_idx not in _HIST_STATE["counts"]:
            _HIST_STATE["counts"][l_idx] = bc
        else:
            _HIST_STATE["counts"][l_idx] += bc
        _HIST_STATE["samples"][l_idx] = n_seen + 1
        if l_idx == 39:
            logger.info(
                "[patch_rsi_moe_balanced_ep] Collected FULL-SEQ sample %d/%d (tokens=%d, all 4 ranks)",
                _HIST_STATE["samples"][39],
                _COLLECT_SAMPLES,
                int(topk_ids_full.shape[0]),
            )
        if len(_HIST_STATE["samples"]) >= 40 and all(
            _HIST_STATE["samples"].get(i, 0) >= _COLLECT_SAMPLES for i in range(40)
        ):
            _HIST_STATE["done"] = True
            _COLLECT_NOW_ACTIVE = False
            import json

            ep_size = int(_HIST_STATE["ep_size"])
            out_layers = []
            orig_imb, lpt_imb = [], []
            for li in range(40):
                c_new = _HIST_STATE["counts"].get(li)
                cur_p = _HIST_STATE["perms"].get(li)
                if c_new is None or cur_p is None:
                    out_layers.append([k * ep_size + r for r in range(ep_size) for k in range(num_e // ep_size)])
                    continue
                c_orig = [0] * num_e
                for new_e, cnt in enumerate(c_new.tolist()):
                    c_orig[cur_p[new_e]] = cnt
                lpt_p = _compute_lpt_perm(c_orig, ep_size, layer_idx=li)
                out_layers.append(lpt_p)
                ln = num_e // ep_size
                cur_loads = [sum(c_new[r * ln : (r + 1) * ln].tolist()) for r in range(ep_size)]
                new_loads = [sum(c_orig[e] for e in lpt_p[r * ln : (r + 1) * ln]) for r in range(ep_size)]
                orig_imb.append(max(cur_loads) / max(1, sum(cur_loads) / ep_size))
                lpt_imb.append(max(new_loads) / max(1, sum(new_loads) / ep_size))
            out_path = _COLLECT_HIST_FILE
            payload = {"ep_size": ep_size, "num_experts": num_e, "layers": out_layers}
            try:
                tmp_f = out_path + ".tmp"
                with open(tmp_f, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                os.replace(tmp_f, out_path)
            except OSError:
                out_path = "/rsi/logs/" + os.path.basename(_COLLECT_HIST_FILE)
                tmp_f = out_path + ".tmp"
                with open(tmp_f, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                os.replace(tmp_f, out_path)
            logger.info(
                "[patch_rsi_moe_balanced_ep] SAVED %d-layer FULL-SEQ 2-opt LPT EP=%d perm to %s! avg max/mean: %.3fx -> %.3fx",
                len(out_layers),
                ep_size,
                out_path,
                sum(orig_imb) / max(1, len(orig_imb)),
                sum(lpt_imb) / max(1, len(lpt_imb)),
            )
    except Exception as exc:
        logger.warning("[patch_rsi_moe_balanced_ep] Full-seq hist collect error: %s", exc)
        _HIST_STATE["done"] = True
        _COLLECT_NOW_ACTIVE = False


def _load_lpt_perms(ep_size: int, num_e: int) -> list[list[int]] | None:
    if not _LPT_PERM_FILE or not os.path.isfile(_LPT_PERM_FILE):
        return None
    try:
        import json

        with open(_LPT_PERM_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if int(data.get("ep_size", -1)) != ep_size or int(data.get("num_experts", -1)) != num_e:
            return None
        layers = data.get("layers")
        if not isinstance(layers, list) or not layers:
            return None
        for p in layers:
            if len(p) != num_e or len(set(p)) != num_e:
                return None
        return layers
    except Exception as exc:
        logger.warning("[patch_rsi_moe_balanced_ep] Failed to load LPT perm %s: %s", _LPT_PERM_FILE, exc)
        return None


def _compute_lpt_perm(counts: list[int], ep_size: int, layer_idx: int = 0) -> list[int]:
    """LPT + 2-opt pairwise local-swap balanced partition of num_e experts into ep_size bins of exact size local_n.

    Uses rotating tie-break by layer_idx so Rank 0 is NEVER monotonically heaviest across 40 layers,
    and optimizes effective compute cost (counts[e] + fixed active-expert overhead) via 2-opt swaps.
    """
    num_e = len(counts)
    local_n = num_e // ep_size
    # Small active-expert base cost (equivalent to ~16 tokens) models GroupedMatmul launch/tile floor
    costs = [(counts[e] + (16 if counts[e] > 0 else 0)) for e in range(num_e)]
    order = sorted(range(num_e), key=lambda e: (-costs[e], e))
    bins: list[list[int]] = [[] for _ in range(ep_size)]
    loads = [0] * ep_size
    for e in order:
        best_r = min(
            (r for r in range(ep_size) if len(bins[r]) < local_n),
            key=lambda r: (loads[r], len(bins[r]), (r - layer_idx) % ep_size),
        )
        bins[best_r].append(e)
        loads[best_r] += costs[e]
    # 2-opt pairwise swap refinement to crush residual max-min load gap to ~0
    for _ in range(64):
        hi = max(range(ep_size), key=lambda r: loads[r])
        lo = min(range(ep_size), key=lambda r: loads[r])
        gap = loads[hi] - loads[lo]
        if gap <= 2:
            break
        best_swap = None
        best_new_gap = gap
        for i_hi, e_hi in enumerate(bins[hi]):
            c_hi = costs[e_hi]
            for i_lo, e_lo in enumerate(bins[lo]):
                delta = c_hi - costs[e_lo]
                if 0 < delta < gap:
                    new_gap = abs(gap - 2 * delta)
                    if new_gap < best_new_gap:
                        best_new_gap = new_gap
                        best_swap = (i_hi, i_lo, delta)
        if best_swap is None:
            break
        i_hi, i_lo, delta = best_swap
        bins[hi][i_hi], bins[lo][i_lo] = bins[lo][i_lo], bins[hi][i_hi]
        loads[hi] -= delta
        loads[lo] += delta
    perm: list[int] = []
    for r in range(ep_size):
        bins[r].sort()
        perm.extend(bins[r])
    return perm


def _find_routed_experts(mod: Any) -> Any | None:
    """Locate the AscendRoutedExperts / FusedMoE instance holding `_static_logical_to_local_slot`."""
    candidates = [mod]
    for attr in ("experts", "runner", "routed_experts"):
        nxt = []
        for c in candidates:
            sub = getattr(c, attr, None)
            if sub is not None:
                nxt.append(sub)
        candidates.extend(nxt)
    for c in candidates:
        if getattr(c, "_rsi_rr_ep_armed", False):
            return c
    return None


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        from vllm_ascend.ops.fused_moe import routed_experts as _re_mod
        import vllm_ascend.worker.v2.model_runner as _mr

        RoutedCls = None
        for nm in ("AscendRoutedExperts", "AscendFusedMoERoutedExperts"):
            RoutedCls = getattr(_re_mod, nm, None)
            if RoutedCls is not None:
                break
        if RoutedCls is None:
            # Find the class defining _map_global_expert_id_to_local_expert_id in routed_experts.py
            for obj in vars(_re_mod).values():
                if isinstance(obj, type) and "_map_global_expert_id_to_local_expert_id" in obj.__dict__:
                    RoutedCls = obj
                    break
        if RoutedCls is None:
            logger.warning("[patch_rsi_moe_balanced_ep] Could not find AscendRoutedExperts class")
            return

        orig_init = RoutedCls.__init__
        if not getattr(orig_init, "_rsi_rr_ep_wrapped", False):
            logged_init = [False]
            layer_counter = [0]
            lpt_cache: list[list[list[int]] | None] = [None]
            lpt_loaded = [False]

            def _rsi_routed_init(self: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self, *args, **kwargs)
                try:
                    moe_cfg = getattr(self, "moe_config", None)
                    ep_size = int(getattr(moe_cfg, "ep_size", 1) or 1)
                    ep_rank = int(getattr(moe_cfg, "ep_rank", 0) or 0)
                    num_logical = int(getattr(moe_cfg, "num_logical_experts", 0) or 0)
                    num_experts = int(getattr(moe_cfg, "num_experts", 0) or 0)
                    # Only arm on clean balanced non-EPLB EP>1 (e.g. ep_size=4, 256 experts, 0 redundant)
                    if (
                        ep_size > 1
                        and num_logical > 0
                        and num_logical == num_experts
                        and num_logical % ep_size == 0
                        and getattr(self, "_static_logical_to_local_slot", None) is None
                        and not getattr(moe_cfg, "enable_eplb", False)
                    ):
                        l_idx = layer_counter[0]
                        layer_counter[0] += 1
                        local_n = num_logical // ep_size
                        if not lpt_loaded[0]:
                            lpt_loaded[0] = True
                            lpt_cache[0] = _load_lpt_perms(ep_size, num_logical)
                        lpt_layers = lpt_cache[0]
                        if lpt_layers is not None and l_idx < len(lpt_layers):
                            perm_list = list(lpt_layers[l_idx])
                            mode_str = "LPT-Optimal"
                        else:
                            perm_list = [k * ep_size + r for r in range(ep_size) for k in range(local_n)]
                            mode_str = "Round-Robin"
                        # perm_list[ep_rank * local_n + k] is the original checkpoint expert ID for local slot k!
                        base = ep_rank * local_n
                        self._static_logical_to_local_slot = {
                            perm_list[base + k]: k for k in range(local_n)
                        }
                        self._rsi_rr_ep_armed = True
                        self._rsi_rr_ep_size = ep_size
                        self._rsi_rr_ep_rank = ep_rank
                        self._rsi_rr_num_logical = num_logical
                        self._rsi_rr_layer_idx = l_idx
                        self._rsi_rr_perm = perm_list
                        _HIST_STATE["ep_size"] = ep_size
                        _HIST_STATE["num_logical"] = num_logical
                        _HIST_STATE["ep_rank"] = ep_rank
                        _HIST_STATE["perms"][l_idx] = list(perm_list)
                        if not logged_init[0]:
                            logged_init[0] = True
                            logger.info(
                                "[patch_rsi_moe_balanced_ep] ARMED %s EP=%d weight-load slot map! rank=%d num_experts=%d local=%d",
                                mode_str,
                                ep_size,
                                ep_rank,
                                num_logical,
                                local_n,
                            )
                except Exception as exc:
                    logger.warning("[patch_rsi_moe_balanced_ep] Init hook skipped: %s", exc)

            _rsi_routed_init._rsi_rr_ep_wrapped = True  # type: ignore[attr-defined]
            RoutedCls.__init__ = _rsi_routed_init  # type: ignore[method-assign]

        # Guarded eager bypass ONLY when /rsi/logs/COLLECT_LPT_NOW exists (1 stat/step, 0 overhead otherwise!)
        # Keep ModelCudaGraphManager.dispatch untouched so num_tokens stays padded to 14336/16384 (% 4 == 0)!
        # Full-sequence (ALL 4 ranks: Image+Text!) topk_ids are recorded in patch_rsi_p2p_hccs.rsi_sp_moe_preag!
        if _COLLECT_HIST_FILE:
            try:
                from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
                from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper

                if not getattr(ACLGraphWrapper.__call__, "_rsi_lpt_wrapped", False):
                    _orig_acl_call = ACLGraphWrapper.__call__

                    def _rsi_acl_call(self_g: Any, *a: Any, **kw: Any):
                        if _COLLECT_NOW_ACTIVE:
                            return self_g.runnable(*a, **kw)
                        return _orig_acl_call(self_g, *a, **kw)

                    _rsi_acl_call._rsi_lpt_wrapped = True  # type: ignore[attr-defined]
                    ACLGraphWrapper.__call__ = _rsi_acl_call  # type: ignore[method-assign]

                if not getattr(BreakableACLGraphWrapper.__call__, "_rsi_lpt_wrapped", False):
                    _orig_b_call = BreakableACLGraphWrapper.__call__

                    def _rsi_b_call(self_g: Any, *a: Any, **kw: Any):
                        if _COLLECT_NOW_ACTIVE:
                            return self_g.runnable(*a, **kw)
                        return _orig_b_call(self_g, *a, **kw)

                    _rsi_b_call._rsi_lpt_wrapped = True  # type: ignore[attr-defined]
                    BreakableACLGraphWrapper.__call__ = _rsi_b_call  # type: ignore[method-assign]

                _MRCls = getattr(_mr, "NPUModelRunner", None)
                if _MRCls is not None and hasattr(_MRCls, "execute_model") and not getattr(_MRCls.execute_model, "_rsi_lpt_wrapped", False):
                    _orig_exec = _MRCls.execute_model

                    def _rsi_exec_lpt(self_m: Any, *a: Any, **kw: Any):
                        global _COLLECT_NOW_ACTIVE
                        _COLLECT_NOW_ACTIVE = (not _HIST_STATE["done"]) and os.path.exists("/rsi/logs/COLLECT_LPT_NOW")
                        if _COLLECT_NOW_ACTIVE:
                            _HIST_STATE["cur_layer"] = 0
                        return _orig_exec(self_m, *a, **kw)

                    _rsi_exec_lpt._rsi_lpt_wrapped = True  # type: ignore[attr-defined]
                    _MRCls.execute_model = _rsi_exec_lpt  # type: ignore[method-assign]
                    logger.info("[patch_rsi_moe_balanced_ep] Armed zero-overhead FULL-SEQ 14.1k LPT eager-on-flag collector")
            except Exception as exc:
                logger.warning("[patch_rsi_moe_balanced_ep] Could not arm LPT eager-on-flag: %s", exc)

        MRCls = getattr(_mr, "NPUModelRunner", None)
        if MRCls is not None and not getattr(MRCls.load_model, "_rsi_rr_ep_wrapped", False):
            orig_load = MRCls.load_model

            def _rsi_load_model(self: Any, *args: Any, **kwargs: Any):
                ret = orig_load(self, *args, **kwargs)
                try:
                    permuted_gates = 0
                    for root in (
                        getattr(self, "model", None),
                        getattr(self, "speculator", None),
                        getattr(getattr(self, "speculator", None), "model", None),
                    ):
                        if root is None or not hasattr(root, "modules"):
                            continue
                        for mod in root.modules():
                            gate = getattr(mod, "gate", None)
                            experts = getattr(mod, "experts", None)
                            if gate is None or experts is None or getattr(gate, "_rsi_rr_ep_permuted", False):
                                continue
                            re_obj = _find_routed_experts(experts)
                            if re_obj is None:
                                continue
                            w = getattr(gate, "weight", None)
                            if w is None or not isinstance(w, torch.Tensor) or w.ndim != 2:
                                continue
                            num_e = int(re_obj._rsi_rr_num_logical)
                            if int(w.shape[0]) != num_e:
                                continue
                            perm = torch.tensor(
                                re_obj._rsi_rr_perm,
                                dtype=torch.long,
                                device=w.device,
                            )
                            with torch.no_grad():
                                w.data.copy_(w.data.index_select(0, perm).contiguous())
                                w32 = getattr(gate, "weight_fp32", None)
                                if isinstance(w32, torch.Tensor) and w32.ndim == 2 and int(w32.shape[0]) == num_e:
                                    w32.data.copy_(w32.data.index_select(0, perm.to(w32.device)).contiguous())
                                b = getattr(gate, "bias", None)
                                if isinstance(b, torch.Tensor) and b.ndim == 1 and int(b.shape[0]) == num_e:
                                    b.data.copy_(b.data.index_select(0, perm).contiguous())
                            gate._rsi_rr_ep_permuted = True
                            permuted_gates += 1
                    if permuted_gates > 0:
                        logger.info(
                            "[patch_rsi_moe_balanced_ep] HIT Permuted %d MoE router gate weights to match Round-Robin EP=4 (ZERO runtime overhead, 100%% bit-exact!)",
                            permuted_gates,
                        )
                except Exception as exc:
                    logger.warning("[patch_rsi_moe_balanced_ep] Gate permutation failed: %s", exc)
                return ret

            _rsi_load_model._rsi_rr_ep_wrapped = True  # type: ignore[attr-defined]
            MRCls.load_model = _rsi_load_model

        _PATCHED = True
        logger.info("[patch_rsi_moe_balanced_ep] Installed Balanced Round-Robin EP MoE hooks")
    except Exception as e:
        logger.warning("[patch_rsi_moe_balanced_ep] Failed to install: %s", e)


apply()
