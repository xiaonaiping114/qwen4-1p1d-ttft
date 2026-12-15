#!/usr/bin/env python3
"""Compare two online curl profiling sessions (Before vs After) and classify NPU kernel bounds.

Follows CAKE / `cannbot-skills/ops/ascendc-perf-optimize` Step 4 bound classification:
  - Memory Bound: aic_mte2_ratio > 0.6 or aiv_mte2_ratio > 0.6
  - Compute / Cube Bound: aic_mac_ratio > 0.6
  - Vector Bound: aiv_vec_ratio > 0.6
  - Scalar / Launch / Underutilized Bound: max(mac, vec, mte2) < 0.2 (e.g. scalar lowering on 910B!)
  - Comm Bound: hcom_* operator

Usage:
  python3 diff_profiles.py <base_session_dir> <new_session_dir> [--side prefill|decode] [--top 20]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


def _find_rank0_csv(side_dir: Path, filename: str) -> Path | None:
    matches = sorted(side_dir.rglob(filename))
    if not matches:
        return None
    for m in matches:
        if "rank0" in str(m) or "tp0" in str(m):
            return m
    return matches[0]


def _load_step_trace(side_dir: Path) -> dict[str, float]:
    p = _find_rank0_csv(side_dir, "step_trace_time.csv")
    if p is None:
        return {}
    totals = defaultdict(float)
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in ("Computing", "Communication(Not Overlapped)", "Overlapped", "Communication", "Free", "Stage"):
                val = row.get(key, "")
                if val not in ("", "NaN", "nan", None):
                    try:
                        totals[key] += float(val)
                    except ValueError:
                        pass
    return dict(totals)


def _load_kernel_agg(side_dir: Path) -> dict[str, dict[str, Any]]:
    p = _find_rank0_csv(side_dir, "kernel_details.csv")
    if p is None:
        return {}
    agg: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            op = (row.get("Type") or row.get("Name") or "unknown").strip()
            try:
                dur = float(row.get("Duration(us)", 0.0) or 0.0)
            except ValueError:
                dur = 0.0
            rec = agg.get(op)
            if rec is None:
                rec = {
                    "type": op,
                    "core": (row.get("Accelerator Core") or "").strip(),
                    "count": 0,
                    "total_us": 0.0,
                    "mac_sum": 0.0,
                    "aic_mte2_sum": 0.0,
                    "vec_sum": 0.0,
                    "aiv_mte2_sum": 0.0,
                    "pipe_n": 0,
                }
                agg[op] = rec
            rec["count"] += 1
            rec["total_us"] += dur
            try:
                mac = float(row.get("aic_mac_ratio", "") or 0.0)
                am2 = float(row.get("aic_mte2_ratio", "") or 0.0)
                vec = float(row.get("aiv_vec_ratio", "") or 0.0)
                vm2 = float(row.get("aiv_mte2_ratio", "") or 0.0)
                if any(v > 0 for v in (mac, am2, vec, vm2)):
                    rec["mac_sum"] += mac
                    rec["aic_mte2_sum"] += am2
                    rec["vec_sum"] += vec
                    rec["aiv_mte2_sum"] += vm2
                    rec["pipe_n"] += 1
            except ValueError:
                pass
    for rec in agg.values():
        n = max(1, rec["pipe_n"])
        rec["aic_mac"] = rec["mac_sum"] / n
        rec["aic_mte2"] = rec["aic_mte2_sum"] / n
        rec["aiv_vec"] = rec["vec_sum"] / n
        rec["aiv_mte2"] = rec["aiv_mte2_sum"] / n
        rec["bound"] = classify_bound(rec)
    return agg


def classify_bound(rec: dict[str, Any]) -> str:
    if rec["type"].startswith("hcom_") or rec["core"] == "COMMUNICATION":
        return "COMM"
    mac, am2, vec, vm2 = rec["aic_mac"], rec["aic_mte2"], rec["aiv_vec"], rec["aiv_mte2"]
    peak = max(mac, am2, vec, vm2)
    if rec["pipe_n"] == 0:
        return "UNKNOWN"
    if peak < 0.20:
        return "SCALAR/LOW-UTIL"
    if max(am2, vm2) >= 0.60 and max(am2, vm2) >= max(mac, vec):
        return "MEM-BOUND"
    if mac >= 0.55:
        return "CUBE-BOUND"
    if vec >= 0.55:
        return "VEC-BOUND"
    return "MIXED/PIPE"


def render_diff(base_dir: Path, new_dir: Path, side: str, top_k: int) -> str:
    b_side = base_dir / side
    n_side = new_dir / side
    b_step = _load_step_trace(b_side)
    n_step = _load_step_trace(n_side)
    b_ops = _load_kernel_agg(b_side)
    n_ops = _load_kernel_agg(n_side)

    lines = [
        f"==========================================================================",
        f"  PROFILE DIFF [{side.upper()}]: {base_dir.name}  --->  {new_dir.name}",
        f"==========================================================================",
    ]

    if b_step or n_step:
        lines.append("\n[1] Step Trace Breakdown (ms):")
        lines.append(f"  {'Metric':34s} | {'Base (ms)':>10s} | {'New (ms)':>10s} | {'Delta (ms)':>11s} | {'Change':>8s}")
        lines.append("  " + "-" * 84)
        for k in ("Stage", "Computing", "Communication(Not Overlapped)", "Free"):
            bv = b_step.get(k, 0.0) / 1000.0
            nv = n_step.get(k, 0.0) / 1000.0
            delta = nv - bv
            pct = ((nv - bv) / bv * 100.0) if bv > 0 else 0.0
            lines.append(f"  {k:34s} | {bv:10.2f} | {nv:10.2f} | {delta:+11.2f} | {pct:+7.1f}%")

    b_tot = sum(r["total_us"] for r in b_ops.values()) / 1000.0
    n_tot = sum(r["total_us"] for r in n_ops.values()) / 1000.0
    lines.append(f"\n[2] Kernel Total Time: Base={b_tot:.2f} ms -> New={n_tot:.2f} ms (delta={n_tot - b_tot:+.2f} ms)")

    all_keys = set(b_ops) | set(n_ops)
    ranked = sorted(
        all_keys,
        key=lambda op: max(b_ops.get(op, {}).get("total_us", 0.0), n_ops.get(op, {}).get("total_us", 0.0)),
        reverse=True,
    )[:top_k]

    lines.append(
        f"\n  {'Op Type':34s} | {'Base ms':>8s} | {'New ms':>8s} | {'Delta ms':>9s} | {'New Bound':15s} | {'mac/vec/mte2':>17s}"
    )
    lines.append("  " + "-" * 105)
    for op in ranked:
        bo = b_ops.get(op, {})
        no = n_ops.get(op, {})
        bm = bo.get("total_us", 0.0) / 1000.0
        nm = no.get("total_us", 0.0) / 1000.0
        dm = nm - bm
        ref = no if no else bo
        bound = ref.get("bound", "-")
        pipe = f"{ref.get('aic_mac',0):.2f}/{ref.get('aiv_vec',0):.2f}/{max(ref.get('aic_mte2',0), ref.get('aiv_mte2',0)):.2f}"
        lines.append(f"  {op[:34]:34s} | {bm:8.2f} | {nm:8.2f} | {dm:+9.2f} | {bound:15s} | {pipe:>17s}")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Diff two Ascend profiling sessions")
    ap.add_argument("base_dir", type=Path)
    ap.add_argument("new_dir", type=Path)
    ap.add_argument("--side", choices=["prefill", "decode", "both"], default="both")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    sides = ["prefill", "decode"] if args.side == "both" else [args.side]
    for s in sides:
        print(render_diff(args.base_dir, args.new_dir, s, args.top))
        print()


if __name__ == "__main__":
    main()
