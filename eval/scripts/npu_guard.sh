#!/usr/bin/env bash
# Shared-host NPU foreign-process watchdog (checks every 10s).
# NEVER kills foreign processes; if a foreign PID appears on NPUs 0-7,
# immediately stops ONLY ttft-lab-{proxy,p,d} and writes GUARD_ABORT.flag.
set -euo pipefail

source "$(dirname "$0")/../../config/env.sh"
FLAG="$RSI_ROOT/logs/GUARD_ABORT.flag"
LOG="$RSI_ROOT/logs/npu_guard.log"
mkdir -p "$RSI_ROOT/logs"

is_our_pid() {
    local pid=$1
    [[ ! -r "/proc/$pid/cgroup" ]] && return 0  # process already exited
    local cg cid
    cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
    for c in ttft-lab-p ttft-lab-d; do
        cid=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null || true)
        if [[ -n "$cid" && "$cg" == *"$cid"* ]]; then
            return 0
        fi
    done
    # Fallback: check docker top host PID column
    for c in ttft-lab-p ttft-lab-d; do
        if docker top "$c" 2>/dev/null | awk 'NR>1{print $2}' | grep -qx "$pid"; then
            return 0
        fi
    done
    return 1
}

echo "[$(date '+%F %T')] npu_guard started (PID=$$)" >> "$LOG"
while true; do
    npu_pids=$(npu-smi info 2>/dev/null | awk -F'|' '
        /Process id/ {in_proc=1; next}
        in_proc && !/No running processes/ {
            gsub(/^[ \t]+|[ \t]+$/, "", $3);
            if ($3 ~ /^[0-9]+$/) print $3;
        }' || true)
    for pid in $npu_pids; do
        if ! is_our_pid "$pid"; then
            msg="[$(date '+%F %T')] FOREIGN NPU PROCESS DETECTED (PID=$pid)! Stopping only ttft-lab-{proxy,p,d}."
            echo "$msg" | tee -a "$LOG" > "$FLAG"
            for c in ttft-lab-proxy ttft-lab-p ttft-lab-d; do
                docker rm -f "$c" >/dev/null 2>&1 || true
            done
            exit 0
        fi
    done
    sleep 10
done
