#!/usr/bin/env bash
set -euo pipefail

export VLLM_SIDECAR_ZMQ_ENDPOINT="${VLLM_SIDECAR_ZMQ_ENDPOINT:-ipc:///tmp/sidecar_zmq}"
export MODEL_PATH="${MODEL_PATH:-/weights}"
export VLLM_HTTP_TEMP_DIR="${VLLM_HTTP_TEMP_DIR:-/dev/shm/vllm_http_temp}"
export VLLM_JPEG_TEMP_DIR="${VLLM_JPEG_TEMP_DIR:-/tmp/vllm_http_temp}"
export VLLM_ASCEND_MM_SIDECAR_P6_NUM_PROCESSES="${VLLM_ASCEND_MM_SIDECAR_P6_NUM_PROCESSES:-24}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

mkdir -p "$VLLM_HTTP_TEMP_DIR" "$VLLM_JPEG_TEMP_DIR"

# Stop any stale sidecar service in this container
pkill -f "patch_mm_opt.sidecar.service" 2>/dev/null || true
sleep 0.5

# Clean stale Unix domain socket files (keep leading slash!)
_zmq_path="${VLLM_SIDECAR_ZMQ_ENDPOINT#ipc://}"
rm -f "${_zmq_path}_pull" "${_zmq_path}_push" "${_zmq_path}_work_"* "${_zmq_path}_res_"* 2>/dev/null || true

LOG_OUT="${VLLM_SIDECAR_LOG_FILE:-/tmp/sidecar_service.log}"
rm -f "$LOG_OUT"

# Clean launch without importing vllm_ascend/vllm/torch_npu in sidecar worker processes
SIDECAR_PLATFORM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
nohup env ENABLE_API_SERVER_MM_OPT=0 PYTHONPATH="$SIDECAR_PLATFORM_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m patch_mm_opt.sidecar.service \
    >"/tmp/sidecar_stdout.log" 2>&1 &
SIDECAR_PID=$!
echo "[start_sidecar] Started PID=$SIDECAR_PID workers=$VLLM_ASCEND_MM_SIDECAR_P6_NUM_PROCESSES ep=$VLLM_SIDECAR_ZMQ_ENDPOINT"

for _ in $(seq 1 60); do
    if grep -q "Sidecar service ready" "/tmp/sidecar_stdout.log" 2>/dev/null || \
       grep -q "Sidecar service ready" "$LOG_OUT" 2>/dev/null; then
        echo "[start_sidecar] Ready! ($(grep -m1 'Sidecar service ready' /tmp/sidecar_stdout.log 2>/dev/null || grep -m1 'Sidecar service ready' "$LOG_OUT" 2>/dev/null))"
        exit 0
    fi
    if ! kill -0 "$SIDECAR_PID" 2>/dev/null; then
        echo "[start_sidecar] ERROR: Sidecar died! Tail:" >&2
        tail -n 30 /tmp/sidecar_stdout.log >&2 || true
        exit 1
    fi
    sleep 0.25
done

echo "[start_sidecar] ERROR: Timeout waiting for sidecar ready!" >&2
tail -n 30 /tmp/sidecar_stdout.log >&2 || true
exit 1
