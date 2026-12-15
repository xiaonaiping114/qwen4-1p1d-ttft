#!/usr/bin/env bash
# Run frozen 10k unique text + 16 unique 512x512 image performance benchmark ONCE per clean start.
set -euo pipefail

TAG="${1:?Provide a result tag}"
WARMUP="${2:-10}"
C1_N="${3:-20}"
C16_BURSTS="${4:-4}"
C16_PER_BURST="${5:-16}"

source "$(dirname "$0")/../../config/env.sh"
require_image
[[ "$TAG" =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 2
for value in "${@:2}"; do [[ "$value" =~ ^[0-9]+$ ]] || exit 2; done
require_weights
OUT_DIR="$RSI_ROOT/eval/results/perf"
mkdir -p "$OUT_DIR"

if [[ -f "$RSI_ROOT/logs/GUARD_ABORT.flag" ]]; then
    echo "[ERROR] GUARD_ABORT.flag present — aborting perf run!" >&2
    exit 1
fi

echo "[perf] Running frozen MM perf eval (tag=$TAG warmup=$WARMUP c1=$C1_N c16=${C16_BURSTS}x${C16_PER_BURST})..."
docker run --rm --pull never --runtime runc --network host \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --mount "type=bind,src=$RSI_ROOT,dst=/rsi" \
    --mount "type=bind,src=$WEIGHTS,dst=/weights,readonly" \
    --entrypoint /bin/bash "$IMAGE" -c \
    "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; \
     python3 /rsi/eval/scripts/mm_perf_eval.py \
       --api-url http://127.0.0.1:18510/v1/chat/completions \
       --model Qwen4-35B-A3B \
       --image-base-url http://127.0.0.1:8888 \
       --weights /weights \
       --warmup $WARMUP \
       --c1-requests $C1_N \
       --c16-bursts $C16_BURSTS \
       --c16-per-burst $C16_PER_BURST \
       --out-json /rsi/eval/results/perf/perf_${TAG}.json" 2>&1 | tee "$OUT_DIR/perf_${TAG}.log"
