#!/usr/bin/env bash
# Run official vllm-multimodal-precision-testing MME benchmark against Proxy (:18510).
set -euo pipefail

TAG="${1:?Provide a result tag}"
CONCURRENCY="${2:-16}"
LIMIT="${3:-0}"

source "$(dirname "$0")/../../config/env.sh"
require_image
[[ "$TAG" =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 2
for value in "${@:2}"; do [[ "$value" =~ ^[0-9]+$ ]] || exit 2; done
test -s "$RSI_ROOT/eval/datasets/MME.tsv" || { echo "Missing eval/datasets/MME.tsv" >&2; exit 1; }
OUT_DIR="$RSI_ROOT/eval/results/mme"
mkdir -p "$OUT_DIR"

echo "[mme] Running MME precision eval (tag=$TAG concurrency=$CONCURRENCY limit=$LIMIT)..."
docker run --rm --pull never --runtime runc --network host \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    --mount "type=bind,src=$RSI_ROOT,dst=/rsi" \
    --entrypoint /bin/bash "$IMAGE" -c \
    "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; \
     python3 /rsi/eval/scripts/mme_eval_local.py \
       --tsv /rsi/eval/datasets/MME.tsv \
       --endpoint http://127.0.0.1:18510/v1/chat/completions \
       --model Qwen4-35B-A3B \
       --media-mode http \
       --media-base-url http://127.0.0.1:9010 \
       --media-root /rsi/eval/datasets/_mme_media_cache \
       --concurrency $CONCURRENCY \
       --limit $LIMIT \
       --out-prefix /rsi/eval/results/mme/mme_${TAG}" 2>&1 | tee "$OUT_DIR/mme_${TAG}.log"

# Extract trailing JSON summary cleanly into mme_${TAG}.summary.json
python3 - "$OUT_DIR/mme_${TAG}.log" "$OUT_DIR/mme_${TAG}.summary.json" <<'PY'
import json, sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
idx = log_text.rfind("\n{")
if idx == -1 and log_text.startswith("{"):
    idx = 0
else:
    idx += 1
obj = json.loads(log_text[idx:])
Path(sys.argv[2]).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[mme] Summary saved -> {sys.argv[2]}")
print(f"[mme] perception={obj['scores'].get('perception',0):.2f} reasoning={obj['scores'].get('reasoning',0):.2f} total={obj['scores'].get('perception',0)+obj['scores'].get('reasoning',0):.2f} exact_acc={obj['exact_acc']:.2f}% unknown={obj['unknown']} serving_err={obj['failure_class_counts']['pipeline_or_serving_issue']}")
PY
