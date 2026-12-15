#!/usr/bin/env bash
RSI_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ -f "$RSI_ROOT/.env" ]]; then
    source "$RSI_ROOT/.env"
fi
TORCH_EXT="$RSI_ROOT/torch-extensions"

require_image() {
    : "${IMAGE:?Set IMAGE in .env to a local Qwen4-capable vLLM-Ascend image}"
}
require_weights() {
    : "${WEIGHTS:?Set WEIGHTS to an absolute model directory in .env}"
    [[ "$WEIGHTS" == /* && -f "$WEIGHTS/config.json" ]] || {
        echo "Missing absolute WEIGHTS path or config.json" >&2
        return 1
    }
}
