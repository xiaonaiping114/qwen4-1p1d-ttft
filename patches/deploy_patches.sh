#!/usr/bin/env bash
# Overlay the full registration files only in a dedicated framework copy.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
target="${1:?Pass the copied vllm-ascend root}/vllm_ascend/patch"
for module in platform/patch_qwen4_config platform/patch_qwen4_frontend \
              platform/patch_qsa_roce_graph worker/patch_qsa_perf; do
    if [[ ! -f "$target/$module.py" ]]; then
        echo "Incompatible base. Missing $module.py under vllm_ascend/patch" >&2
        exit 1
    fi
done
for role in platform worker; do
    cp -R "$here/$role/." "$target/$role/"
done
printf 'off\n' > "$target/qsa_roce_mode"
printf 'auto\n' > "$target/qsa_roce_blocks_override"
rm -f "$target/qsa_roce_hbm_layers"
