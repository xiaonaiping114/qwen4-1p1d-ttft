#!/usr/bin/env bash
# Install in a new workspace. Never patch the source image or BASE_SRC in place.
set -euo pipefail
source "$(dirname "$0")/config/env.sh"
require_image
cd "$RSI_ROOT"
if [[ -e src || -L src ]]; then
    echo "src already exists. Use a fresh checkout or move src aside before setup." >&2
    exit 1
fi
docker image inspect "$IMAGE" --format '{{.Id}}'
mkdir -p logs profiling/{raw,sessions} eval/{datasets,results} "$TORCH_EXT"
tmp=$(mktemp -d "$RSI_ROOT/.prepare.XXXXXXXX")
cid=
cleanup() {
    if [[ -n "$cid" ]]; then docker rm "$cid" >/dev/null || true; fi
    rm -rf -- "$tmp"
}
trap cleanup EXIT
if [[ -n "${BASE_SRC:-}" ]]; then
    for repo in vllm vllm-ascend; do
        mkdir "$tmp/$repo"
        cp -a "$BASE_SRC/$repo/." "$tmp/$repo/"
    done
else
    cid=$(docker create --runtime runc --entrypoint /bin/bash "$IMAGE" -c true)
    for repo in vllm vllm-ascend; do
        docker cp "$cid:/vllm-workspace/$repo" "$tmp/$repo"
    done
fi
bash patches/deploy_patches.sh "$tmp/vllm-ascend"
python3 config/framework_overlay.py --prepare "$tmp"
docker run --rm --pull never --runtime ascend --network none \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    -v "$tmp/vllm-ascend:/vllm-workspace/vllm-ascend" \
    -v "$RSI_ROOT/patches/wave6:/rsi/wave6:ro" \
    -v "$RSI_ROOT/proxy:/rsi/proxy:ro" -v "$tmp:/out" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    --entrypoint /bin/bash "$IMAGE" -ec '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
    cd /vllm-workspace/vllm-ascend/vllm_ascend/patch
    g++ -O3 -std=c++17 -pthread /rsi/proxy/rsi_pd_proxy.cpp -o /out/rsi_pd_proxy
    g++ -O3 -std=c++17 -pthread -fPIC -shared platform/patch_mm_opt/rsi_http_fast.cpp \
        -o platform/patch_mm_opt/librsi_http_fast.so -ldl
    python3 /rsi/wave6/check_http.py ./platform/patch_mm_opt/librsi_http_fast.so
    cd worker/rsi_ascendc_ops
    # BASE_SRC can contain a build cache with paths to another checkout.
    cmake -S . -B /out/ops-build -DCMAKE_BUILD_TYPE=Release \
        -DASC_COMPILER="$ASCEND_HOME_PATH/compiler/ccec_compiler/bin/bisheng"
    cmake --build /out/ops-build --parallel 16
    test ! -L build
    mkdir -p build
    install -m 755 /out/ops-build/librsi_ascendc_ops.so build/librsi_ascendc_ops.so
    test -s build/librsi_ascendc_ops.so
'
docker run --rm --pull never --runtime runc --network none \
    -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v "$RSI_ROOT/eval:/rsi/eval" \
    --entrypoint python3 "$IMAGE" /rsi/eval/scripts/gen_images_512.py /rsi/eval/datasets/images_512x512 2048
mv "$tmp" src
echo "Prepared local framework copies, native libraries, proxy and benchmark images."
