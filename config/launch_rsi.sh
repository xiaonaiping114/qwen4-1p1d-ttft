#!/usr/bin/env bash
# Safe container lifecycle manager for ttft-lab-{p,d,proxy,img}.
# NEVER touches any container outside ttft-lab-*!
set -euo pipefail

source "$(dirname "$0")/env.sh"
CFG_FILE="${2:-$RSI_ROOT/config/w7_10_sub7_breakthrough.json}"

check_npu_free() {
    # Refuse to launch if ANY NPU process is currently running outside our containers
    local procs
    procs=$(npu-smi info 2>/dev/null | awk -F'|' '
        /Process id/ {in_proc=1; next}
        in_proc && !/No running processes/ {
            gsub(/^[ \t]+|[ \t]+$/, "", $3);
            if ($3 ~ /^[0-9]+$/) print $3;
        }' | tr '\n' ' ')
    if [[ -n "${procs// /}" ]]; then
        echo "[ERROR] Active NPU processes detected before launch: $procs" >&2
        echo "[ERROR] Refusing to start to protect shared host users." >&2
        return 1
    fi
    return 0
}

stop_rsi() {
    echo "[launch_rsi] Stopping only ttft-lab-{proxy,p,d}..."
    for c in ttft-lab-proxy ttft-lab-p ttft-lab-d; do
        if docker container inspect "$c" >/dev/null 2>&1; then
            docker rm -f "$c" >/dev/null 2>&1 || true
        fi
    done
    sleep 3
}

start_backend() {
    local name=$1 role=$2 devices=$3 socket_range=$4
    docker run -d --pull never --name "$name" --init --runtime ascend --privileged \
        --network host --shm-size 96g --log-opt max-size=200m --log-opt max-file=3 \
        "${framework_mounts[@]}" \
        --mount "type=bind,src=$RSI_ROOT/config,dst=/rsi/config,readonly" \
        --mount "type=bind,src=$RSI_ROOT/profiling,dst=/rsi/profiling" \
        --mount "type=bind,src=$RSI_ROOT/logs,dst=/rsi/logs" \
        --mount "type=bind,src=$RSI_ROOT/eval/datasets,dst=/rsi/datasets,readonly" \
        --mount "type=bind,src=$TORCH_EXT,dst=/torch-extensions" \
        --mount "type=bind,src=$WEIGHTS,dst=/weights,readonly" \
        --mount "type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly" \
        --mount "type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly" \
        --mount "type=bind,src=/etc/hccn.conf,dst=/etc/hccn.conf,readonly" \
        -e ASCEND_VISIBLE_DEVICES="$devices" \
        -e ASCEND_RT_VISIBLE_DEVICES="$devices" \
        -e PYTHONHASHSEED=0 \
        -e TORCH_EXTENSIONS_DIR=/torch-extensions \
        -e VLLM_HOST_IP="$LOCAL_IP" \
        -e HCCL_IF_IP="$LOCAL_IP" \
        -e GLOO_SOCKET_IFNAME="$NIC" \
        -e TP_SOCKET_IFNAME="$NIC" \
        -e HCCL_SOCKET_IFNAME="$NIC" \
        -e HCCL_NPU_SOCKET_PORT_RANGE="$socket_range" \
        -e ASCEND_ENABLE_USE_FABRIC_MEM=1 \
        -e VLLM_USE_V2_MODEL_RUNNER=1 \
        -e VLLM_ENGINE_READY_TIMEOUT_S=2400 \
        -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
        -e OMP_NUM_THREADS=1 \
        -e OPENBLAS_NUM_THREADS=1 \
        --entrypoint /bin/bash "$IMAGE" /rsi/config/serve_rsi.sh "$role" "/rsi/config/active.json"
}

start_proxy() {
    local flags=()
    if [[ -n "$proxy_flags" ]]; then
        read -ra flags <<< "$proxy_flags"
        docker run -d --pull never --name ttft-lab-proxy --init --runtime runc --network host \
            --mount "type=bind,src=$RSI_ROOT/src/rsi_pd_proxy,dst=/rsi_pd_proxy,readonly" \
            --entrypoint /rsi_pd_proxy "$IMAGE" --host 127.0.0.1 --port 18510 \
            --prefiller-hosts 127.0.0.1 --prefiller-ports 18511 \
            --decoder-hosts 127.0.0.1 --decoder-ports 18513 "${flags[@]}"
        return
    fi
    docker run -d --pull never --name ttft-lab-proxy --init --runtime runc --network host \
        --log-opt max-size=100m --log-opt max-file=3 \
        --mount "type=bind,src=$RSI_ROOT/src/vllm-ascend,dst=/vllm-workspace/vllm-ascend,readonly" \
        --entrypoint /bin/bash "$IMAGE" -c \
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; exec python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py --host 127.0.0.1 --port 18510 --prefiller-hosts 127.0.0.1 --prefiller-ports 18511 --decoder-hosts 127.0.0.1 --decoder-ports 18513'
}

wait_health() {
    local timeout_s=${1:-900}
    local start_ts=$(date +%s)
    echo "[launch_rsi] Waiting for P(:18511) and D(:18513) health (timeout=${timeout_s}s)..."
    while true; do
        local pc dc now elapsed
        pc=$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:18511/health || true)
        dc=$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:18513/health || true)
        now=$(date +%s)
        elapsed=$((now - start_ts))
        if [[ "$pc" == "200" && "$dc" == "200" ]]; then
            echo "[launch_rsi] P and D HEALTHY after ${elapsed}s!"
            return 0
        fi
        # Check containers haven't exited
        local ps ds
        ps=$(docker inspect -f '{{.State.Running}}' ttft-lab-p 2>/dev/null || echo false)
        ds=$(docker inspect -f '{{.State.Running}}' ttft-lab-d 2>/dev/null || echo false)
        if [[ "$ps" != "true" || "$ds" != "true" ]]; then
            echo "[ERROR] Container exited prematurely! p_running=$ps d_running=$ds" >&2
            echo "--- P tail ---" >&2
            docker logs --tail 30 ttft-lab-p >&2 || true
            echo "--- D tail ---" >&2
            docker logs --tail 30 ttft-lab-d >&2 || true
            return 1
        fi
        if (( elapsed >= timeout_s )); then
            echo "[ERROR] Timeout waiting for health (p=$pc d=$dc)" >&2
            return 1
        fi
        if (( elapsed % 30 < 5 )); then
            echo "[launch_rsi] ${elapsed}s elapsed: p=$pc d=$dc"
        fi
        sleep 5
    done
}

start_img_server() {
    if curl --noproxy '*' -s --max-time 3 http://127.0.0.1:8888/count 2>/dev/null | grep -q '"count"'; then
        echo "[launch_rsi] Image server already running on :8888"
        return 0
    fi
    require_image
    docker run -d --pull never --name ttft-lab-img --init --runtime runc --network host \
        --mount "type=bind,src=$RSI_ROOT/eval,dst=/rsi/eval,readonly" \
        -e IMG_DIR=/rsi/eval/datasets/images_512x512 \
        -e IMG_PORT=8888 \
        --entrypoint /bin/bash "$IMAGE" -c \
        'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy; exec python3 /rsi/eval/scripts/img_server.py'
    sleep 2
    curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8888/count
    echo ""
}

case "${1:-status}" in
    start)
        if [[ ! -f "$CFG_FILE" ]]; then
            echo "[ERROR] Config file not found: $CFG_FILE" >&2
            exit 1
        fi
        require_image
        require_weights
        : "${NIC:?Set NIC in .env}" "${LOCAL_IP:?Set LOCAL_IP in .env}"
        test -x "$RSI_ROOT/src/rsi_pd_proxy" || { echo "Run bash setup.sh first" >&2; exit 1; }
        proxy_flags=$(python3 "$RSI_ROOT/config/proxy_args.py" "$CFG_FILE")
        for name in ttft-lab-p ttft-lab-d ttft-lab-proxy; do
            if docker container inspect "$name" >/dev/null 2>&1; then
                echo "$name exists. Stop this deployment before switching configs." >&2
                exit 1
            fi
        done
        check_npu_free
        if [[ ! "$CFG_FILE" -ef "$RSI_ROOT/config/active.json" ]]; then
            cp "$CFG_FILE" "$RSI_ROOT/config/active.json"
        fi
        framework_mounts=(--mount "type=bind,src=$RSI_ROOT/src/vllm-ascend,dst=/vllm-workspace/vllm-ascend")
        framework_mounts+=(--mount "type=bind,src=$RSI_ROOT/src/vllm,dst=/vllm-workspace/vllm")
        wave_mounts=$(python3 "$RSI_ROOT/config/framework_overlay.py" "$RSI_ROOT/config/active.json" "$RSI_ROOT/src")
        while IFS= read -r mount; do
            if [[ -n "$mount" ]]; then
                framework_mounts+=(--mount "$mount")
            fi
        done <<< "$wave_mounts"
        cache_mount=$(python3 "$RSI_ROOT/config/cache_overlay.py" "$RSI_ROOT/config/active.json" "$RSI_ROOT/src")
        if [[ -n "$cache_mount" ]]; then
            framework_mounts+=(--mount "$cache_mount")
        fi
        rm -f "$RSI_ROOT/logs/GUARD_ABORT.flag" "$RSI_ROOT/logs/PERF_EVAL_DONE.flag"
        echo "[launch_rsi] Launching P (0,1,2,3) and D (4,5,6,7) with $CFG_FILE..."
        start_backend ttft-lab-p prefill 0,1,2,3 63000-63099
        start_backend ttft-lab-d decode 4,5,6,7 63100-63199
        wait_health 900
        start_proxy
        sleep 3
        curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18510/healthcheck
        echo ""
        echo "[launch_rsi] ALL UP (P:18511, D:18513, Proxy:18510)"
        ;;
    stop)
        stop_rsi
        ;;
    stop-all)
        stop_rsi
        docker rm -f ttft-lab-img >/dev/null 2>&1 || true
        ;;
    img-server)
        start_img_server
        ;;
    status)
        docker ps -a --filter "name=ttft-lab-" --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"
        for ep in "P:18511/health" "D:18513/health" "Proxy:18510/healthcheck" "Img:8888/count"; do
            label=${ep%%:*}
            path=${ep#*:}
            code=$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$path" || echo 000)
            echo "  $label (127.0.0.1:$path) -> HTTP $code"
        done
        ;;
    *)
        echo "Usage: $0 {start <cfg.json>|stop|stop-all|img-server|status}" >&2
        exit 2
        ;;
esac
