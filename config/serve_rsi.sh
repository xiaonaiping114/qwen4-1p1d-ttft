#!/usr/bin/env bash
# Parameterized vllm serve launcher driven by CANDIDATE_CONFIG JSON.
set -eo pipefail

role=$1
cfg_path=${2:-/rsi/config/active.json}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

for script in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -r "$script" ]]; then source "$script"; fi
done

mooncake_dir=$(python3 -c 'import mooncake; print(next(iter(mooncake.__path__)))')
export LD_LIBRARY_PATH="$mooncake_dir:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"

vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
if [[ -d "$vendor" ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi

# Generate shell exports and vllm argv cleanly from JSON
eval "$(python3 - "$role" "$cfg_path" <<'PY'
import json, shlex, sys

role, cfg_path = sys.argv[1], sys.argv[2]
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

common = cfg["common"]
rcfg = cfg[role]

for k in rcfg.get("unset_env", []):
    print(f"unset {shlex.quote(k)} || true")

for k, v in rcfg.get("env", {}).items():
    print(f"export {k}={shlex.quote(str(v))}")

port = int(rcfg["port"])
kv_port = int(rcfg["kv_port"])
kv_role = "kv_producer" if role == "prefill" else "kv_consumer"

def get_opt(key, default=None):
    if key in rcfg:
        return rcfg[key]
    return common.get(key, default)

def role_opt(rname, key, default=None):
    rd = cfg.get(rname, {})
    if key in rd:
        return rd[key]
    return common.get(key, default)

kv_config = {
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": kv_role,
    "kv_port": kv_port,
    "kv_connector_extra_config": {
        "prefill": {
            "dp_size": int(role_opt("prefill", "dp_size", 1)),
            "tp_size": int(role_opt("prefill", "tp_size", 4)),
            "pp_size": int(role_opt("prefill", "pp_size", 1)),
        },
        "decode": {
            "dp_size": int(role_opt("decode", "dp_size", 1)),
            "tp_size": int(role_opt("decode", "tp_size", 4)),
            "pp_size": int(role_opt("decode", "pp_size", 1)),
        },
    },
}
if int(role_opt("prefill", "pcp_size", 1)) > 1:
    kv_config["kv_connector_extra_config"]["prefill"]["pcp_size"] = int(role_opt("prefill", "pcp_size", 1))
if int(role_opt("decode", "pcp_size", 1)) > 1:
    kv_config["kv_connector_extra_config"]["decode"]["pcp_size"] = int(role_opt("decode", "pcp_size", 1))

argv = [
    "vllm", "serve", "/weights",
    "--host", "127.0.0.1",
    "--port", str(port),
    "--served-model-name", str(common["served_model_name"]),
    "--trust-remote-code",
    "--quantization", str(common["quantization"]),
    "--dtype", str(common["dtype"]),
    "--enable-auto-tool-choice",
    "--tool-call-parser", str(common["tool_call_parser"]),
    "--reasoning-parser", str(common["reasoning_parser"]),
    "--limit-mm-per-prompt", json.dumps(get_opt("limit_mm_per_prompt"), separators=(",", ":")),
    "--data-parallel-size", str(get_opt("dp_size", 1)),
    "--tensor-parallel-size", str(get_opt("tp_size", 4)),
    "--pipeline-parallel-size", str(get_opt("pp_size", 1)),
    "--block-size", str(get_opt("block_size")),
    "--max-model-len", str(get_opt("max_model_len")),
    "--max-num-seqs", str(get_opt("max_num_seqs")),
    "--max-num-batched-tokens", str(get_opt("max_num_batched_tokens")),
    "--gpu-memory-utilization", str(get_opt("gpu_memory_utilization")),
    "--kv-transfer-config", json.dumps(kv_config, separators=(",", ":")),
]

if int(get_opt("pcp_size", 1)) > 1:
    argv.extend(["--prefill-context-parallel-size", str(int(get_opt("pcp_size", 1)))])

if get_opt("enable_expert_parallel", True):
    argv.append("--enable-expert-parallel")

if get_opt("speculative_config"):
    argv.extend(["--speculative-config", json.dumps(get_opt("speculative_config"), separators=(",", ":"))])

if get_opt("engram_config"):
    argv.extend(["--engram-config", json.dumps(get_opt("engram_config"), separators=(",", ":"))])

if rcfg.get("additional_config"):
    argv.extend(["--additional-config", json.dumps(rcfg["additional_config"], separators=(",", ":"))])

if rcfg.get("compilation_config"):
    argv.extend(["--compilation-config", json.dumps(rcfg["compilation_config"], separators=(",", ":"))])

if rcfg.get("profiler_config"):
    pdir = rcfg["profiler_config"].get("torch_profiler_dir")
    if pdir:
        print(f"mkdir -p {shlex.quote(pdir)}")
    argv.extend(["--profiler-config", json.dumps(rcfg["profiler_config"], separators=(",", ":"))])

for flag in common.get("extra_args", []):
    argv.append(str(flag))
for flag in rcfg.get("role_flags", []):
    argv.append(str(flag))
for flag in rcfg.get("extra_args", []):
    argv.append(str(flag))

print("VLLM_CMD=(" + " ".join(shlex.quote(a) for a in argv) + ")")
PY
)"

echo "[serve_rsi] role=$role cfg=$cfg_path"
if [[ "${ENABLE_API_SERVER_MM_OPT:-0}" == "1" && "${VLLM_ASCEND_MM_SIDECAR_ENABLED:-0}" == "1" ]]; then
    SIDECAR_SCRIPT="/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_mm_opt/sidecar/start_sidecar.sh"
    echo "[serve_rsi] Starting multimodal Sidecar daemon ($SIDECAR_SCRIPT)..."
    bash "$SIDECAR_SCRIPT"
fi
echo "[serve_rsi] cmd: ${VLLM_CMD[*]}"
exec "${VLLM_CMD[@]}"
