#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# Modified for Qwen4 1P1D: register environment-controlled RSI hooks.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from vllm.triton_utils import HAS_TRITON

import vllm_ascend.patch.worker.patch_worker_profiler  # noqa
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# patch_ascend_ops rebinds causal_conv1d to the AscendC wrappers; the NPU
# Triton kernel overrides are installed through the official vLLM Triton
# kernel dispatcher by vllm_ascend/triton_kernel_overrides.py, registered
# by the platform hook. patch_triton shrank to the one swap the dispatcher
# cannot express: the triton.next_power_of_2 host-helper shim, consumed
# at kernel-compile time.
if HAS_TRITON:
    import vllm_ascend.patch.worker.patch_ascend_ops  # noqa
    import vllm_ascend.patch.worker.patch_triton  # noqa

# Apply before model construction on every device, including 310P.

import vllm_ascend.patch.worker.patch_distributed  # noqa
import vllm_ascend.patch.worker.patch_dummy_weight  # noqa
import vllm_ascend.patch.worker.patch_minimax_m2  # noqa
import vllm_ascend.patch.worker.patch_mamba_utils  # noqa
import vllm_ascend.patch.worker.patch_bind_kv_cache  # noqa
import vllm_ascend.patch.worker.patch_step3p5  # noqa

if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    import vllm_ascend.patch.worker.patch_qwen3_5  # noqa
    import vllm_ascend.patch.worker.patch_qwen3_dflash  # noqa
    import vllm_ascend.patch.worker.patch_qwen3vl  # noqa
else:
    import vllm_ascend.patch.worker.patch_idex_310  # noqa
    import vllm_ascend.patch.worker.patch_spec_decode_310  # noqa
# NOTE: the former patch_rejection_sampler.py has been removed together with
# the MRv1-only vllm_ascend.sample package, so there is no rejection sampler
# left to rebind on Ascend.

import vllm_ascend.patch.worker.patch_kimi_k25  # noqa
import vllm_ascend.patch.worker.patch_deepseek_v2  # noqa

import vllm_ascend.patch.worker.patch_fused_moe  # noqa

import vllm_ascend.patch.worker.patch_uva  # noqa
import vllm_ascend.patch.worker.patch_input_batch  # noqa
import vllm_ascend.patch.worker.patch_model_state  # noqa
import vllm_ascend.patch.worker.patch_block_table  # noqa
import vllm_ascend.patch.worker.patch_staged_writes  # noqa
import vllm_ascend.patch.worker.patch_attn_utils  # noqa
import vllm_ascend.patch.worker.patch_model_runner  # noqa

import vllm_ascend.patch.worker.patch_eagle_speculator  # noqa
import vllm_ascend.patch.worker.patch_dflash_speculator  # noqa
import vllm_ascend.patch.worker.patch_dspark  # noqa

# 310P: draft FULL must use AutoRegressiveAclGraphManager310 (no FIA graph_task).
# patch_eagle_speculator above installs the 910 manager; re-override here.
if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as _shared_ar_spec
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as _ar_spec

    from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import (
        AutoRegressiveAclGraphManager310,
    )

    _ar_spec.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager310
    _shared_ar_spec.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager310

import vllm_ascend.patch.worker.patch_v2_static_kernel  # noqa

import vllm_ascend.patch.worker.patch_external_weight_filter  # noqa

import os as _qsa_patch_env
if _qsa_patch_env.environ.get("CODEX_QSA_DDR") == "1":
    import vllm_ascend.patch.worker.patch_qsa_roce_decode
    import vllm_ascend.patch.worker.patch_qsa_hisparse_fast
if _qsa_patch_env.environ.get("CODEX_QSA_GRAPH_SPLIT") == "1":
    import vllm_ascend.patch.worker.patch_qsa_perf

# <<< RSI_PATCH_SUITE_WORKER_START
import os as _rsi_os

if (
    _rsi_os.environ.get("ENABLE_API_SERVER_MM_OPT") == "1"
    and _rsi_os.environ.get("VLLM_ASCEND_MM_SIDECAR_ENABLED") == "1"
):
    from vllm_ascend.patch.platform.patch_mm_opt import phase2 as _mm_opt_phase2
    _mm_opt_phase2.apply_phase2_patch()
if (
    _rsi_os.environ.get("RSI_VIT_FAST_PATCHIFY") == "1"
    or _rsi_os.environ.get("RSI_VIT_ADD_LN_FUSION") == "1"
    or _rsi_os.environ.get("RSI_VIT_POS_CACHE") == "1"
):
    import vllm_ascend.patch.worker.patch_rsi_vit_opt  # noqa: F401
if _rsi_os.environ.get("RSI_MTP_LOCAL_ARGMAX") == "1":
    import vllm_ascend.patch.worker.patch_rsi_mtp_local_argmax  # noqa: F401
if _rsi_os.environ.get("RSI_DECODE_SKIP_GUARD") == "1":
    import vllm_ascend.patch.worker.patch_rsi_decode_guard  # noqa: F401
if (
    _rsi_os.environ.get("RSI_TRITON_KERNEL_OPT") == "1"
    or _rsi_os.environ.get("RSI_HC_COMBINE_OPT") == "1"
    or _rsi_os.environ.get("RSI_QSA_PACK_OPT") == "1"
    or _rsi_os.environ.get("RSI_LM_HEAD_PREFETCH") == "1"
):
    import vllm_ascend.patch.worker.patch_rsi_triton_kernels  # noqa: F401
if _rsi_os.environ.get("RSI_ASCENDC_QSA_PACK") == "1" or _rsi_os.environ.get("RSI_ASCENDC_HC_COMBINE") == "1" or _rsi_os.environ.get("RSI_ASCENDC_FUSED_QAR_HC") == "1":
    import vllm_ascend.patch.worker.patch_rsi_ascendc_ops  # noqa: F401
if _rsi_os.environ.get("RSI_ASCENDC_FUSED_QAR_HC") == "1" or _rsi_os.environ.get("RSI_QWEN4_QSA_HOTPATH") == "1" or _rsi_os.environ.get("RSI_SKIP_SUPER_KERNEL_SCOPE") == "1":
    import vllm_ascend.patch.worker.patch_rsi_comm_fusion  # noqa: F401
# >>> RSI_PATCH_SUITE_WORKER_END

import os as _rsi_vitpcp_os
if _rsi_vitpcp_os.environ.get("RSI_VIT_DP_USE_EP_GROUP", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_vit_dp_pcp  # noqa

import os as _rsi_mtpcache_os
if _rsi_mtpcache_os.environ.get("RSI_PREFILL_MTP_CACHE_ONLY", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_prefill_mtp_cache_only  # noqa

import os as _rsi_zerogc_os
if _rsi_zerogc_os.environ.get("RSI_ZERO_GC", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_zero_gc  # noqa

import os as _rsi_int8fc1_os
if _rsi_int8fc1_os.environ.get("RSI_INT8_FLASHCOMM1", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_int8_flashcomm1  # noqa

if _rsi_os.environ.get("RSI_P2P_HCCS", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_p2p_hccs  # noqa: F401

import os as _rsi_qsasp_os
if _rsi_qsasp_os.environ.get("RSI_QSA_QUERY_SP", "0") == "1" or _rsi_qsasp_os.environ.get("RSI_QSA_INDEXER_SP", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_qsa_sp  # noqa

import os as _rsi_moefast_os
if _rsi_moefast_os.environ.get("RSI_MOE_SP_FAST", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_moe_sp_fast  # noqa

if _rsi_os.environ.get("RSI_MM_EMBED_MERGE_FAST", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_mm_embed_merge  # noqa: F401

if _rsi_os.environ.get("RSI_QSA_PREAG_QUANT", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_qsa_preag_quant  # noqa: F401

if _rsi_os.environ.get("RSI_ASCENDC_PLE_CONV", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_ple_conv  # noqa: F401

if _rsi_os.environ.get("RSI_ASCENDC_TEXTGR", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_textgr_fast  # noqa: F401

if _rsi_os.environ.get("RSI_ASCENDC_FAST_TRITON", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_fast_triton  # noqa: F401

if _rsi_os.environ.get("RSI_NUMA_BIND", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_numa_bind  # noqa: F401

if _rsi_os.environ.get("RSI_PRE_FWD_OPT", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_pre_forward_opt  # noqa: F401

if _rsi_os.environ.get("RSI_GDN_W8A8", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_gdn_w8a8  # noqa

if _rsi_os.environ.get("RSI_GDN_PARALLEL_PREFIX", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_gdn_parallel_prefix  # noqa: F401

if _rsi_os.environ.get("RSI_MOE_ROUND_ROBIN_EP", "0") == "1":
    import vllm_ascend.patch.worker.patch_rsi_moe_balanced_ep  # noqa: F401

if (
    _rsi_os.environ.get("RSI_MAMBA_SYNC_OPT", "0") == "1"
    or _rsi_os.environ.get("RSI_GDN_META_REUSE", "0") == "1"
    or _rsi_os.environ.get("RSI_UPDATABLE_GRAPH_OPT", "0") == "1"
    or _rsi_os.environ.get("RSI_LM_HEAD_W8A8", "0") == "1"
    or _rsi_os.environ.get("RSI_MERGED_SE_ROUTER_GEMM", "0") == "1"
):
    import vllm_ascend.patch.worker.patch_rsi_mallm_backbone_opt  # noqa: F401
