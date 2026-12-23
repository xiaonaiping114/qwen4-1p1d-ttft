#include <cstdint>
#include "acl/acl.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "../op_kernel/rsi_ops_tiling.h"
#include "ops.h"
#include "rsi_async_dispatch.h"

extern "C" void rsi_qsa_pack_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* blockIndices,
    uint8_t* queryPositions,
    uint8_t* seqLengths,
    uint8_t* tokenToReq,
    uint8_t* output,
    uint32_t rows,
    uint32_t numRequests,
    uint32_t blockTopk,
    uint32_t compressRatio,
    uint32_t outputWidth,
    uint32_t alignedWidth,
    uint32_t strideBlocksRow,
    uint32_t strideSeqLens,
    uint32_t strideOutputRow,
    uint32_t usedCoreNum,
    uint32_t qpIsInt64);

extern "C" void rsi_vit_qkv_rope_pad128_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qkvIn,
    uint8_t* cosIn,
    uint8_t* sinIn,
    uint8_t* qPadOut,
    uint8_t* kPadOut,
    uint8_t* vPadOut,
    uint32_t seqLen,
    uint32_t numHeads,
    uint32_t usedCoreNum);

extern "C" void rsi_vit_unpad128_to_72_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* inPad,
    uint8_t* outPacked,
    uint32_t totalHeads,
    uint32_t usedCoreNum);

extern "C" void rsi_store_qsa_rows_bf16_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* cacheAddr,
    uint8_t* slotsAddr,
    uint8_t* rowsAddr,
    uint32_t numRows,
    uint32_t width,
    uint32_t pageSize,
    uint32_t numBlocks,
    uint64_t cacheBlockStride,
    uint64_t cacheTokStride,
    uint64_t rowsRowStride,
    uint32_t slotsIsInt64,
    uint32_t usedCoreNum);

extern "C" void rsi_hc_combine_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* residual,
    uint8_t* blockInput,
    uint8_t* scale,
    uint8_t* injectionFp32,
    uint8_t* output,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t usedCoreNum,
    uint32_t isInt8Fused);

extern "C" void rsi_pack_int8_scale_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qInt8,
    uint8_t* scaleFp32,
    uint8_t* packedOut,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t usedCoreNum);

extern "C" void rsi_dequant_packed_int8_scale_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* packedIn,
    uint8_t* outBf16,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t usedCoreNum);

extern "C" void rsi_dequant_per_row_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qIn,
    uint8_t* scaleIn,
    uint8_t* outBf16,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t usedCoreNum);

extern "C" void rsi_pack_moe_sp_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qInt8,
    uint8_t* scaleFp32,
    uint8_t* weightsFp32,
    uint8_t* idsInt32,
    uint8_t* packedOut,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t topk,
    uint32_t includeQ,
    uint32_t usedCoreNum);

extern "C" void rsi_unpack_moe_sp_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* packedIn,
    uint8_t* qOut,
    uint8_t* scaleOut,
    uint8_t* weightsOut,
    uint8_t* idsOut,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t topk,
    uint32_t includeQ,
    uint32_t usedCoreNum);

extern "C" void rsi_qsa_gate_sigmoid_mul_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* attnOut,
    uint8_t* gate,
    uint8_t* output,
    uint64_t totalElems,
    uint32_t tileElems,
    uint32_t usedCoreNum);

extern "C" void rsi_ple_conv_prefill_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* stateIn,
    uint8_t* wIn,
    uint8_t* outBf16,
    uint8_t* stateIdxIn,
    uint8_t* qslIn,
    uint8_t* hasInitIn,
    uint32_t totalRows,
    uint32_t channels,
    uint64_t stateBs,
    uint64_t stateWs,
    int64_t nullStateId,
    uint32_t stateIdxIsInt64,
    uint32_t dilation,
    uint32_t tSplits,
    uint32_t usedCoreNum);

extern "C" void rsi_hc_combine_norm_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* residual,
    uint8_t* blockOut,
    uint8_t* injectionFp32,
    uint8_t* gammaPlus1Fp32,
    uint8_t* combOut,
    uint8_t* normOut,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    float eps,
    uint32_t hasCombine,
    uint32_t weightShared,
    uint32_t usedCoreNum);

extern "C" void rsi_hc_down_silu_inject_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* downIn,
    uint8_t* actOut,
    uint8_t* injOut,
    uint32_t rows,
    uint32_t strideCols,
    uint32_t lowrank,
    uint32_t hcCount,
    uint32_t hasInject,
    uint32_t usedCoreNum);

extern "C" void rsi_hc_gate_mix_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* gateIn,
    uint8_t* mixedOut,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t usedCoreNum);

extern "C" void rsi_hc_gate_mix_quant_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* gateIn,
    uint8_t* mixedOut,
    uint8_t* qOut,
    uint8_t* scaleOut,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    uint32_t writeBf16,
    uint32_t usedCoreNum);

extern "C" void rsi_dequant_sum_hc_combine_norm_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* residual,
    uint8_t* qRecvIn,
    uint8_t* sRecvIn,
    uint8_t* sharedIn,
    uint8_t* sharedGateIn,
    uint8_t* injectionFp32,
    uint8_t* gammaPlus1Fp32,
    uint8_t* combOut,
    uint8_t* normOut,
    uint32_t worldSize,
    uint32_t rows,
    uint32_t hcCount,
    uint32_t groupDim,
    float eps,
    uint32_t weightShared,
    uint32_t hasSharedGate,
    uint32_t sharedGateStride,
    uint32_t usedCoreNum);

extern "C" void rsi_quant_per_channel_int8_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* scaleIn,
    uint8_t* qOut,
    uint32_t rows,
    uint32_t hiddenSize,
    uint32_t usedCoreNum);

extern "C" void rsi_dequant_sum_4way_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qRecvIn,
    uint8_t* sRecvIn,
    uint8_t* outBf16,
    uint32_t worldSize,
    uint32_t localRows,
    uint32_t hiddenSize,
    uint32_t usedCoreNum);

extern "C" void rsi_shared_expert_gate_add_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* sharedIn,
    uint8_t* gateIn,
    uint8_t* routedIn,
    uint8_t* outBf16,
    uint32_t rows,
    uint32_t width,
    uint32_t sharedStride,
    uint32_t gateStride,
    uint32_t routedStride,
    uint32_t usedCoreNum);

extern "C" void rsi_gdn_projection_prepare_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* mixedQkvzIn,
    uint8_t* mixedBaIn,
    uint8_t* mixedQkvOut,
    uint8_t* bOut,
    uint8_t* aOut,
    uint8_t* coreAttnOut,
    uint32_t rows,
    uint32_t qkvzStride,
    uint32_t baStride,
    uint32_t qkvWidth,
    uint32_t vHeads,
    uint32_t coreWidth,
    uint32_t usedCoreNum);

extern "C" void rsi_gdn_gated_rmsnorm_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* zIn,
    uint8_t* wIn,
    uint8_t* yOut,
    uint32_t tokens,
    uint32_t heads,
    uint32_t headDim,
    uint32_t xTokStride,
    uint32_t zTokStride,
    uint32_t yTokStride,
    float eps,
    uint32_t actId,
    uint32_t wIsFp32,
    uint32_t usedCoreNum);

extern "C" void rsi_moe_mask_weights_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* weightsIn,
    uint8_t* idsIn,
    uint8_t* weightsOut,
    uint32_t totalElems,
    int32_t firstExpert,
    int32_t lastExpert,
    uint32_t usedCoreNum);

extern "C" void rsi_qsa_rmsnorm_mrope_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* xIn,
    uint8_t* wIn,
    uint8_t* cosSinIn,
    uint8_t* posIn,
    uint8_t* yOut,
    uint32_t tokens,
    uint32_t heads,
    uint32_t headDim,
    uint32_t ropeDim,
    uint32_t xTokStride,
    uint32_t xHeadStride,
    uint32_t posAxisStride,
    uint32_t posTokStride,
    int64_t maxPos,
    float eps,
    uint32_t mropeH,
    uint32_t mropeW,
    uint32_t hasMrope,
    uint32_t usedCoreNum);

extern "C" void rsi_mrope_qk_inplace_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* qInOut,
    uint8_t* kInOut,
    uint8_t* cosSinIn,
    uint8_t* posIn,
    uint32_t tokens,
    uint32_t qTokStride,
    uint32_t kTokStride,
    uint32_t nQh,
    uint32_t nKh,
    uint32_t headDim,
    uint32_t ropeDim,
    uint32_t posAxisStride,
    int64_t maxPos,
    uint32_t mropeT,
    uint32_t mropeH,
    uint32_t mropeW,
    uint32_t isInterleaved,
    uint32_t usedCoreNum);

extern "C" void rsi_qsa_compress_norm_mrope_store_custom(
    uint32_t blockDim,
    void* l2Ctrl,
    aclrtStream stream,
    uint8_t* rawKeysIn,
    uint8_t* rawPosIn,
    uint8_t* stateCacheIn,
    uint8_t* ropeCacheIn,
    uint8_t* stateTableIn,
    uint8_t* tokToReqIn,
    uint8_t* qStartLocIn,
    uint8_t* logicalPosIn,
    uint8_t* compSlotsIn,
    uint8_t* normWeightIn,
    uint8_t* rotCacheIn,
    uint8_t* compCacheOut,
    uint32_t numRows,
    uint32_t numStateBlocks,
    uint32_t numReqs,
    uint32_t stateSize,
    uint32_t loadRopePos,
    uint32_t strideRawRow,
    uint32_t strideRawPosRow,
    uint32_t strideStateBlock,
    uint32_t strideStateTok,
    uint32_t strideRopeBlock,
    uint32_t strideRopeTok,
    uint32_t strideStateTableReq,
    uint32_t rotCacheRows,
    uint32_t rotCacheStride,
    uint32_t compStrideBlock,
    uint32_t compStrideTok,
    uint32_t compPageSize,
    uint32_t compNumSlots,
    float normEps,
    uint32_t usedCoreNum);

namespace {

int64_t get_vector_core_num() {
    static int64_t cached = 0;
    if (cached > 0) return cached;
    int32_t devId = -1;
    aclrtGetDevice(&devId);
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(devId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0) {
        cached = cores;
        return cached;
    }
    return 48;
}

}  // namespace

extern void launch_rsi_store_qsa_rows_i64(
    uint32_t blockDim, void* stream, void* cacheAddr, void* slotsAddr, void* rowsAddr,
    uint32_t numRows, uint32_t width, uint32_t pageSize, uint32_t numBlocks,
    uint64_t cacheBlockStride, uint64_t cacheTokStride, uint64_t rowsRowStride, uint32_t slotsIsInt64);

extern void launch_rsi_hc_gate_mix_int8(
    uint32_t blockDim, void* stream, void* normQIn, void* normScaleIn, void* gateIn, void* mixedOut, uint32_t rows);

extern void launch_rsi_decode_textgr_fused(
    uint32_t blockDim, void* stream,
    void* residual, void* blockOut, void* prevInj, void* gammaPlus1Fp32,
    void* wDown, void* wUpPacked, void* wsAddr,
    void* combOut, void* mixedOut, void* injOut,
    uint32_t rows, float eps, uint32_t hasCombine, uint32_t hasInject,
    uint32_t weightShared, uint32_t prevInjIsFp32);

extern void launch_rsi_hc_combine_norm_small(
    uint32_t blockDim, void* stream,
    void* residual, void* blockOut, void* injection, void* gammaPlus1Fp32,
    void* combOut, void* normOut,
    uint32_t rows, uint32_t hcCount, uint32_t groupDim, float eps,
    uint32_t hasCombine, uint32_t weightShared, uint32_t injIsFp32, uint32_t usedCoreNum);

extern void launch_rsi_hc_gate_mix_small(
    uint32_t blockDim, void* stream,
    void* xIn, void* gateIn, void* mixedOut,
    uint32_t rows, uint32_t hcCount, uint32_t groupDim, uint32_t usedCoreNum);

namespace rsi_ascendc {

at::Tensor qsa_pack_torch(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width) {
    TORCH_CHECK(block_indices.is_privateuseone(), "block_indices must be on NPU");
    TORCH_CHECK(block_indices.scalar_type() == at::kInt, "block_indices must be int32");
    TORCH_CHECK(sequence_lengths.scalar_type() == at::kInt, "sequence_lengths must be int32");
    TORCH_CHECK(token_to_req.scalar_type() == at::kInt, "token_to_req must be int32");
    TORCH_CHECK(
        query_positions.scalar_type() == at::kLong || query_positions.scalar_type() == at::kInt,
        "query_positions must be int32 or int64");

    at::Tensor bi = block_indices.is_contiguous() ? block_indices : block_indices.contiguous();
    at::Tensor qp = query_positions.is_contiguous() ? query_positions : query_positions.contiguous();
    at::Tensor sl = sequence_lengths.is_contiguous() ? sequence_lengths : sequence_lengths.contiguous();
    at::Tensor t2r = token_to_req.is_contiguous() ? token_to_req : token_to_req.contiguous();

    int64_t rows = bi.size(0);
    at::Tensor out = at::empty({rows, output_width}, bi.options());
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;

    uint32_t alignedWidth = static_cast<uint32_t>(((output_width + 7) / 8) * 8);
    uint32_t qpIsInt64 = (qp.scalar_type() == at::kLong) ? 1U : 0U;

    rsi_launch_custom_async(
        "rsi_qsa_pack_custom", rsi_qsa_pack_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(bi.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(qp.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sl.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(t2r.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(sl.size(0)),
        static_cast<uint32_t>(block_topk),
        static_cast<uint32_t>(compress_ratio),
        static_cast<uint32_t>(output_width),
        alignedWidth,
        static_cast<uint32_t>(bi.stride(0)),
        static_cast<uint32_t>(sl.stride(0)),
        static_cast<uint32_t>(out.stride(0)),
        usedCores,
        qpIsInt64);

    return out;
}

void qsa_pack_out_torch(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    at::Tensor& out,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width) {
    TORCH_CHECK(block_indices.is_privateuseone(), "block_indices must be on NPU");
    TORCH_CHECK(block_indices.scalar_type() == at::kInt, "block_indices must be int32");
    TORCH_CHECK(sequence_lengths.scalar_type() == at::kInt, "sequence_lengths must be int32");
    TORCH_CHECK(token_to_req.scalar_type() == at::kInt, "token_to_req must be int32");
    TORCH_CHECK(out.scalar_type() == at::kInt, "out must be int32");
    TORCH_CHECK(
        query_positions.scalar_type() == at::kLong || query_positions.scalar_type() == at::kInt,
        "query_positions must be int32 or int64");
    TORCH_CHECK(block_indices.stride(1) == 1 && out.stride(1) == 1, "inner stride must be 1");

    int64_t rows = block_indices.size(0);
    if (rows == 0) return;
    TORCH_CHECK(out.size(0) >= rows && out.size(1) >= output_width, "out too small");

    at::Tensor qp = query_positions.is_contiguous() ? query_positions : query_positions.contiguous();
    at::Tensor t2r = token_to_req.is_contiguous() ? token_to_req : token_to_req.contiguous();
    at::Tensor sl = sequence_lengths;
    int64_t strideSeqLens = sl.dim() >= 1 ? sl.stride(0) : 1;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    uint32_t alignedW = static_cast<uint32_t>(((output_width + 7) / 8) * 8);
    uint32_t qpIsI64 = (qp.scalar_type() == at::kLong) ? 1U : 0U;

    rsi_launch_custom_async(
        "rsi_qsa_pack_custom", rsi_qsa_pack_custom,
        usedCores,
        static_cast<void*>(nullptr),
        reinterpret_cast<uint8_t*>(block_indices.data_ptr()),
        reinterpret_cast<uint8_t*>(qp.data_ptr()),
        reinterpret_cast<uint8_t*>(sl.data_ptr()),
        reinterpret_cast<uint8_t*>(t2r.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(sl.size(0)),
        static_cast<uint32_t>(block_topk),
        static_cast<uint32_t>(compress_ratio),
        static_cast<uint32_t>(output_width),
        alignedW,
        static_cast<uint32_t>(block_indices.stride(0)),
        static_cast<uint32_t>(strideSeqLens),
        static_cast<uint32_t>(out.stride(0)),
        usedCores,
        qpIsI64);
}

static at::Tensor launch_hc_combine_impl(
    const at::Tensor& residual,
    const at::Tensor& block_input,
    const at::Tensor& scale_fp32,
    const at::Tensor& injection,
    int64_t hc_count,
    bool is_int8_fused) {
    TORCH_CHECK(residual.is_privateuseone(), "residual must be on NPU");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(residual.dim() == 2, "residual must be 2D [rows, C*H]");
    int64_t rows = residual.size(0);
    int64_t totalDim = residual.size(1);
    TORCH_CHECK(hc_count > 0 && totalDim % hc_count == 0, "invalid hc_count");
    int64_t groupDim = totalDim / hc_count;
    TORCH_CHECK(groupDim % 16 == 0, "groupDim must be 32B aligned");

    at::Tensor resC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor blkC = block_input.is_contiguous() ? block_input : block_input.contiguous();
    at::Tensor injF = (injection.scalar_type() == at::kFloat && injection.is_contiguous())
                          ? injection
                          : injection.to(at::kFloat).contiguous();
    at::Tensor scaleC = is_int8_fused
                            ? ((scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                                   ? scale_fp32
                                   : scale_fp32.to(at::kFloat).contiguous())
                            : injF;  // dummy valid device ptr when unused

    at::Tensor out = at::empty_like(resC);
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;

    // Pass scalar tiling directly by value: ZERO HBM alloc, ZERO use-after-free, ZERO sync aclrtMemcpy stall!
    rsi_launch_custom_async(
        "rsi_hc_combine_custom", rsi_hc_combine_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(resC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(blkC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(scaleC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(injF.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hc_count),
        static_cast<uint32_t>(groupDim),
        usedCores,
        is_int8_fused ? 1U : 0U);

    return out;
}

at::Tensor hc_combine_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    int64_t hc_count) {
    TORCH_CHECK(block_output.scalar_type() == at::kBFloat16, "block_output must be bfloat16");
    return launch_hc_combine_impl(residual, block_output, injection, injection, hc_count, false);
}

at::Tensor antiquant_hc_combine_torch(
    const at::Tensor& residual,
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& injection,
    int64_t hc_count) {
    TORCH_CHECK(q_int8.scalar_type() == at::kChar, "q_int8 must be int8");
    return launch_hc_combine_impl(residual, q_int8, scale_fp32, injection, hc_count, true);
}

at::Tensor pack_int8_scale_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32) {
    TORCH_CHECK(q_int8.is_privateuseone() && q_int8.scalar_type() == at::kChar && q_int8.dim() == 2,
                "q_int8 must be 2D int8 on NPU");
    int64_t rows = q_int8.size(0);
    int64_t hidden = q_int8.size(1);
    TORCH_CHECK(hidden > 0 && hidden % 32 == 0, "hidden_size must be a multiple of 32");
    at::Tensor qC = q_int8.is_contiguous() ? q_int8 : q_int8.contiguous();
    at::Tensor sC = (scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                        ? scale_fp32.reshape({rows})
                        : scale_fp32.to(at::kFloat).contiguous().reshape({rows});
    at::Tensor out = at::empty({rows, hidden + 32}, qC.options());
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_pack_int8_scale_custom", rsi_pack_int8_scale_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(qC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden),
        usedCores);
    return out;
}

at::Tensor dequant_packed_int8_scale_torch(
    const at::Tensor& packed_int8,
    int64_t hidden_size) {
    TORCH_CHECK(packed_int8.is_privateuseone() && packed_int8.scalar_type() == at::kChar && packed_int8.dim() == 2,
                "packed_int8 must be 2D int8 on NPU");
    TORCH_CHECK(hidden_size > 0 && hidden_size % 32 == 0 && packed_int8.size(1) == hidden_size + 32,
                "invalid packed_int8 shape");
    int64_t rows = packed_int8.size(0);
    at::Tensor pC = packed_int8.is_contiguous() ? packed_int8 : packed_int8.contiguous();
    at::Tensor out = at::empty({rows, hidden_size}, pC.options().dtype(at::kBFloat16));
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_dequant_packed_int8_scale_custom", rsi_dequant_packed_int8_scale_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(pC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden_size),
        usedCores);
    return out;
}

at::Tensor dequant_per_row_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32) {
    TORCH_CHECK(q_int8.is_privateuseone() && q_int8.scalar_type() == at::kChar && q_int8.dim() == 2,
                "q_int8 must be 2D int8 on NPU");
    int64_t rows = q_int8.size(0);
    int64_t hidden = q_int8.size(1);
    TORCH_CHECK(hidden > 0 && hidden % 32 == 0, "hidden_size must be a multiple of 32");
    at::Tensor qC = q_int8.is_contiguous() ? q_int8 : q_int8.contiguous();
    at::Tensor sC = (scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                        ? scale_fp32.reshape({rows})
                        : scale_fp32.to(at::kFloat).contiguous().reshape({rows});
    at::Tensor out = at::empty({rows, hidden}, qC.options().dtype(at::kBFloat16));
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_dequant_per_row_custom", rsi_dequant_per_row_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(qC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden),
        usedCores);
    return out;
}

at::Tensor pack_moe_sp_all_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32) {
    TORCH_CHECK(q_int8.is_privateuseone() && q_int8.scalar_type() == at::kChar && q_int8.dim() == 2,
                "q_int8 must be 2D int8 on NPU");
    int64_t rows = q_int8.size(0);
    int64_t hidden = q_int8.size(1);
    int64_t topk = topk_weights_fp32.size(1);
    TORCH_CHECK(hidden % 32 == 0 && topk > 0 && topk % 8 == 0, "hidden % 32 == 0 and topk % 8 == 0 required");

    at::Tensor qC = q_int8.is_contiguous() ? q_int8 : q_int8.contiguous();
    at::Tensor sC = (scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                        ? scale_fp32.reshape({rows})
                        : scale_fp32.to(at::kFloat).contiguous().reshape({rows});
    at::Tensor wC = (topk_weights_fp32.scalar_type() == at::kFloat && topk_weights_fp32.is_contiguous())
                        ? topk_weights_fp32
                        : topk_weights_fp32.to(at::kFloat).contiguous();
    at::Tensor idC = (topk_ids_int32.scalar_type() == at::kInt && topk_ids_int32.is_contiguous())
                         ? topk_ids_int32
                         : topk_ids_int32.to(at::kInt).contiguous();

    int64_t rowBytes = hidden + 32 + 2 * topk * 4;
    at::Tensor out = at::empty({rows, rowBytes}, qC.options());
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_pack_moe_sp_custom", rsi_pack_moe_sp_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(qC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(wC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(idC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(topk),
        1U,
        usedCores);
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> unpack_moe_sp_all_torch(
    const at::Tensor& packed_int8,
    int64_t hidden_size,
    int64_t topk) {
    TORCH_CHECK(packed_int8.is_privateuseone() && packed_int8.scalar_type() == at::kChar && packed_int8.dim() == 2,
                "packed_int8 must be 2D int8 on NPU");
    TORCH_CHECK(hidden_size % 32 == 0 && topk > 0 && topk % 8 == 0, "invalid hidden_size or topk");
    int64_t rows = packed_int8.size(0);
    TORCH_CHECK(packed_int8.size(1) == hidden_size + 32 + 2 * topk * 4, "packed_int8 rowBytes mismatch");

    at::Tensor pC = packed_int8.is_contiguous() ? packed_int8 : packed_int8.contiguous();
    at::Tensor qOut = at::empty({rows, hidden_size}, pC.options().dtype(at::kChar));
    at::Tensor sOut = at::empty({rows}, pC.options().dtype(at::kFloat));
    at::Tensor wOut = at::empty({rows, topk}, pC.options().dtype(at::kFloat));
    at::Tensor idOut = at::empty({rows, topk}, pC.options().dtype(at::kInt));
    if (rows == 0) return {qOut, sOut, wOut, idOut};

    int64_t numGroups = (rows + 7) / 8;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numGroups < availCores ? numGroups : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_unpack_moe_sp_custom", rsi_unpack_moe_sp_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(pC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(qOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(wOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(idOut.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden_size),
        static_cast<uint32_t>(topk),
        1U,
        usedCores);
    return {qOut, sOut, wOut, idOut};
}

at::Tensor pack_moe_meta_torch(
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32) {
    int64_t rows = topk_weights_fp32.size(0);
    int64_t topk = topk_weights_fp32.size(1);
    TORCH_CHECK(topk > 0 && topk % 8 == 0, "topk % 8 == 0 required");

    at::Tensor sC = (scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                        ? scale_fp32.reshape({rows})
                        : scale_fp32.to(at::kFloat).contiguous().reshape({rows});
    at::Tensor wC = (topk_weights_fp32.scalar_type() == at::kFloat && topk_weights_fp32.is_contiguous())
                        ? topk_weights_fp32
                        : topk_weights_fp32.to(at::kFloat).contiguous();
    at::Tensor idC = (topk_ids_int32.scalar_type() == at::kInt && topk_ids_int32.is_contiguous())
                         ? topk_ids_int32
                         : topk_ids_int32.to(at::kInt).contiguous();

    int64_t rowBytes = 32 + 2 * topk * 4;
    at::Tensor out = at::empty({rows, rowBytes}, sC.options().dtype(at::kChar));
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_pack_moe_sp_custom", rsi_pack_moe_sp_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),  // unused when includeQ=0
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(wC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(idC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        0U,
        static_cast<uint32_t>(topk),
        0U,
        usedCores);
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> unpack_moe_meta_torch(
    const at::Tensor& packed_int8,
    int64_t topk) {
    TORCH_CHECK(packed_int8.is_privateuseone() && packed_int8.scalar_type() == at::kChar && packed_int8.dim() == 2,
                "packed_int8 must be 2D int8 on NPU");
    TORCH_CHECK(topk > 0 && topk % 8 == 0, "topk % 8 == 0 required");
    int64_t rows = packed_int8.size(0);
    TORCH_CHECK(packed_int8.size(1) == 32 + 2 * topk * 4, "packed_int8 rowBytes mismatch");

    at::Tensor pC = packed_int8.is_contiguous() ? packed_int8 : packed_int8.contiguous();
    at::Tensor sOut = at::empty({rows}, pC.options().dtype(at::kFloat));
    at::Tensor wOut = at::empty({rows, topk}, pC.options().dtype(at::kFloat));
    at::Tensor idOut = at::empty({rows, topk}, pC.options().dtype(at::kInt));
    if (rows == 0) return {sOut, wOut, idOut};

    int64_t numGroups = (rows + 7) / 8;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numGroups < availCores ? numGroups : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_unpack_moe_sp_custom", rsi_unpack_moe_sp_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(pC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sOut.mutable_data_ptr()),  // unused when includeQ=0
        reinterpret_cast<uint8_t*>(sOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(wOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(idOut.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        0U,
        static_cast<uint32_t>(topk),
        0U,
        usedCores);
    return {sOut, wOut, idOut};
}

at::Tensor qsa_gate_sigmoid_mul_torch(
    const at::Tensor& attn_out,
    const at::Tensor& gate) {
    TORCH_CHECK(attn_out.is_privateuseone() && attn_out.scalar_type() == at::kBFloat16,
                "attn_out must be bfloat16 on NPU");
    TORCH_CHECK(gate.is_privateuseone() && gate.scalar_type() == at::kBFloat16,
                "gate must be bfloat16 on NPU");
    TORCH_CHECK(attn_out.numel() == gate.numel() && attn_out.numel() % 16 == 0,
                "numel must match and be multiple of 16");
    at::Tensor aC = attn_out.is_contiguous() ? attn_out : attn_out.contiguous();
    at::Tensor gC = gate.is_contiguous() ? gate : gate.contiguous();
    at::Tensor out = at::empty_like(aC);
    int64_t total = aC.numel();
    if (total == 0) return out;

    const uint32_t tileElems = 4096U;
    int64_t numTiles = (total + tileElems - 1) / tileElems;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numTiles < availCores ? numTiles : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_qsa_gate_sigmoid_mul_custom", rsi_qsa_gate_sigmoid_mul_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(aC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(gC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint64_t>(total),
        tileElems,
        usedCores);
    return out;
}

void ple_conv_prefill_torch(
    const at::Tensor& inputs,
    const at::Tensor& conv_state,
    const at::Tensor& weights_by_tap,
    at::Tensor& residual,
    const at::Tensor& state_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& has_initial_states,
    int64_t null_state_id,
    int64_t dilation) {
    TORCH_CHECK(inputs.is_privateuseone() && inputs.scalar_type() == at::kBFloat16 && inputs.dim() == 2,
                "inputs must be 2D bfloat16 on NPU");
    TORCH_CHECK(residual.is_privateuseone() && residual.scalar_type() == at::kBFloat16 && residual.is_contiguous(),
                "residual must be contiguous bfloat16 on NPU");
    TORCH_CHECK(conv_state.is_privateuseone() && conv_state.scalar_type() == at::kBFloat16 && conv_state.stride(2) == 1,
                "conv_state must be bfloat16 with channel stride 1");
    int64_t T = inputs.size(0);
    int64_t C = inputs.size(1);
    TORCH_CHECK(C > 0 && C % 1024 == 0, "C must be a multiple of 1024");
    if (T == 0) return;

    at::Tensor xC = inputs.is_contiguous() ? inputs : inputs.contiguous();
    at::Tensor wC = weights_by_tap.is_contiguous() ? weights_by_tap : weights_by_tap.contiguous();
    at::Tensor sidC = state_indices.is_contiguous() ? state_indices : state_indices.contiguous();
    at::Tensor qslC = (query_start_loc.scalar_type() == at::kInt && query_start_loc.is_contiguous())
                          ? query_start_loc
                          : query_start_loc.to(at::kInt).contiguous();
    at::Tensor hiC = (has_initial_states.scalar_type() == at::kBool || has_initial_states.scalar_type() == at::kByte)
                         ? (has_initial_states.is_contiguous() ? has_initial_states : has_initial_states.contiguous())
                         : has_initial_states.to(at::kByte).contiguous();

    uint32_t stateIdxIsInt64 = (sidC.scalar_type() == at::kLong) ? 1U : 0U;
    int64_t numCTiles = C / 1024;
    int64_t availCores = get_vector_core_num();
    uint32_t tSplits = 1U;
    if (T >= 512 && numCTiles < availCores) {
        tSplits = static_cast<uint32_t>((availCores + numCTiles - 1) / numCTiles);
        if (tSplits < 1U) tSplits = 1U;
        if (tSplits > 12U) tSplits = 12U;
    }
    int64_t totalWork = numCTiles * static_cast<int64_t>(tSplits);
    uint32_t usedCores = static_cast<uint32_t>(totalWork < availCores ? totalWork : availCores);
    if (usedCores == 0) usedCores = 1;

    rsi_launch_custom_async(
        "rsi_ple_conv_prefill_custom", rsi_ple_conv_prefill_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(xC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(conv_state.data_ptr()),
        reinterpret_cast<uint8_t*>(wC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(residual.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sidC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(qslC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(hiC.mutable_data_ptr()),
        static_cast<uint32_t>(T),
        static_cast<uint32_t>(C),
        static_cast<uint64_t>(conv_state.stride(0)),
        static_cast<uint64_t>(conv_state.stride(1)),
        null_state_id,
        stateIdxIsInt64,
        static_cast<uint32_t>(dilation),
        tSplits,
        usedCores);
}

std::tuple<at::Tensor, at::Tensor> hc_combine_norm_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_combine) {
    TORCH_CHECK(residual.is_privateuseone() && residual.scalar_type() == at::kBFloat16 && residual.dim() == 2,
                "residual must be 2D bfloat16 on NPU");
    int64_t rows = residual.size(0);
    int64_t totalDim = residual.size(1);
    TORCH_CHECK(hc_count > 0 && totalDim % hc_count == 0, "invalid hc_count");
    int64_t groupDim = totalDim / hc_count;
    TORCH_CHECK(groupDim % 16 == 0, "groupDim must be 32B aligned");

    at::Tensor resC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor gammaC = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                            ? gamma_plus_1
                            : gamma_plus_1.to(at::kFloat).contiguous();
    uint32_t weightShared = (gammaC.numel() == groupDim) ? 1U : 0U;

    at::Tensor blkC = has_combine
                          ? (block_output.is_contiguous() ? block_output : block_output.contiguous())
                          : resC;
    at::Tensor combOut = has_combine ? at::empty_like(resC) : resC;
    at::Tensor normOut = at::empty_like(resC);
    if (rows == 0) return {combOut, normOut};

    int64_t availCores = get_vector_core_num();
    // Small-T Decode fast-path: native BF16/FP32 injection (ZERO Cast op!) + (row, hc)-parallel across 48 AIVs!
    if (rows <= 12 && (rows * hc_count) <= 48 &&
        (!has_combine || injection.scalar_type() == at::kBFloat16 || injection.scalar_type() == at::kFloat)) {
        at::Tensor injC = has_combine
                              ? (injection.is_contiguous() ? injection : injection.contiguous())
                              : gammaC;
        uint32_t injIsFp32 = (has_combine && injC.scalar_type() == at::kFloat) ? 1U : 0U;
        int64_t totalTasks = rows * hc_count;
        uint32_t usedSmall = static_cast<uint32_t>(totalTasks < availCores ? totalTasks : availCores);
        if (usedSmall == 0) usedSmall = 1;
        rsi_launch_async(
            "launch_rsi_hc_combine_norm_small",
            launch_rsi_hc_combine_norm_small,
            usedSmall,
            resC.data_ptr(),
            blkC.data_ptr(),
            injC.data_ptr(),
            gammaC.data_ptr(),
            combOut.data_ptr(),
            normOut.data_ptr(),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(hc_count),
            static_cast<uint32_t>(groupDim),
            static_cast<float>(eps),
            has_combine ? 1U : 0U,
            weightShared,
            injIsFp32,
            usedSmall);
        return {combOut, normOut};
    }

    at::Tensor injF = has_combine
                          ? ((injection.scalar_type() == at::kFloat && injection.is_contiguous())
                                 ? injection
                                 : injection.to(at::kFloat).contiguous())
                          : gammaC;

    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;

    rsi_launch_custom_async(
        "rsi_hc_combine_norm_custom", rsi_hc_combine_norm_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(resC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(blkC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(injF.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(gammaC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(combOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(normOut.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hc_count),
        static_cast<uint32_t>(groupDim),
        static_cast<float>(eps),
        has_combine ? 1U : 0U,
        weightShared,
        usedCores);
    return {combOut, normOut};
}

std::tuple<at::Tensor, at::Tensor> hc_down_silu_inject_torch(
    const at::Tensor& down,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject) {
    TORCH_CHECK(down.is_privateuseone() && down.scalar_type() == at::kBFloat16 && down.dim() == 2,
                "down must be 2D bfloat16 on NPU");
    int64_t rows = down.size(0);
    int64_t strideCols = down.size(1);
    TORCH_CHECK(strideCols % 16 == 0 && lowrank % 16 == 0, "strideCols and lowrank must be 16-aligned");
    TORCH_CHECK(strideCols >= lowrank + (has_inject ? hc_count : 0), "strideCols too small");

    at::Tensor downC = down.is_contiguous() ? down : down.contiguous();
    at::Tensor actOut = at::empty({rows, lowrank}, downC.options());
    at::Tensor injOut = at::empty({rows, hc_count}, downC.options());
    if (rows == 0) return {actOut, injOut};

    int64_t numBlocks = (rows + 15) / 16;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numBlocks < availCores ? numBlocks : availCores);
    if (usedCores == 0) usedCores = 1;

    rsi_launch_custom_async(
        "rsi_hc_down_silu_inject_custom", rsi_hc_down_silu_inject_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(downC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(actOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(injOut.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(strideCols),
        static_cast<uint32_t>(lowrank),
        static_cast<uint32_t>(hc_count),
        has_inject ? 1U : 0U,
        usedCores);
    return {actOut, injOut};
}

at::Tensor hc_gate_mix_int8_torch(
    const at::Tensor& norm_q,
    const at::Tensor& norm_scale,
    const at::Tensor& gate,
    int64_t hc_count) {
    TORCH_CHECK(norm_q.is_privateuseone() && norm_scale.is_privateuseone() && gate.is_privateuseone(),
                "hc_gate_mix_int8: NPU tensors required");
    TORCH_CHECK(norm_q.scalar_type() == at::kChar && norm_scale.scalar_type() == at::kFloat && gate.scalar_type() == at::kBFloat16,
                "hc_gate_mix_int8: expected int8 norm_q, float32 norm_scale, bf16 gate");
    TORCH_CHECK(hc_count == 4 && norm_q.size(1) == 8192 && gate.size(1) == 8192,
                "hc_gate_mix_int8: fast4 expects hc_count=4, cols=8192");
    at::Tensor qC = norm_q.is_contiguous() ? norm_q : norm_q.contiguous();
    at::Tensor sC = norm_scale.is_contiguous() ? norm_scale : norm_scale.contiguous();
    at::Tensor gC = gate.is_contiguous() ? gate : gate.contiguous();
    int64_t rows = qC.size(0);
    at::Tensor out = at::empty({rows, 2048}, gC.options());
    if (rows == 0) return out;
    rsi_launch_async("launch_rsi_hc_gate_mix_int8", launch_rsi_hc_gate_mix_int8, 48U, qC.data_ptr(), sC.data_ptr(), gC.data_ptr(), out.data_ptr(), static_cast<uint32_t>(rows));
    return out;
}

at::Tensor hc_gate_mix_torch(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "x must be 2D bfloat16 on NPU");
    TORCH_CHECK(gate.is_privateuseone() && gate.scalar_type() == at::kBFloat16 && gate.sizes() == x.sizes(),
                "gate must match x");
    int64_t rows = x.size(0);
    int64_t totalDim = x.size(1);
    TORCH_CHECK(hc_count > 0 && totalDim % hc_count == 0, "invalid hc_count");
    int64_t groupDim = totalDim / hc_count;
    TORCH_CHECK(groupDim % 16 == 0, "groupDim must be 32B aligned");

    at::Tensor xC = x.is_contiguous() ? x : x.contiguous();
    at::Tensor gC = gate.is_contiguous() ? gate : gate.contiguous();
    at::Tensor out = at::empty({rows, groupDim}, xC.options());
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    if (false && rows <= 24 && (groupDim % 256) == 0) {
        int64_t totalTasks = rows * (groupDim / 256);
        uint32_t usedSmall = static_cast<uint32_t>(totalTasks < availCores ? totalTasks : availCores);
        if (usedSmall == 0) usedSmall = 1;
        rsi_launch_async(
            "launch_rsi_hc_gate_mix_small",
            launch_rsi_hc_gate_mix_small,
            usedSmall,
            xC.data_ptr(),
            gC.data_ptr(),
            out.data_ptr(),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(hc_count),
            static_cast<uint32_t>(groupDim),
            usedSmall);
        return out;
    }
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;

    rsi_launch_custom_async(
        "rsi_hc_gate_mix_custom", rsi_hc_gate_mix_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(xC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(gC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hc_count),
        static_cast<uint32_t>(groupDim),
        usedCores);
    return out;
}

at::Tensor quant_per_channel_int8_torch(
    const at::Tensor& x,
    const at::Tensor& scale_fp32) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == at::kBFloat16 && x.dim() == 2,
                "x must be 2D bfloat16 on NPU");
    int64_t rows = x.size(0);
    int64_t hidden = x.size(1);
    TORCH_CHECK(hidden > 0 && hidden % 32 == 0, "hidden_size must be a multiple of 32");
    at::Tensor xC = x.is_contiguous() ? x : x.contiguous();
    at::Tensor sC = (scale_fp32.scalar_type() == at::kFloat && scale_fp32.is_contiguous())
                        ? scale_fp32.reshape({hidden})
                        : scale_fp32.to(at::kFloat).contiguous().reshape({hidden});
    at::Tensor out = at::empty({rows, hidden}, xC.options().dtype(at::kChar));
    if (rows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_quant_per_channel_int8_custom", rsi_quant_per_channel_int8_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(xC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hidden),
        usedCores);
    return out;
}

at::Tensor dequant_sum_4way_torch(
    const at::Tensor& q_recv,
    const at::Tensor& s_recv) {
    TORCH_CHECK(q_recv.is_privateuseone() && q_recv.scalar_type() == at::kChar && q_recv.dim() == 3,
                "q_recv must be 3D [ws, local_rows, hidden] int8 on NPU");
    int64_t ws = q_recv.size(0);
    int64_t localRows = q_recv.size(1);
    int64_t hidden = q_recv.size(2);
    TORCH_CHECK(ws >= 1 && ws <= 8 && hidden > 0 && hidden % 32 == 0,
                "ws in [1,8] and hidden % 32 == 0 required");
    at::Tensor qC = q_recv.is_contiguous() ? q_recv : q_recv.contiguous();
    at::Tensor sC = (s_recv.scalar_type() == at::kFloat && s_recv.is_contiguous())
                        ? s_recv.reshape({ws, localRows})
                        : s_recv.to(at::kFloat).contiguous().reshape({ws, localRows});
    at::Tensor out = at::empty({localRows, hidden}, qC.options().dtype(at::kBFloat16));
    if (localRows == 0) return out;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(localRows < availCores ? localRows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_dequant_sum_4way_custom", rsi_dequant_sum_4way_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(qC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sC.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(ws),
        static_cast<uint32_t>(localRows),
        static_cast<uint32_t>(hidden),
        usedCores);
    return out;
}

at::Tensor shared_expert_gate_add_torch(
    const at::Tensor& shared,
    const at::Tensor& gate,
    const at::Tensor& routed) {
    TORCH_CHECK(shared.is_privateuseone() && shared.scalar_type() == at::kBFloat16 && shared.dim() == 2,
                "shared must be 2D bfloat16 on NPU");
    int64_t rows = shared.size(0);
    int64_t width = shared.size(1);
    TORCH_CHECK(width > 0 && width % 16 == 0, "width must be 16-aligned");
    at::Tensor out = at::empty({rows, width}, shared.options());
    if (rows == 0) return out;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_shared_expert_gate_add_custom", rsi_shared_expert_gate_add_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(shared.data_ptr()),
        reinterpret_cast<uint8_t*>(gate.data_ptr()),
        reinterpret_cast<uint8_t*>(routed.data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(shared.stride(0)),
        static_cast<uint32_t>(gate.stride(0)),
        static_cast<uint32_t>(routed.stride(0)),
        usedCores);
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_torch(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim) {
    TORCH_CHECK(mixed_qkvz.is_privateuseone() && mixed_qkvz.scalar_type() == at::kBFloat16 && mixed_qkvz.dim() == 2,
                "mixed_qkvz must be 2D bfloat16 on NPU");
    int64_t rows = mixed_qkvz.size(0);
    int64_t coreWidth = num_v_heads * head_v_dim;
    at::Tensor mixed_qkv = at::empty({rows, qkv_width}, mixed_qkvz.options());
    at::Tensor b = at::empty({rows, num_v_heads}, mixed_ba.options());
    at::Tensor a = at::empty({rows, num_v_heads}, mixed_ba.options());
    at::Tensor core_out = at::empty({rows, num_v_heads, head_v_dim}, mixed_qkvz.options());
    if (rows == 0) return {mixed_qkv, b, a, core_out};
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_gdn_projection_prepare_custom", rsi_gdn_projection_prepare_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed_ba.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed_qkv.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(b.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(a.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(core_out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(mixed_qkvz.stride(0)),
        static_cast<uint32_t>(mixed_ba.stride(0)),
        static_cast<uint32_t>(qkv_width),
        static_cast<uint32_t>(num_v_heads),
        static_cast<uint32_t>(coreWidth),
        usedCores);
    return {mixed_qkv, b, a, core_out};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_inplace_torch(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    at::Tensor& core_attn_out,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim) {
    TORCH_CHECK(mixed_qkvz.is_privateuseone() && mixed_qkvz.scalar_type() == at::kBFloat16 && mixed_qkvz.dim() == 2,
                "mixed_qkvz must be 2D bfloat16 on NPU");
    TORCH_CHECK(core_attn_out.is_privateuseone() && core_attn_out.is_contiguous() && core_attn_out.scalar_type() == at::kBFloat16,
                "core_attn_out must be contiguous bfloat16 on NPU");
    int64_t rows = mixed_qkvz.size(0);
    int64_t coreWidth = num_v_heads * head_v_dim;
    at::Tensor mixed_qkv = at::empty({rows, qkv_width}, mixed_qkvz.options());
    at::Tensor b = at::empty({rows, num_v_heads}, mixed_ba.options());
    at::Tensor a = at::empty({rows, num_v_heads}, mixed_ba.options());
    if (rows == 0) return {mixed_qkv, b, a};
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_gdn_projection_prepare_custom", rsi_gdn_projection_prepare_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed_ba.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed_qkv.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(b.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(a.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(core_attn_out.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(mixed_qkvz.stride(0)),
        static_cast<uint32_t>(mixed_ba.stride(0)),
        static_cast<uint32_t>(qkv_width),
        static_cast<uint32_t>(num_v_heads),
        static_cast<uint32_t>(coreWidth),
        usedCores);
    return {mixed_qkv, b, a};
}

at::Tensor gdn_gated_rmsnorm_torch(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    double eps,
    int64_t act_id) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == at::kBFloat16 && x.dim() == 3,
                "x must be 3D [T, H, D] bfloat16 on NPU");
    TORCH_CHECK(z.is_privateuseone() && z.scalar_type() == at::kBFloat16 && z.sizes() == x.sizes(),
                "z must match x shape");
    int64_t tokens = x.size(0);
    int64_t heads = x.size(1);
    int64_t headDim = x.size(2);
    at::Tensor wC = weight.is_contiguous() ? weight : weight.contiguous();
    uint32_t wIsFp32 = (wC.scalar_type() == at::kFloat) ? 1U : 0U;
    at::Tensor y = at::empty({tokens, heads, headDim}, x.options());
    if (tokens == 0) return y;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(tokens < availCores ? tokens : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_gdn_gated_rmsnorm_custom", rsi_gdn_gated_rmsnorm_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(z.data_ptr()),
        reinterpret_cast<uint8_t*>(wC.data_ptr()),
        reinterpret_cast<uint8_t*>(y.mutable_data_ptr()),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(heads),
        static_cast<uint32_t>(headDim),
        static_cast<uint32_t>(x.stride(0)),
        static_cast<uint32_t>(z.stride(0)),
        static_cast<uint32_t>(y.stride(0)),
        static_cast<float>(eps),
        static_cast<uint32_t>(act_id),
        wIsFp32,
        usedCores);
    return y;
}

at::Tensor moe_mask_weights_torch(
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t first_expert,
    int64_t last_expert) {
    TORCH_CHECK(topk_weights.is_privateuseone() && topk_weights.scalar_type() == at::kFloat,
                "topk_weights must be float32 on NPU");
    TORCH_CHECK(topk_ids.is_privateuseone() && topk_ids.sizes() == topk_weights.sizes(),
                "topk_ids must match topk_weights");
    at::Tensor wC = topk_weights.is_contiguous() ? topk_weights : topk_weights.contiguous();
    at::Tensor idC = (topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous())
                         ? topk_ids
                         : topk_ids.to(at::kInt).contiguous();
    at::Tensor out = at::empty_like(wC);
    int64_t total = wC.numel();
    if (total == 0) return out;
    int64_t blocks = (total + 7) / 8;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(blocks < availCores ? blocks : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_moe_mask_weights_custom", rsi_moe_mask_weights_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(wC.data_ptr()),
        reinterpret_cast<uint8_t*>(idC.data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(total),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(last_expert),
        usedCores);
    return out;
}

at::Tensor qsa_rmsnorm_mrope_torch(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    double eps,
    int64_t rope_dim,
    int64_t mrope_h,
    int64_t mrope_w) {
    TORCH_CHECK(x.is_privateuseone() && x.scalar_type() == at::kBFloat16 && x.dim() == 3,
                "x must be 3D bfloat16 on NPU");
    TORCH_CHECK(weight.is_privateuseone() && weight.scalar_type() == at::kBFloat16 && weight.dim() == 1,
                "weight must be 1D bfloat16 on NPU");
    TORCH_CHECK(cos_sin.is_privateuseone() && cos_sin.scalar_type() == at::kBFloat16 && cos_sin.dim() == 2,
                "cos_sin must be 2D bfloat16 on NPU");
    int64_t tokens = x.size(0);
    int64_t heads = x.size(1);
    int64_t headDim = x.size(2);
    at::Tensor wC = weight.is_contiguous() ? weight : weight.contiguous();
    at::Tensor csC = cos_sin.is_contiguous() ? cos_sin : cos_sin.contiguous();
    at::Tensor posC = (positions.scalar_type() == at::kLong && positions.is_contiguous())
                          ? positions
                          : positions.to(at::kLong).contiguous();
    uint32_t hasMrope = (posC.dim() == 2) ? 1U : 0U;
    uint32_t posAxisStride = hasMrope ? static_cast<uint32_t>(posC.stride(0)) : 0U;
    uint32_t posTokStride = static_cast<uint32_t>(posC.stride(-1));
    at::Tensor y = at::empty({tokens, heads, headDim}, x.options());
    if (tokens == 0) return y;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(tokens < availCores ? tokens : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_qsa_rmsnorm_mrope_custom", rsi_qsa_rmsnorm_mrope_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(wC.data_ptr()),
        reinterpret_cast<uint8_t*>(csC.data_ptr()),
        reinterpret_cast<uint8_t*>(posC.data_ptr()),
        reinterpret_cast<uint8_t*>(y.mutable_data_ptr()),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(heads),
        static_cast<uint32_t>(headDim),
        static_cast<uint32_t>(rope_dim),
        static_cast<uint32_t>(x.stride(0)),
        static_cast<uint32_t>(x.stride(1)),
        posAxisStride,
        posTokStride,
        static_cast<int64_t>(csC.size(0) - 1),
        static_cast<float>(eps),
        static_cast<uint32_t>(mrope_h),
        static_cast<uint32_t>(mrope_w),
        hasMrope,
        usedCores);
    return y;
}

void mrope_qk_inplace_torch(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    int64_t head_size,
    int64_t rotary_dim,
    int64_t mrope_t,
    int64_t mrope_h,
    int64_t mrope_w,
    bool is_interleaved) {
    TORCH_CHECK(q.is_privateuseone() && q.scalar_type() == at::kBFloat16 && q.dim() == 2,
                "q must be 2D bfloat16 on NPU");
    TORCH_CHECK(k.is_privateuseone() && k.scalar_type() == at::kBFloat16 && k.dim() == 2,
                "k must be 2D bfloat16 on NPU");
    TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3, "positions must be [3, T]");
    int64_t tokens = q.size(0);
    if (tokens == 0) return;
    int64_t nQh = q.size(1) / head_size;
    int64_t nKh = k.size(1) / head_size;
    at::Tensor csC = cos_sin_cache.is_contiguous() ? cos_sin_cache : cos_sin_cache.contiguous();
    at::Tensor posC = (positions.scalar_type() == at::kLong && positions.is_contiguous())
                          ? positions
                          : positions.to(at::kLong).contiguous();
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(tokens < availCores ? tokens : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_mrope_qk_inplace_custom", rsi_mrope_qk_inplace_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(q.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(k.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(csC.data_ptr()),
        reinterpret_cast<uint8_t*>(posC.data_ptr()),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(q.stride(0)),
        static_cast<uint32_t>(k.stride(0)),
        static_cast<uint32_t>(nQh),
        static_cast<uint32_t>(nKh),
        static_cast<uint32_t>(head_size),
        static_cast<uint32_t>(rotary_dim),
        static_cast<uint32_t>(posC.stride(0)),
        static_cast<int64_t>(csC.size(0) - 1),
        static_cast<uint32_t>(mrope_t),
        static_cast<uint32_t>(mrope_h),
        static_cast<uint32_t>(mrope_w),
        is_interleaved ? 1U : 0U,
        usedCores);
}

void qsa_compress_norm_mrope_store_torch(
    const at::Tensor& raw_keys,
    const at::Tensor& raw_positions,
    const at::Tensor& state_cache,
    const at::Tensor& rope_cache,
    const at::Tensor& state_table,
    const at::Tensor& token_to_req,
    const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions,
    const at::Tensor& compressed_slots,
    const at::Tensor& norm_weight,
    const at::Tensor& rotary_cache,
    at::Tensor& compressed_cache,
    bool load_rope_positions,
    double norm_eps) {
    int64_t numRows = token_to_req.numel();
    if (numRows == 0) return;
    int64_t numReqs = query_start_loc.numel() - 1;
    at::Tensor stTbl = (state_table.scalar_type() == at::kInt && state_table.is_contiguous())
                           ? state_table
                           : state_table.to(at::kInt).contiguous();
    at::Tensor t2r = (token_to_req.scalar_type() == at::kInt && token_to_req.is_contiguous())
                         ? token_to_req
                         : token_to_req.to(at::kInt).contiguous();
    at::Tensor qsl = (query_start_loc.scalar_type() == at::kInt && query_start_loc.is_contiguous())
                         ? query_start_loc
                         : query_start_loc.to(at::kInt).contiguous();
    at::Tensor lpos = (logical_positions.scalar_type() == at::kInt && logical_positions.is_contiguous())
                          ? logical_positions
                          : logical_positions.to(at::kInt).contiguous();
    at::Tensor cslots = (compressed_slots.scalar_type() == at::kInt && compressed_slots.is_contiguous())
                            ? compressed_slots
                            : compressed_slots.to(at::kInt).contiguous();
    at::Tensor nw = norm_weight.is_contiguous() ? norm_weight : norm_weight.contiguous();
    at::Tensor rc = rotary_cache.is_contiguous() ? rotary_cache : rotary_cache.contiguous();
    at::Tensor rp = load_rope_positions
                        ? ((raw_positions.scalar_type() == at::kLong && raw_positions.stride(-1) == 1)
                               ? raw_positions
                               : raw_positions.to(at::kLong).contiguous())
                        : raw_positions;

    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numRows < availCores ? numRows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_qsa_compress_norm_mrope_store_custom", rsi_qsa_compress_norm_mrope_store_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(raw_keys.data_ptr()),
        reinterpret_cast<uint8_t*>(rp.data_ptr()),
        reinterpret_cast<uint8_t*>(state_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(rope_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(stTbl.data_ptr()),
        reinterpret_cast<uint8_t*>(t2r.data_ptr()),
        reinterpret_cast<uint8_t*>(qsl.data_ptr()),
        reinterpret_cast<uint8_t*>(lpos.data_ptr()),
        reinterpret_cast<uint8_t*>(cslots.data_ptr()),
        reinterpret_cast<uint8_t*>(nw.data_ptr()),
        reinterpret_cast<uint8_t*>(rc.data_ptr()),
        reinterpret_cast<uint8_t*>(compressed_cache.mutable_data_ptr()),
        static_cast<uint32_t>(numRows),
        static_cast<uint32_t>(state_cache.size(0)),
        static_cast<uint32_t>(numReqs),
        static_cast<uint32_t>(state_cache.size(1)),
        load_rope_positions ? 1U : 0U,
        static_cast<uint32_t>(raw_keys.stride(0)),
        static_cast<uint32_t>(rp.stride(0)),
        static_cast<uint32_t>(state_cache.stride(0)),
        static_cast<uint32_t>(state_cache.stride(1)),
        static_cast<uint32_t>(rope_cache.stride(0)),
        static_cast<uint32_t>(rope_cache.stride(1)),
        static_cast<uint32_t>(stTbl.stride(0)),
        static_cast<uint32_t>(rc.size(0)),
        static_cast<uint32_t>(rc.stride(0)),
        static_cast<uint32_t>(compressed_cache.stride(0)),
        static_cast<uint32_t>(compressed_cache.stride(1)),
        static_cast<uint32_t>(compressed_cache.size(1)),
        static_cast<uint32_t>(compressed_cache.size(0) * compressed_cache.size(1)),
        static_cast<float>(norm_eps),
        usedCores);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gate_mix_quant_torch(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count,
    bool write_bf16) {
    TORCH_CHECK(x.dim() == 2 && gate.dim() == 2, "hc_gate_mix_quant: x and gate must be 2D");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16, "hc_gate_mix_quant: BF16 only");
    int64_t rows = x.size(0);
    int64_t groupDim = x.size(1) / hc_count;
    TORCH_CHECK(groupDim % 32 == 0, "hc_gate_mix_quant: groupDim must be multiple of 32");
    at::Tensor xC = x.is_contiguous() ? x : x.contiguous();
    at::Tensor gC = gate.is_contiguous() ? gate : gate.contiguous();
    at::Tensor mixed = write_bf16 ? at::empty({rows, groupDim}, xC.options()) : at::empty({1}, xC.options());
    at::Tensor qOut = at::empty({rows, groupDim}, xC.options().dtype(at::kChar));
    at::Tensor sOut = at::empty({rows}, xC.options().dtype(at::kFloat));
    if (rows == 0) return {mixed, qOut, sOut};
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_hc_gate_mix_quant_custom", rsi_hc_gate_mix_quant_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(xC.data_ptr()),
        reinterpret_cast<uint8_t*>(gC.data_ptr()),
        reinterpret_cast<uint8_t*>(mixed.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(qOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(sOut.mutable_data_ptr()),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hc_count),
        static_cast<uint32_t>(groupDim),
        write_bf16 ? 1U : 0U,
        usedCores);
    return {mixed, qOut, sOut};
}

std::tuple<at::Tensor, at::Tensor> dequant_sum_hc_combine_norm_torch(
    const at::Tensor& residual,
    const at::Tensor& q_recv,
    const at::Tensor& s_recv,
    const at::Tensor& shared,
    const at::Tensor& shared_gate,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_shared_gate) {
    TORCH_CHECK(residual.dim() == 2 && q_recv.dim() == 3 && s_recv.dim() == 2,
                "dequant_sum_hc_combine_norm: invalid dims");
    int64_t ws = q_recv.size(0);
    int64_t rows = residual.size(0);
    int64_t groupDim = residual.size(1) / hc_count;
    TORCH_CHECK(ws >= 1 && ws <= 8 && q_recv.size(1) == rows && q_recv.size(2) == groupDim,
                "dequant_sum_hc_combine_norm: shape mismatch");
    at::Tensor resC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor qC = q_recv.is_contiguous() ? q_recv : q_recv.contiguous();
    at::Tensor sC = (s_recv.scalar_type() == at::kFloat && s_recv.is_contiguous())
                        ? s_recv
                        : s_recv.to(at::kFloat).contiguous();
    at::Tensor injC = (injection.scalar_type() == at::kFloat && injection.is_contiguous())
                          ? injection
                          : injection.to(at::kFloat).contiguous();
    at::Tensor gamC = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                          ? gamma_plus_1
                          : gamma_plus_1.to(at::kFloat).contiguous();
    at::Tensor shC = has_shared_gate ? (shared.is_contiguous() ? shared : shared.contiguous()) : resC;
    at::Tensor sgC = has_shared_gate ? (shared_gate.is_contiguous() ? shared_gate : shared_gate.contiguous()) : resC;
    uint32_t sgStride = has_shared_gate && sgC.dim() >= 2 ? static_cast<uint32_t>(sgC.stride(0)) : 1U;
    uint32_t weightShared = (gamC.numel() == groupDim) ? 1U : 0U;

    at::Tensor combOut = at::empty_like(resC);
    at::Tensor normOut = at::empty_like(resC);
    if (rows == 0) return {combOut, normOut};
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(rows < availCores ? rows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_dequant_sum_hc_combine_norm_custom", rsi_dequant_sum_hc_combine_norm_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(resC.data_ptr()),
        reinterpret_cast<uint8_t*>(qC.data_ptr()),
        reinterpret_cast<uint8_t*>(sC.data_ptr()),
        reinterpret_cast<uint8_t*>(shC.data_ptr()),
        reinterpret_cast<uint8_t*>(sgC.data_ptr()),
        reinterpret_cast<uint8_t*>(injC.data_ptr()),
        reinterpret_cast<uint8_t*>(gamC.data_ptr()),
        reinterpret_cast<uint8_t*>(combOut.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(normOut.mutable_data_ptr()),
        static_cast<uint32_t>(ws),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(hc_count),
        static_cast<uint32_t>(groupDim),
        static_cast<float>(eps),
        weightShared,
        has_shared_gate ? 1U : 0U,
        sgStride,
        usedCores);
    return {combOut, normOut};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> vit_qkv_rope_pad128_torch(
    const at::Tensor& qkv,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t num_heads) {
    TORCH_CHECK(qkv.is_privateuseone() && qkv.scalar_type() == at::kBFloat16,
                "vit_qkv_rope_pad128: qkv must be bf16 on NPU");
    TORCH_CHECK(cos.is_privateuseone() && cos.scalar_type() == at::kBFloat16,
                "vit_qkv_rope_pad128: cos must be bf16 on NPU");
    TORCH_CHECK(sin.is_privateuseone() && sin.scalar_type() == at::kBFloat16,
                "vit_qkv_rope_pad128: sin must be bf16 on NPU");
    at::Tensor qkvC = qkv.is_contiguous() ? qkv : qkv.contiguous();
    at::Tensor cosC = cos.is_contiguous() ? cos : cos.contiguous();
    at::Tensor sinC = sin.is_contiguous() ? sin : sin.contiguous();
    int64_t seqLen = qkvC.size(0);
    TORCH_CHECK(qkvC.numel() == seqLen * 3 * num_heads * 72,
                "vit_qkv_rope_pad128: expected [S, ..., 3*H*72]");
    TORCH_CHECK(cosC.numel() == seqLen * 36 && sinC.numel() == seqLen * 36,
                "vit_qkv_rope_pad128: expected cos/sin [S, 36]");
    auto opts = qkvC.options();
    at::Tensor qPad = at::empty({1, seqLen, num_heads, 128}, opts);
    at::Tensor kPad = at::empty({1, seqLen, num_heads, 128}, opts);
    at::Tensor vPad = at::empty({1, seqLen, num_heads, 128}, opts);
    if (seqLen == 0) return {qPad, kPad, vPad};
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(seqLen < availCores ? seqLen : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_vit_qkv_rope_pad128_custom", rsi_vit_qkv_rope_pad128_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(qkvC.data_ptr()),
        reinterpret_cast<uint8_t*>(cosC.data_ptr()),
        reinterpret_cast<uint8_t*>(sinC.data_ptr()),
        reinterpret_cast<uint8_t*>(qPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(kPad.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(vPad.mutable_data_ptr()),
        static_cast<uint32_t>(seqLen),
        static_cast<uint32_t>(num_heads),
        usedCores);
    return {qPad, kPad, vPad};
}

at::Tensor vit_unpad128_to_72_torch(const at::Tensor& in_pad) {
    TORCH_CHECK(in_pad.is_privateuseone() && in_pad.scalar_type() == at::kBFloat16,
                "vit_unpad128_to_72: in_pad must be bf16 on NPU");
    TORCH_CHECK(in_pad.dim() >= 2 && in_pad.size(-1) == 128,
                "vit_unpad128_to_72: last dim must be 128");
    at::Tensor inC = in_pad.is_contiguous() ? in_pad : in_pad.contiguous();
    auto outSizes = inC.sizes().vec();
    outSizes.back() = 72;
    at::Tensor out = at::empty(outSizes, inC.options());
    int64_t totalHeads = inC.numel() / 128;
    if (totalHeads == 0) return out;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(totalHeads < availCores ? totalHeads : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_vit_unpad128_to_72_custom", rsi_vit_unpad128_to_72_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(inC.data_ptr()),
        reinterpret_cast<uint8_t*>(out.mutable_data_ptr()),
        static_cast<uint32_t>(totalHeads),
        usedCores);
    return out;
}


void store_qsa_rows_i64_torch(
    at::Tensor& cache,
    const at::Tensor& slot_mapping,
    const at::Tensor& rows) {
    TORCH_CHECK(cache.is_privateuseone() && slot_mapping.is_privateuseone() && rows.is_privateuseone(),
                "store_qsa_rows_i64: all tensors must be on NPU");
    TORCH_CHECK(cache.scalar_type() == at::kLong && rows.scalar_type() == at::kLong,
                "store_qsa_rows_i64: cache and rows must be int64");
    TORCH_CHECK(cache.dim() == 4 && cache.size(2) == 1 && cache.stride(3) == 1,
                "store_qsa_rows_i64: cache must be [num_blocks, page_size, 1, width] contiguous on last dim");
    int64_t num_rows = slot_mapping.numel();
    if (num_rows == 0) return;
    int64_t width = cache.size(3);
    TORCH_CHECK(width > 0 && width <= 32, "store_qsa_rows_i64: width out of range");
    at::Tensor slotsC = slot_mapping.reshape({-1}).contiguous();
    at::Tensor rows2d = rows.reshape({num_rows, width});
    if (rows2d.stride(1) != 1) rows2d = rows2d.contiguous();
    uint32_t slotsIsInt64 = (slotsC.scalar_type() == at::kLong) ? 1U : 0U;
    TORCH_CHECK(slotsIsInt64 || slotsC.scalar_type() == at::kInt, "slot_mapping must be int32 or int64");
    uint32_t bd_qsa_i64 = static_cast<uint32_t>(std::min<int64_t>(num_rows, 48));
    if (bd_qsa_i64 == 0U) bd_qsa_i64 = 1U;
    rsi_launch_async(
        "launch_rsi_store_qsa_rows_i64", launch_rsi_store_qsa_rows_i64,
        bd_qsa_i64,
        cache.data_ptr(), slotsC.data_ptr(), rows2d.data_ptr(),
        static_cast<uint32_t>(num_rows), static_cast<uint32_t>(width),
        static_cast<uint32_t>(cache.size(1)), static_cast<uint32_t>(cache.size(0)),
        static_cast<uint64_t>(cache.stride(0)), static_cast<uint64_t>(cache.stride(1)),
        static_cast<uint64_t>(rows2d.stride(0)), slotsIsInt64);
}

void store_qsa_rows_bf16_torch(
    at::Tensor& cache,
    const at::Tensor& slots,
    const at::Tensor& rows) {
    TORCH_CHECK(cache.is_privateuseone() && cache.scalar_type() == at::kBFloat16 && cache.dim() == 4,
                "store_qsa_rows_bf16: cache must be 4D bf16 on NPU");
    TORCH_CHECK(rows.is_privateuseone() && rows.scalar_type() == at::kBFloat16,
                "store_qsa_rows_bf16: rows must be bf16 on NPU");
    TORCH_CHECK(slots.is_privateuseone() && (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "store_qsa_rows_bf16: slots must be int32/int64 on NPU");
    int64_t numRows = slots.numel();
    int64_t numBlocks = cache.size(0);
    int64_t pageSize = cache.size(1);
    int64_t width = cache.size(3);
    TORCH_CHECK(cache.size(2) == 1 && width > 0 && (width % 16) == 0 && cache.stride(3) == 1,
                "store_qsa_rows_bf16: invalid cache layout");
    if (numRows == 0) return;

    at::Tensor slotsC = slots.is_contiguous() ? slots.reshape({numRows}) : slots.contiguous().reshape({numRows});
    at::Tensor rows2d = (rows.dim() == 2) ? rows : rows.reshape({rows.size(0), width});
    if (rows2d.stride(1) != 1) {
        rows2d = rows2d.contiguous();
    }
    uint32_t slotsIsInt64 = (slotsC.scalar_type() == at::kLong) ? 1U : 0U;
    int64_t availCores = get_vector_core_num();
    uint32_t usedCores = static_cast<uint32_t>(numRows < availCores ? numRows : availCores);
    if (usedCores == 0) usedCores = 1;
    rsi_launch_custom_async(
        "rsi_store_qsa_rows_bf16_custom", rsi_store_qsa_rows_bf16_custom,
        usedCores,
        nullptr,
        reinterpret_cast<uint8_t*>(cache.data_ptr()),
        reinterpret_cast<uint8_t*>(slotsC.data_ptr()),
        reinterpret_cast<uint8_t*>(rows2d.data_ptr()),
        static_cast<uint32_t>(numRows),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(pageSize),
        static_cast<uint32_t>(numBlocks),
        static_cast<uint64_t>(cache.stride(0)),
        static_cast<uint64_t>(cache.stride(1)),
        static_cast<uint64_t>(rows2d.stride(0)),
        slotsIsInt64,
        usedCores);
}


std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_textgr_fused_bf16_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& prev_injection,
    const at::Tensor& gamma_plus_1,
    const at::Tensor& w_down,
    const at::Tensor& w_up_packed,
    const at::Tensor& workspace,
    double eps,
    bool has_combine,
    bool has_inject) {
    TORCH_CHECK(residual.is_privateuseone() && residual.scalar_type() == at::kBFloat16 && residual.dim() == 2,
                "decode_textgr_fused_bf16: residual must be 2D bf16 on NPU");
    int64_t rows = residual.size(0);
    TORCH_CHECK(rows >= 0 && rows <= 8 && residual.size(1) == 8192,
                "decode_textgr_fused_bf16: requires 0 <= T <= 8 and total_dim == 8192");
    TORCH_CHECK(workspace.is_privateuseone() && workspace.nbytes() >= 147456,
                "decode_textgr_fused_bf16: workspace must be >= 144KB on NPU");

    at::Tensor resC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor blkC = has_combine
                          ? (block_output.is_contiguous() ? block_output : block_output.contiguous())
                          : resC;
    at::Tensor injC = has_combine
                          ? (prev_injection.is_contiguous() ? prev_injection : prev_injection.contiguous())
                          : resC;
    uint32_t prevInjIsFp32 = (has_combine && injC.scalar_type() == at::kFloat) ? 1U : 0U;
    at::Tensor gammaC = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                            ? gamma_plus_1
                            : gamma_plus_1.to(at::kFloat).contiguous();
    uint32_t weightShared = (gammaC.numel() == 2048) ? 1U : 0U;
    at::Tensor wdC = w_down.is_contiguous() ? w_down : w_down.contiguous();
    at::Tensor wuC = w_up_packed.is_contiguous() ? w_up_packed : w_up_packed.contiguous();

    at::Tensor combOut = has_combine ? at::empty_like(resC) : resC;
    at::Tensor mixedOut = at::empty({rows, 2048}, resC.options());
    at::Tensor injOut = has_inject ? at::empty({rows, 4}, resC.options()) : at::empty({1, 4}, resC.options());
    if (rows == 0) {
        return {combOut, mixedOut, injOut};
    }

    rsi_launch_async(
        "launch_rsi_decode_textgr_fused",
        launch_rsi_decode_textgr_fused,
        48U,
        resC.data_ptr(),
        blkC.data_ptr(),
        injC.data_ptr(),
        gammaC.data_ptr(),
        wdC.data_ptr(),
        wuC.data_ptr(),
        workspace.data_ptr(),
        combOut.data_ptr(),
        mixedOut.data_ptr(),
        injOut.data_ptr(),
        static_cast<uint32_t>(rows),
        static_cast<float>(eps),
        has_combine ? 1U : 0U,
        has_inject ? 1U : 0U,
        weightShared,
        prevInjIsFp32);
    return {combOut, mixedOut, injOut};
}

}  // namespace rsi_ascendc
