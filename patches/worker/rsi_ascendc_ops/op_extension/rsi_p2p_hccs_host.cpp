#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "ops.h"
#include "rsi_async_dispatch.h"

extern void launch_rsi_p2p_hccs_allgather_bytes(
    uint32_t blockDim,
    void* stream,
    void* srcAddr,
    void* dstAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localBytes,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_allgather_int8_dequant(
    uint32_t blockDim,
    void* stream,
    void* xBf16Addr,
    void* outBf16Addr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t cols,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_reducescatter_int8(
    uint32_t blockDim,
    void* stream,
    void* xFullBf16Addr,
    void* outBf16Addr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t cols,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_rs_hc_combine_norm(
    uint32_t blockDim,
    void* stream,
    void* xFullBf16Addr,
    void* residualAddr,
    void* injectionFp32Addr,
    void* gammaPlus1Fp32Addr,
    void* combOutAddr,
    void* normOutAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t hcCount,
    uint32_t cols,
    float eps,
    uint32_t weightShared,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_moe_preag(
    uint32_t blockDim,
    void* stream,
    void* xBf16Addr,
    void* topkWAddr,
    void* topkIdAddr,
    void* outQAddr,
    void* outScaleAddr,
    void* outWAddr,
    void* outIdAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t cols,
    uint32_t topk,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_allgather_int8_quant(
    uint32_t blockDim,
    void* stream,
    void* xBf16Addr,
    void* outQAddr,
    void* outScaleAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t cols,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_pair_qsp_pre(
    uint32_t blockDim,
    void* stream,
    void* qLiveAddr,
    void* qLocalAddr,
    uint64_t myBufBaseAddr,
    uint64_t partnerBufBaseAddr,
    uint64_t myFlagAddr,
    uint64_t partnerFlagAddr,
    uint64_t slotBytes,
    uint32_t numTokens,
    uint32_t cols,
    uint32_t blk,
    uint32_t myRank);

extern void launch_rsi_p2p_pair_qsp_post(
    uint32_t blockDim,
    void* stream,
    void* outLocalAddr,
    void* outGlobalAddr,
    uint64_t myBufBaseAddr,
    uint64_t partnerBufBaseAddr,
    uint64_t myFlagAddr,
    uint64_t partnerFlagAddr,
    uint64_t slotBytes,
    uint32_t numTokens,
    uint32_t cols,
    uint32_t blk,
    uint32_t myRank);

extern void launch_rsi_p2p_hccs_rs_add_hc_combine_norm(
    uint32_t blockDim,
    void* stream,
    void* xFullBf16Addr,
    void* sharedAddAddr,
    void* residualAddr,
    void* injectionFp32Addr,
    void* gammaPlus1Fp32Addr,
    void* combOutAddr,
    void* normOutAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t hcCount,
    uint32_t cols,
    float eps,
    uint32_t weightShared,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_hc_gate_mix_ag_int8_quant(
    uint32_t blockDim,
    void* stream,
    void* normInAddr,
    void* gateInAddr,
    void* outQAddr,
    void* outScaleAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint32_t localRows,
    uint32_t hcCount,
    uint32_t cols,
    uint32_t myRank,
    uint32_t worldSize);

extern void launch_rsi_p2p_hccs_allgather_i32_as_i16_zigzag(
    uint32_t blockDim,
    void* stream,
    void* localCompactAddr,
    void* outAddr,
    uint64_t bufAddr0,
    uint64_t bufAddr1,
    uint64_t bufAddr2,
    uint64_t bufAddr3,
    uint64_t flagAddr0,
    uint64_t flagAddr1,
    uint64_t flagAddr2,
    uint64_t flagAddr3,
    uint64_t slotBytes,
    uint64_t seg1_0,
    uint64_t seg1_1,
    uint64_t seg1_2,
    uint64_t seg1_3,
    uint64_t seg2_0,
    uint64_t seg2_1,
    uint64_t seg2_2,
    uint64_t seg2_3,
    uint32_t slotStrideElems,
    uint32_t packedWidth,
    uint32_t outCols,
    uint32_t myRank,
    uint32_t worldSize,
    uint32_t subBlk,
    uint32_t totalRows);

extern void launch_rsi_gdn_bsnd_to_bnsd_5(
    uint32_t blockDim, void* stream,
    void* qIn, void* kIn, void* vIn, void* gIn, void* bIn,
    void* qOut, void* kOut, void* vOut, void* gOut, void* bOut,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D,
    uint32_t gIsFp32, uint32_t bIsFp32);

extern void launch_rsi_gdn_p2_pack_5(
    uint32_t blockDim, void* stream,
    void* qnIn, void* knIn, void* wwIn, void* uuIn, void* gcsIn,
    void* qOut, void* kOut, void* wOut, void* uOut, void* gOut,
    uint32_t T, uint32_t t1, uint32_t Hk, uint32_t Hv, uint32_t D);

extern void launch_rsi_gdn_proj_conv_silu_gating_bnsd_dyn(
    uint32_t blockDim, void* stream,
    void* packedIn, void* convWIn, void* convBIn,
    void* aLogIn, void* dtBiasIn, void* initConvIn,
    void* qOut, void* kOut, void* vOut, void* gOut, void* bOut,
    void* dynMetaIn, void* convStateIn,
    uint32_t T, uint32_t totalCols, uint32_t qkvzCols,
    uint32_t Hk, uint32_t Hv, uint32_t D,
    uint32_t hasBias, uint32_t hasInit,
    uint32_t convStateSlotStride, uint32_t convDimLast);

extern void launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant_dyn(
    uint32_t blockDim, void* stream,
    void* obIn, void* packedIn, void* wIn, void* outQ, void* outS,
    void* dynMetaIn, void* finalStateIn, void* ssmStateIn,
    uint32_t tPad, uint32_t obSeqLen,
    uint32_t packedStride, uint32_t zColOff, uint32_t hv, uint32_t headDim,
    float eps, uint32_t actId, uint32_t wIsFp32,
    uint32_t ssmSlotStride, uint32_t ssmIsFp32);

extern void launch_rsi_update_gdn_dyn_meta_4g(
    void* stream,
    void* c0, void* c1, void* c2, void* c3,
    void* p0, void* p1, void* p2, void* p3,
    void* mapIn, void* outTbl,
    uint32_t actT, uint32_t nSlots, uint32_t cIsI64, uint32_t pIsI64);

extern void launch_rsi_split_qkv_rmsnorm_mrope_gate(
    uint32_t blockDim, void* stream,
    void* qkvIn, void* qwIn, void* kwIn, void* cosSinIn, void* posIn,
    void* qOut, void* kOut, void* vOut, void* gateOut,
    uint32_t numTokens, uint32_t cacheRows, uint32_t cacheStride,
    uint64_t posStrideAxis, uint64_t posStrideTok,
    float eps, float weightOffset,
    uint32_t secT, uint32_t secH, uint32_t secW,
    uint32_t isInterleaved, uint32_t wIsFp32);

extern "C" void launch_rsi_qsa_union_bitmap(
    uint32_t blockDim, void* stream,
    void* compactIndices, void* visibleLengths, void* groupRowMap,
    void* unionIdxOut, void* unionCountOut, void* exactMaskOut,
    uint32_t rows, uint32_t groups, uint32_t inputGroups,
    uint32_t outputWidth, uint32_t fillTail);

extern void launch_rsi_gdn_o_bnsd_to_bsnd(
    uint32_t blockDim, void* stream,
    void* o3In, void* oOut, uint32_t T, uint32_t Tout, uint32_t Hv, uint32_t D);

extern void launch_rsi_se_swiglu_gate_split(
    uint32_t blockDim, void* stream,
    void* mgIn, void* gaOut, void* routerOut,
    uint32_t M, uint32_t nTot, uint32_t interDim, uint32_t routerDim, uint32_t gateCol);

extern void launch_rsi_gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn(
    uint32_t blockDim, void* stream,
    void* obIn, void* corr1In, void* corr2In,
    void* packedIn, void* wIn, void* outQ, void* outS,
    void* dynMetaIn, void* finalStateIn, void* ssmStateIn,
    uint32_t tPad, uint32_t obSeqLen, uint32_t t1, uint32_t t2,
    uint32_t packedStride, uint32_t zColOff, uint32_t hv, uint32_t headDim,
    float eps, uint32_t actId, uint32_t wIsFp32,
    uint32_t ssmSlotStride, uint32_t ssmIsFp32);

extern void launch_rsi_gdn_proj_conv_silu_gating_bnsd(
    uint32_t blockDim, void* stream,
    void* packedIn, void* convWIn, void* convBIn,
    void* aLogIn, void* dtBiasIn, void* initConvIn,
    void* qOut, void* kOut, void* vOut, void* gOut, void* bOut,
    uint32_t T, uint32_t totalCols, uint32_t qkvzCols,
    uint32_t Hk, uint32_t Hv, uint32_t D,
    uint32_t hasBias, uint32_t hasInit);

void launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant(
    uint32_t blockDim, void* stream,
    void* obIn, void* packedIn, void* wIn, void* outQ, void* outS,
    uint32_t totalT, uint32_t tPad, uint32_t obSeqLen,
    uint32_t packedStride, uint32_t zColOff, uint32_t hv, uint32_t headDim,
    float eps, uint32_t actId, uint32_t wIsFp32);

extern void launch_rsi_p2p_hccs_rs_hc_combine_norm_int8(
    uint32_t blockDim, void* stream,
    void* xFullBf16Addr, void* sharedAddAddr, void* residualAddr,
    void* injectionAddr, void* gammaPlus1Fp32Addr,
    void* combOutAddr, void* normQOutAddr, void* normScaleOutAddr,
    uint64_t bufAddr0, uint64_t bufAddr1, uint64_t bufAddr2, uint64_t bufAddr3,
    uint64_t flagAddr0, uint64_t flagAddr1, uint64_t flagAddr2, uint64_t flagAddr3,
    uint64_t slotBytes, uint32_t localRows, float eps,
    uint32_t weightShared, uint32_t hasSharedAdd, uint32_t injIsBf16,
    uint32_t myRank, uint32_t worldSize);

extern void launch_rsi_p2p_hccs_hc_gate_mix_ag_from_int8(
    uint32_t blockDim, void* stream,
    void* normQInAddr, void* normScaleInAddr, void* gateInAddr,
    void* outQAddr, void* outScaleAddr,
    uint64_t bufAddr0, uint64_t bufAddr1, uint64_t bufAddr2, uint64_t bufAddr3,
    uint64_t flagAddr0, uint64_t flagAddr1, uint64_t flagAddr2, uint64_t flagAddr3,
    uint64_t slotBytes, uint32_t localRows,
    uint32_t myRank, uint32_t worldSize);

namespace rsi_ascendc {

namespace {

constexpr uint32_t kP2pMaxRanks = 4;
constexpr uint64_t kP2pNumSlots = 6ULL;  // Slots 0..3: rotating ring (curEpoch & 3); Slot 4: ZC Attn; Slot 5: ZC MoE!
constexpr uint64_t kP2pFlagBytes = 4096ULL;

struct P2pHccsState {
    std::mutex mu;
    bool localReady{false};
    bool peersReady{false};
    void* localBase{nullptr};
    uint64_t slotBytes{0};
    uint64_t totalBytes{0};
    uint64_t flagOffset{0};
    std::string localKey;
    uint32_t myRank{0};
    uint32_t worldSize{0};
    uint64_t peerBase[kP2pMaxRanks]{0};
    uint64_t peerFlag[kP2pMaxRanks]{0};
};

P2pHccsState& get_p2p_state() {
    static P2pHccsState st;
    return st;
}

}  // namespace

std::string p2p_hccs_init_local_torch(int64_t slot_bytes) {
    auto& st = get_p2p_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.localReady) {
        return st.localKey;
    }
    TORCH_CHECK(slot_bytes >= 1024 * 1024 && (slot_bytes % 4096) == 0,
                "slot_bytes must be >= 1MB and 4KB-aligned");
    uint64_t sb = static_cast<uint64_t>(slot_bytes);
    uint64_t flagOff = kP2pNumSlots * sb;
    uint64_t total = flagOff + kP2pFlagBytes;

    void* ptr = nullptr;
    aclError ret = aclrtMalloc(&ptr, static_cast<size_t>(total), ACL_MEM_MALLOC_HUGE_FIRST_P2P);
    if (ret != ACL_SUCCESS || ptr == nullptr) {
        ret = aclrtMalloc(&ptr, static_cast<size_t>(total), ACL_MEM_MALLOC_HUGE_FIRST);
    }
    TORCH_CHECK(ret == ACL_SUCCESS && ptr != nullptr,
                "aclrtMalloc P2P buffer failed, ret=", static_cast<int>(ret));

    ret = aclrtMemset(reinterpret_cast<uint8_t*>(ptr) + flagOff, kP2pFlagBytes, 0, kP2pFlagBytes);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclrtMemset flag area failed, ret=", static_cast<int>(ret));

    char keyBuf[256];
    std::memset(keyBuf, 0, sizeof(keyBuf));
    ret = aclrtIpcMemGetExportKey(
        ptr,
        static_cast<size_t>(total),
        keyBuf,
        sizeof(keyBuf),
        ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclrtIpcMemGetExportKey failed, ret=", static_cast<int>(ret));

    (void)aclrtIpcMemSetAttr(keyBuf, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_HCCS);

    st.localBase = ptr;
    st.slotBytes = sb;
    st.totalBytes = total;
    st.flagOffset = flagOff;
    st.localKey = std::string(keyBuf);
    st.localReady = true;
    return st.localKey;
}

bool p2p_hccs_import_peers_torch(const std::vector<std::string>& peer_keys, int64_t my_rank) {
    auto& st = get_p2p_state();
    std::lock_guard<std::mutex> lock(st.mu);
    TORCH_CHECK(st.localReady, "Call p2p_hccs_init_local before p2p_hccs_import_peers");
    if (st.peersReady) {
        return true;
    }
    int64_t ws = static_cast<int64_t>(peer_keys.size());
    TORCH_CHECK(ws >= 2 && ws <= kP2pMaxRanks, "world_size must be in [2, 4], got ", ws);
    TORCH_CHECK(my_rank >= 0 && my_rank < ws, "invalid my_rank=", my_rank);

    for (int64_t r = 0; r < ws; ++r) {
        if (r == my_rank) {
            st.peerBase[r] = reinterpret_cast<uint64_t>(st.localBase);
        } else {
            void* peerPtr = nullptr;
            aclError ret = aclrtIpcMemImportByKey(
                &peerPtr,
                peer_keys[r].c_str(),
                ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
            TORCH_CHECK(ret == ACL_SUCCESS && peerPtr != nullptr,
                        "aclrtIpcMemImportByKey failed for rank=", r, " ret=", static_cast<int>(ret));
            st.peerBase[r] = reinterpret_cast<uint64_t>(peerPtr);
        }
        st.peerFlag[r] = st.peerBase[r] + st.flagOffset;
    }
    st.myRank = static_cast<uint32_t>(my_rank);
    st.worldSize = static_cast<uint32_t>(ws);
    st.peersReady = true;
    return true;
}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_get_zc_attn_views_torch(
    const at::Tensor& ref,
    int64_t full_rows) {
    auto& st = get_p2p_state();
    if (!st.localReady || !st.peersReady || st.slotBytes < 35ULL * 1024ULL * 1024ULL ||
        full_rows < 2048 || full_rows > 16384) {
        return {
            at::empty({full_rows, 2048}, ref.options().dtype(at::kChar)),
            at::empty({full_rows}, ref.options().dtype(at::kFloat)),
        };
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(st.localBase) + 4ULL * st.slotBytes;
    auto dev = ref.device();
    auto q = at_npu::native::from_blob(base, {full_rows, 2048}, [](void*) {}, ref.options().dtype(at::kChar), dev);
    auto s = at_npu::native::from_blob(base + 33554432ULL, {full_rows}, [](void*) {}, ref.options().dtype(at::kFloat), dev);
    return {q, s};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_get_zc_moe_views_torch(
    const at::Tensor& ref,
    int64_t full_rows,
    int64_t topk) {
    auto& st = get_p2p_state();
    if (!st.localReady || !st.peersReady || st.slotBytes < 36ULL * 1024ULL * 1024ULL ||
        full_rows < 2048 || full_rows > 16384 || topk != 8) {
        return {
            at::empty({full_rows, 2048}, ref.options().dtype(at::kChar)),
            at::empty({full_rows}, ref.options().dtype(at::kFloat)),
            at::empty({full_rows, topk}, ref.options().dtype(at::kFloat)),
            at::empty({full_rows, topk}, ref.options().dtype(at::kInt)),
        };
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(st.localBase) + 5ULL * st.slotBytes;
    auto dev = ref.device();
    auto q = at_npu::native::from_blob(base, {full_rows, 2048}, [](void*) {}, ref.options().dtype(at::kChar), dev);
    auto s = at_npu::native::from_blob(base + 33554432ULL, {full_rows}, [](void*) {}, ref.options().dtype(at::kFloat), dev);
    auto w = at_npu::native::from_blob(base + 33816576ULL, {full_rows, topk}, [](void*) {}, ref.options().dtype(at::kFloat), dev);
    auto ids = at_npu::native::from_blob(base + 34603008ULL, {full_rows, topk}, [](void*) {}, ref.options().dtype(at::kInt), dev);
    return {q, s, w, ids};
}

at::Tensor p2p_hccs_allgather_bytes_torch(const at::Tensor& src) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(src.is_privateuseone() && src.is_contiguous(), "src must be contiguous NPU tensor");
    uint64_t localBytes = static_cast<uint64_t>(src.nbytes());
    TORCH_CHECK(localBytes > 0 && (localBytes % 32ULL) == 0 && localBytes * st.worldSize <= st.slotBytes,
                "localBytes*worldSize invalid: ", localBytes);

    auto outSizes = src.sizes().vec();
    outSizes[0] *= static_cast<int64_t>(st.worldSize);
    at::Tensor dst = at::empty(outSizes, src.options());

    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_bytes", launch_rsi_p2p_hccs_allgather_bytes,
        48U,
        src.data_ptr(), dst.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localBytes),
        st.myRank, st.worldSize);
    return dst;
}

at::Tensor p2p_hccs_allgather_int8_dequant_torch(const at::Tensor& x_bf16) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(x_bf16.is_privateuseone() && x_bf16.scalar_type() == at::kBFloat16 && x_bf16.dim() == 2,
                "x_bf16 must be 2D bfloat16 on NPU");
    at::Tensor xC = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    int64_t localRows = xC.size(0);
    int64_t cols = xC.size(1);
    TORCH_CHECK(cols > 0 && (cols % 32) == 0, "cols must be multiple of 32");
    uint64_t fullRows = static_cast<uint64_t>(localRows) * st.worldSize;
    uint64_t needBytes = ((fullRows * cols + 255ULL) & ~255ULL) + fullRows * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "needBytes exceeds P2P slotBytes");

    at::Tensor out = at::empty({localRows * static_cast<int64_t>(st.worldSize), cols}, xC.options());
    if (localRows == 0) return out;

    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_int8_dequant", launch_rsi_p2p_hccs_allgather_int8_dequant,
        48U,
        xC.data_ptr(), out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
    return out;
}

at::Tensor p2p_hccs_reducescatter_int8_torch(const at::Tensor& x_full_bf16) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(x_full_bf16.is_privateuseone() && x_full_bf16.scalar_type() == at::kBFloat16 && x_full_bf16.dim() == 2,
                "x_full_bf16 must be 2D bfloat16 on NPU");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    int64_t fullRows = xC.size(0);
    int64_t cols = xC.size(1);
    TORCH_CHECK(fullRows % static_cast<int64_t>(st.worldSize) == 0 && cols > 0 && (cols % 32) == 0,
                "fullRows must be divisible by world_size and cols % 32 == 0");
    int64_t localRows = fullRows / static_cast<int64_t>(st.worldSize);
    uint64_t needBytes = ((static_cast<uint64_t>(fullRows) * cols + 255ULL) & ~255ULL) + fullRows * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "needBytes exceeds P2P slotBytes");

    at::Tensor out = at::empty({localRows, cols}, xC.options());
    if (localRows == 0) return out;

    rsi_launch_async(
        "launch_rsi_p2p_hccs_reducescatter_int8", launch_rsi_p2p_hccs_reducescatter_int8,
        48U,
        xC.data_ptr(), out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
    return out;
}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_rs_hc_combine_norm_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(x_full_bf16.is_privateuseone() && x_full_bf16.scalar_type() == at::kBFloat16 && x_full_bf16.dim() == 2,
                "x_full_bf16 must be 2D bfloat16 on NPU");
    TORCH_CHECK(residual.is_privateuseone() && residual.scalar_type() == at::kBFloat16,
                "residual must be bfloat16 on NPU");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    at::Tensor rC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor injF = (injection.scalar_type() == at::kFloat && injection.is_contiguous())
                          ? injection
                          : injection.to(at::kFloat).contiguous();
    at::Tensor gF = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                        ? gamma_plus_1
                        : gamma_plus_1.to(at::kFloat).contiguous();

    int64_t fullRows = xC.size(0);
    int64_t cols = xC.size(1);
    TORCH_CHECK(fullRows % static_cast<int64_t>(st.worldSize) == 0 && cols > 0 && (cols % 32) == 0,
                "invalid shape for p2p_hccs_rs_hc_combine_norm");
    int64_t localRows = fullRows / static_cast<int64_t>(st.worldSize);
    TORCH_CHECK(rC.size(0) == localRows && rC.numel() == localRows * hc_count * cols,
                "residual shape mismatch");
    uint64_t needBytes = ((static_cast<uint64_t>(fullRows) * cols + 255ULL) & ~255ULL) + fullRows * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "needBytes exceeds P2P slotBytes");

    uint32_t weightShared = (gF.numel() == cols) ? 1U : 0U;
    at::Tensor combOut = at::empty_like(rC);
    at::Tensor normOut = at::empty_like(rC);
    if (localRows == 0) return {combOut, normOut};

    rsi_launch_async(
        "launch_rsi_p2p_hccs_rs_hc_combine_norm", launch_rsi_p2p_hccs_rs_hc_combine_norm,
        48U,
        xC.data_ptr(), rC.data_ptr(), injF.data_ptr(), gF.data_ptr(),
        combOut.data_ptr(), normOut.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(hc_count), static_cast<uint32_t>(cols),
        static_cast<float>(eps), weightShared,
        st.myRank, st.worldSize);
    return {combOut, normOut};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_moe_preag_torch(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(x_bf16.is_privateuseone() && x_bf16.scalar_type() == at::kBFloat16 && x_bf16.dim() == 2,
                "x_bf16 must be 2D bfloat16 on NPU");
    at::Tensor xC = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    at::Tensor wC = (topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous())
                        ? topk_weights
                        : topk_weights.to(at::kFloat).contiguous();
    at::Tensor idC = (topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous())
                         ? topk_ids
                         : topk_ids.to(at::kInt).contiguous();

    int64_t localRows = xC.size(0);
    int64_t cols = xC.size(1);
    int64_t topk = wC.size(1);
    TORCH_CHECK(cols > 0 && (cols % 32) == 0 && topk > 0 && topk <= 16, "invalid cols/topk");
    int64_t fullRows = localRows * static_cast<int64_t>(st.worldSize);
    uint64_t scaleOff = ((static_cast<uint64_t>(fullRows) * cols + 255ULL) & ~255ULL);
    uint64_t wOff = ((scaleOff + fullRows * 4ULL + 255ULL) & ~255ULL);
    uint64_t idOff = ((wOff + fullRows * topk * 4ULL + 255ULL) & ~255ULL);
    uint64_t needBytes = idOff + fullRows * topk * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "needBytes exceeds P2P slotBytes");

    at::Tensor outQ = at::empty({fullRows, cols}, xC.options().dtype(at::kChar));
    at::Tensor outScale = at::empty({fullRows}, xC.options().dtype(at::kFloat));
    at::Tensor outW = at::empty({fullRows, topk}, xC.options().dtype(at::kFloat));
    at::Tensor outId = at::empty({fullRows, topk}, xC.options().dtype(at::kInt));
    if (localRows == 0) return {outQ, outScale, outW, outId};

    rsi_launch_async(
        "launch_rsi_p2p_hccs_moe_preag", launch_rsi_p2p_hccs_moe_preag,
        48U,
        xC.data_ptr(), wC.data_ptr(), idC.data_ptr(),
        outQ.data_ptr(), outScale.data_ptr(), outW.data_ptr(), outId.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols), static_cast<uint32_t>(topk),
        st.myRank, st.worldSize);
    return {outQ, outScale, outW, outId};
}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_allgather_int8_quant_torch(const at::Tensor& x_bf16) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(x_bf16.is_privateuseone() && x_bf16.scalar_type() == at::kBFloat16 && x_bf16.dim() == 2,
                "x_bf16 must be 2D bfloat16 on NPU");
    at::Tensor xC = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    int64_t localRows = xC.size(0);
    int64_t cols = xC.size(1);
    TORCH_CHECK(cols > 0 && (cols % 32) == 0, "cols must be multiple of 32");
    int64_t fullRows = localRows * static_cast<int64_t>(st.worldSize);
    uint64_t needBytes = ((static_cast<uint64_t>(fullRows) * cols + 255ULL) & ~255ULL) + fullRows * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "needBytes exceeds P2P slotBytes");

    at::Tensor outQ = at::empty({fullRows, cols}, xC.options().dtype(at::kChar));
    at::Tensor outScale = at::empty({fullRows}, xC.options().dtype(at::kFloat));
    if (localRows == 0) return {outQ, outScale};

    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_int8_quant", launch_rsi_p2p_hccs_allgather_int8_quant,
        48U,
        xC.data_ptr(), outQ.data_ptr(), outScale.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
    return {outQ, outScale};
}

void p2p_hccs_allgather_int8_quant_out_torch(const at::Tensor& x_bf16, at::Tensor& out_q, at::Tensor& out_scale) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor xC = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    int64_t localRows = xC.size(0);
    int64_t cols = xC.size(1);
    if (localRows == 0) return;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_int8_quant", launch_rsi_p2p_hccs_allgather_int8_quant,
        48U,
        xC.data_ptr(), out_q.data_ptr(), out_scale.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
}

void p2p_hccs_reducescatter_int8_out_torch(const at::Tensor& x_full_bf16, at::Tensor& out_bf16) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    int64_t fullRows = xC.size(0);
    int64_t cols = xC.size(1);
    int64_t localRows = fullRows / static_cast<int64_t>(st.worldSize);
    if (localRows == 0) return;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_reducescatter_int8", launch_rsi_p2p_hccs_reducescatter_int8,
        48U,
        xC.data_ptr(), out_bf16.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
}

void p2p_hccs_rs_hc_combine_norm_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    at::Tensor rC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor injF = (injection.scalar_type() == at::kFloat && injection.is_contiguous())
                          ? injection
                          : injection.to(at::kFloat).contiguous();
    at::Tensor gF = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                        ? gamma_plus_1
                        : gamma_plus_1.to(at::kFloat).contiguous();
    int64_t fullRows = xC.size(0);
    int64_t cols = xC.size(1);
    int64_t localRows = fullRows / static_cast<int64_t>(st.worldSize);
    if (localRows == 0) return;
    uint32_t weightShared = (gF.numel() == cols) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_rs_hc_combine_norm", launch_rsi_p2p_hccs_rs_hc_combine_norm,
        48U,
        xC.data_ptr(), rC.data_ptr(), injF.data_ptr(), gF.data_ptr(),
        comb_out.data_ptr(), norm_out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(hc_count), static_cast<uint32_t>(cols),
        static_cast<float>(eps), weightShared,
        st.myRank, st.worldSize);
}

void p2p_hccs_moe_preag_out_torch(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    at::Tensor& out_w,
    at::Tensor& out_id) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor xC = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    at::Tensor wC = (topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous())
                        ? topk_weights
                        : topk_weights.to(at::kFloat).contiguous();
    at::Tensor idC = (topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous())
                         ? topk_ids
                         : topk_ids.to(at::kInt).contiguous();
    int64_t localRows = xC.size(0);
    int64_t cols = xC.size(1);
    int64_t topk = wC.size(1);
    if (localRows == 0) return;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_moe_preag", launch_rsi_p2p_hccs_moe_preag,
        48U,
        xC.data_ptr(), wC.data_ptr(), idC.data_ptr(),
        out_q.data_ptr(), out_scale.data_ptr(), out_w.data_ptr(), out_id.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(cols), static_cast<uint32_t>(topk),
        st.myRank, st.worldSize);
}

at::Tensor p2p_hccs_pair_qsp_pre_torch(const at::Tensor& q_live, int64_t blk) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady && st.worldSize == 4, "p2p_hccs (ws=4) not initialized");
    TORCH_CHECK(q_live.is_privateuseone() && q_live.scalar_type() == at::kBFloat16 && q_live.dim() == 2,
                "q_live must be 2D [T, heads*dim] bfloat16 on NPU");
    at::Tensor qC = q_live.is_contiguous() ? q_live : q_live.contiguous();
    uint32_t numTokens = static_cast<uint32_t>(qC.size(0));
    uint32_t cols = static_cast<uint32_t>(qC.size(1));
    uint32_t b = static_cast<uint32_t>(blk);
    TORCH_CHECK(cols > 0 && (cols % 32U) == 0 && b >= 8U && (b % 8U) == 0, "invalid cols/blk");

    uint32_t nPairs = numTokens / (2U * b);
    uint32_t rem = numTokens - nPairs * 2U * b;
    uint32_t tail0 = (rem < b) ? rem : b;
    uint32_t tail1 = (rem > b) ? (rem - b) : 0U;
    uint32_t len0 = nPairs * b + tail0;
    uint32_t len1 = nPairs * b + tail1;
    uint32_t subRank = st.myRank & 1U;
    uint32_t localRows = (subRank == 0U) ? len0 : len1;
    uint32_t maxRows = (len0 > len1) ? len0 : len1;
    uint64_t needBytes = ((static_cast<uint64_t>(maxRows) * cols + 255ULL) & ~255ULL) + maxRows * 4ULL;
    TORCH_CHECK(needBytes <= st.slotBytes, "pair_qsp_pre needBytes exceeds P2P slotBytes");

    at::Tensor out = at::empty({static_cast<int64_t>(localRows), static_cast<int64_t>(2U * cols)}, qC.options());
    if (numTokens == 0U || localRows == 0U) return out;

    uint32_t partner = st.myRank ^ 1U;
    rsi_launch_async(
        "launch_rsi_p2p_pair_qsp_pre", launch_rsi_p2p_pair_qsp_pre,
        48U,
        qC.data_ptr(), out.data_ptr(),
        st.peerBase[st.myRank], st.peerBase[partner],
        st.peerFlag[st.myRank], st.peerFlag[partner],
        st.slotBytes, numTokens, cols, b, st.myRank);
    return out;
}

void p2p_hccs_pair_qsp_post_out_torch(const at::Tensor& out_local, at::Tensor& out_global, int64_t blk) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady && st.worldSize == 4, "p2p_hccs (ws=4) not initialized");
    TORCH_CHECK(out_local.is_privateuseone() && out_local.scalar_type() == at::kBFloat16 && out_local.dim() == 2,
                "out_local must be 2D [localRows, 2*cols] bfloat16 on NPU");
    TORCH_CHECK(out_global.is_privateuseone() && out_global.scalar_type() == at::kBFloat16 && out_global.dim() == 2,
                "out_global must be 2D [numTokens, cols] bfloat16 on NPU");
    at::Tensor lC = out_local.is_contiguous() ? out_local : out_local.contiguous();
    TORCH_CHECK(out_global.is_contiguous(), "out_global must be contiguous");
    uint32_t numTokens = static_cast<uint32_t>(out_global.size(0));
    uint32_t cols = static_cast<uint32_t>(out_global.size(1));
    uint32_t b = static_cast<uint32_t>(blk);
    TORCH_CHECK(lC.size(1) == static_cast<int64_t>(2U * cols) && cols > 0 && (cols % 32U) == 0,
                "out_local/out_global col mismatch");
    if (numTokens == 0U) return;

    uint32_t partner = st.myRank ^ 1U;
    rsi_launch_async(
        "launch_rsi_p2p_pair_qsp_post", launch_rsi_p2p_pair_qsp_post,
        48U,
        lC.data_ptr(), out_global.data_ptr(),
        st.peerBase[st.myRank], st.peerBase[partner],
        st.peerFlag[st.myRank], st.peerFlag[partner],
        st.slotBytes, numTokens, cols, b, st.myRank);
}

void p2p_hccs_rs_add_hc_combine_norm_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& shared_add_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    at::Tensor sC = shared_add_bf16.is_contiguous() ? shared_add_bf16 : shared_add_bf16.contiguous();
    at::Tensor rC = residual.is_contiguous() ? residual : residual.contiguous();
    at::Tensor injF = (injection.scalar_type() == at::kFloat && injection.is_contiguous())
                          ? injection
                          : injection.to(at::kFloat).contiguous();
    at::Tensor gF = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                        ? gamma_plus_1
                        : gamma_plus_1.to(at::kFloat).contiguous();
    int64_t fullRows = xC.size(0);
    int64_t cols = xC.size(1);
    int64_t localRows = fullRows / static_cast<int64_t>(st.worldSize);
    if (localRows == 0) return;
    uint32_t weightShared = (gF.numel() == cols) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_rs_add_hc_combine_norm", launch_rsi_p2p_hccs_rs_add_hc_combine_norm,
        48U,
        xC.data_ptr(), sC.data_ptr(), rC.data_ptr(), injF.data_ptr(), gF.data_ptr(),
        comb_out.data_ptr(), norm_out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(hc_count), static_cast<uint32_t>(cols),
        static_cast<float>(eps), weightShared,
        st.myRank, st.worldSize);
}


void p2p_hccs_rs_hc_combine_norm_int8_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& shared_add_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_q_out,
    at::Tensor& norm_scale_out,
    double eps,
    int64_t hc_count,
    bool has_shared_add) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(hc_count == 4 && x_full_bf16.size(1) == 2048, "rs_hc_combine_norm_int8 expects hc=4, cols=2048");
    at::Tensor xC = x_full_bf16.is_contiguous() ? x_full_bf16 : x_full_bf16.contiguous();
    at::Tensor sC = has_shared_add ? (shared_add_bf16.is_contiguous() ? shared_add_bf16 : shared_add_bf16.contiguous()) : xC;
    at::Tensor rC = residual.is_contiguous() ? residual : residual.contiguous();
    uint32_t injIsBf16 = (injection.scalar_type() == at::kBFloat16) ? 1U : 0U;
    at::Tensor injC = (injIsBf16 || injection.scalar_type() == at::kFloat)
                          ? (injection.is_contiguous() ? injection : injection.contiguous())
                          : injection.to(at::kFloat).contiguous();
    if (injC.scalar_type() == at::kFloat) injIsBf16 = 0U;
    at::Tensor gF = (gamma_plus_1.scalar_type() == at::kFloat && gamma_plus_1.is_contiguous())
                        ? gamma_plus_1
                        : gamma_plus_1.to(at::kFloat).contiguous();
    int64_t localRows = xC.size(0) / static_cast<int64_t>(st.worldSize);
    if (localRows == 0) return;
    uint32_t weightShared = (gF.numel() == 2048) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_rs_hc_combine_norm_int8", launch_rsi_p2p_hccs_rs_hc_combine_norm_int8,
        48U,
        xC.data_ptr(), sC.data_ptr(), rC.data_ptr(), injC.data_ptr(), gF.data_ptr(),
        comb_out.data_ptr(), norm_q_out.data_ptr(), norm_scale_out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes, static_cast<uint32_t>(localRows), static_cast<float>(eps),
        weightShared, has_shared_add ? 1U : 0U, injIsBf16,
        st.myRank, st.worldSize);
}

void p2p_hccs_hc_gate_mix_ag_from_int8_out_torch(
    const at::Tensor& norm_q,
    const at::Tensor& norm_scale,
    const at::Tensor& gate_bf16,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    int64_t hc_count) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    TORCH_CHECK(hc_count == 4 && norm_q.size(1) == 8192, "hc_gate_mix_ag_from_int8 expects hc=4, cols=8192");
    at::Tensor nqC = norm_q.is_contiguous() ? norm_q : norm_q.contiguous();
    at::Tensor nsC = norm_scale.is_contiguous() ? norm_scale : norm_scale.contiguous();
    at::Tensor gC = gate_bf16.is_contiguous() ? gate_bf16 : gate_bf16.contiguous();
    int64_t localRows = nqC.size(0);
    if (localRows == 0) return;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_hc_gate_mix_ag_from_int8", launch_rsi_p2p_hccs_hc_gate_mix_ag_from_int8,
        48U,
        nqC.data_ptr(), nsC.data_ptr(), gC.data_ptr(), out_q.data_ptr(), out_scale.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes, static_cast<uint32_t>(localRows),
        st.myRank, st.worldSize);
}

void p2p_hccs_hc_gate_mix_ag_int8_quant_out_torch(
    const at::Tensor& norm_bf16,
    const at::Tensor& gate_bf16,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    int64_t hc_count) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady, "p2p_hccs not initialized");
    at::Tensor nC = norm_bf16.is_contiguous() ? norm_bf16 : norm_bf16.contiguous();
    at::Tensor gC = gate_bf16.is_contiguous() ? gate_bf16 : gate_bf16.contiguous();
    int64_t localRows = nC.size(0);
    int64_t cols = nC.size(1) / hc_count;
    if (localRows == 0) return;
    rsi_launch_async(
        "launch_rsi_p2p_hccs_hc_gate_mix_ag_int8_quant", launch_rsi_p2p_hccs_hc_gate_mix_ag_int8_quant,
        48U,
        nC.data_ptr(), gC.data_ptr(), out_q.data_ptr(), out_scale.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        static_cast<uint32_t>(localRows), static_cast<uint32_t>(hc_count), static_cast<uint32_t>(cols),
        st.myRank, st.worldSize);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_bsnd_to_bnsd_5_torch(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta) {
    at::Tensor qC = q.is_contiguous() ? q : q.contiguous();
    at::Tensor kC = k.is_contiguous() ? k : k.contiguous();
    at::Tensor vC = v.is_contiguous() ? v : v.contiguous();
    at::Tensor gC = g.is_contiguous() ? g : g.contiguous();
    at::Tensor bC = beta.is_contiguous() ? beta : beta.contiguous();
    int64_t T = qC.size(1);
    int64_t Hk = qC.size(2);
    int64_t Hv = vC.size(2);
    int64_t D = qC.size(3);
    auto optsBf16 = qC.options();
    auto optsFp32 = qC.options().dtype(at::kFloat);
    at::Tensor qOut = at::empty({1, Hk, T, D}, optsBf16);
    at::Tensor kOut = at::empty({1, Hk, T, D}, optsBf16);
    at::Tensor vOut = at::empty({1, Hv, T, D}, optsBf16);
    at::Tensor gOut = at::empty({1, Hv, T}, optsFp32);
    at::Tensor bOut = at::empty({1, Hv, T}, optsBf16);
    if (T == 0) return {qOut, kOut, vOut, gOut, bOut};
    uint32_t gIsFp32 = (gC.scalar_type() == at::kFloat) ? 1U : 0U;
    uint32_t bIsFp32 = (bC.scalar_type() == at::kFloat) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_gdn_bsnd_to_bnsd_5", launch_rsi_gdn_bsnd_to_bnsd_5,
        48U,
        qC.data_ptr(), kC.data_ptr(), vC.data_ptr(), gC.data_ptr(), bC.data_ptr(),
        qOut.data_ptr(), kOut.data_ptr(), vOut.data_ptr(), gOut.data_ptr(), bOut.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(Hk), static_cast<uint32_t>(Hv),
        static_cast<uint32_t>(D), gIsFp32, bIsFp32);
    return {qOut, kOut, vOut, gOut, bOut};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_p2_pack_5_torch(
    const at::Tensor& qn,
    const at::Tensor& kn,
    const at::Tensor& ww,
    const at::Tensor& uu,
    const at::Tensor& gcs,
    int64_t t1) {
    at::Tensor qC = qn.is_contiguous() ? qn : qn.contiguous();
    at::Tensor kC = kn.is_contiguous() ? kn : kn.contiguous();
    at::Tensor wC = ww.is_contiguous() ? ww : ww.contiguous();
    at::Tensor uC = uu.is_contiguous() ? uu : uu.contiguous();
    at::Tensor gC = gcs.is_contiguous() ? gcs : gcs.contiguous();
    int64_t Hk = qC.size(1);
    int64_t T = qC.size(2);
    int64_t D = qC.size(3);
    int64_t Hv = wC.size(1);
    int64_t tOut = T + (T - t1);
    at::Tensor qOut = at::empty({1, Hk, tOut, D}, qC.options());
    at::Tensor kOut = at::empty({1, Hk, tOut, D}, kC.options());
    at::Tensor wOut = at::empty({1, Hv, tOut, D}, wC.options());
    at::Tensor uOut = at::empty({1, Hv, tOut, D}, uC.options());
    at::Tensor gOut = at::empty({1, Hv, tOut}, gC.options());
    if (T == 0) return {qOut, kOut, wOut, uOut, gOut};
    rsi_launch_async(
        "launch_rsi_gdn_p2_pack_5", launch_rsi_gdn_p2_pack_5,
        48U,
        qC.data_ptr(), kC.data_ptr(), wC.data_ptr(), uC.data_ptr(), gC.data_ptr(),
        qOut.data_ptr(), kOut.data_ptr(), wOut.data_ptr(), uOut.data_ptr(), gOut.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(t1),
        static_cast<uint32_t>(Hk), static_cast<uint32_t>(Hv), static_cast<uint32_t>(D));
    return {qOut, kOut, wOut, uOut, gOut};
}

at::Tensor gdn_o_bnsd_to_bsnd_torch(const at::Tensor& o3, int64_t total_t) {
    at::Tensor oC = o3.is_contiguous() ? o3 : o3.contiguous();
    int64_t Hv = oC.size(1);
    int64_t Tout = oC.size(2);
    int64_t D = oC.size(3);
    at::Tensor out = at::empty({1, total_t, Hv, D}, oC.options());
    if (total_t == 0) return out;
    rsi_launch_async(
        "launch_rsi_gdn_o_bnsd_to_bsnd", launch_rsi_gdn_o_bnsd_to_bsnd,
        48U,
        oC.data_ptr(), out.data_ptr(),
        static_cast<uint32_t>(total_t), static_cast<uint32_t>(Tout),
        static_cast<uint32_t>(Hv), static_cast<uint32_t>(D));
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_proj_conv_silu_gating_bnsd_torch(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& init_conv,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias,
    bool has_init) {
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = conv_w.is_contiguous() ? conv_w : conv_w.contiguous();
    at::Tensor bC = has_bias ? (conv_b.is_contiguous() ? conv_b : conv_b.contiguous()) : wC;
    at::Tensor aC = (a_log.scalar_type() == at::kFloat && a_log.is_contiguous())
                        ? a_log
                        : a_log.to(at::kFloat).contiguous();
    at::Tensor dtC = (dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous())
                         ? dt_bias
                         : dt_bias.to(at::kFloat).contiguous();
    at::Tensor iC = has_init ? (init_conv.is_contiguous() ? init_conv : init_conv.contiguous()) : wC;

    int64_t T = pC.size(0);
    int64_t totalCols = pC.size(1);
    auto optsBf16 = pC.options();
    auto optsFp32 = pC.options().dtype(at::kFloat);
    at::Tensor qOut = at::empty({1, hk, T, d}, optsBf16);
    at::Tensor kOut = at::empty({1, hk, T, d}, optsBf16);
    at::Tensor vOut = at::empty({1, hv, T, d}, optsBf16);
    at::Tensor gOut = at::empty({1, hv, T}, optsFp32);
    at::Tensor bOut = at::empty({1, hv, T}, optsBf16);
    if (T == 0) return {qOut, kOut, vOut, gOut, bOut};
    rsi_launch_async(
        "launch_rsi_gdn_proj_conv_silu_gating_bnsd", launch_rsi_gdn_proj_conv_silu_gating_bnsd,
        48U,
        pC.data_ptr(), wC.data_ptr(), bC.data_ptr(), aC.data_ptr(), dtC.data_ptr(), iC.data_ptr(),
        qOut.data_ptr(), kOut.data_ptr(), vOut.data_ptr(), gOut.data_ptr(), bOut.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(totalCols), static_cast<uint32_t>(qkvz_cols),
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv), static_cast<uint32_t>(d),
        has_bias ? 1U : 0U, has_init ? 1U : 0U);
    return {qOut, kOut, vOut, gOut, bOut};
}

void gdn_o_bnsd_gated_rmsnorm_quant_out_torch(
    const at::Tensor& ob,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t total_t,
    int64_t z_col_off,
    double eps,
    int64_t act_id) {
    at::Tensor obC = ob.is_contiguous() ? ob : ob.contiguous();
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = weight.is_contiguous() ? weight : weight.contiguous();
    int64_t hv = obC.size(1);
    int64_t obSeqLen = obC.size(2);
    int64_t headDim = obC.size(3);
    int64_t tPad = out_q.size(0);
    int64_t packedStride = pC.size(1);
    if (tPad == 0) return;
    uint32_t wIsFp32 = (wC.scalar_type() == at::kFloat) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant", launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant,
        48U,
        obC.data_ptr(), pC.data_ptr(), wC.data_ptr(), out_q.data_ptr(), out_s.data_ptr(),
        static_cast<uint32_t>(total_t), static_cast<uint32_t>(tPad), static_cast<uint32_t>(obSeqLen),
        static_cast<uint32_t>(packedStride), static_cast<uint32_t>(z_col_off),
        static_cast<uint32_t>(hv), static_cast<uint32_t>(headDim),
        static_cast<float>(eps), static_cast<uint32_t>(act_id), wIsFp32);
}

void gdn_proj_conv_silu_gating_bnsd_out_torch(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& init_conv,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& b_out,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias,
    bool has_init) {
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = conv_w.is_contiguous() ? conv_w : conv_w.contiguous();
    at::Tensor bC = has_bias ? (conv_b.is_contiguous() ? conv_b : conv_b.contiguous()) : wC;
    at::Tensor aC = (a_log.scalar_type() == at::kFloat && a_log.is_contiguous())
                        ? a_log
                        : a_log.to(at::kFloat).contiguous();
    at::Tensor dtC = (dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous())
                         ? dt_bias
                         : dt_bias.to(at::kFloat).contiguous();
    at::Tensor iC = has_init ? (init_conv.is_contiguous() ? init_conv : init_conv.contiguous()) : wC;
    int64_t T = pC.size(0);
    int64_t totalCols = pC.size(1);
    if (T == 0) return;
    rsi_launch_async(
        "launch_rsi_gdn_proj_conv_silu_gating_bnsd", launch_rsi_gdn_proj_conv_silu_gating_bnsd,
        48U,
        pC.data_ptr(), wC.data_ptr(), bC.data_ptr(), aC.data_ptr(), dtC.data_ptr(), iC.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(), g_out.data_ptr(), b_out.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(totalCols), static_cast<uint32_t>(qkvz_cols),
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv), static_cast<uint32_t>(d),
        has_bias ? 1U : 0U, has_init ? 1U : 0U);
}

void gdn_p2_pack_5_out_torch(
    const at::Tensor& qn,
    const at::Tensor& kn,
    const at::Tensor& ww,
    const at::Tensor& uu,
    const at::Tensor& gcs,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& w_out,
    at::Tensor& u_out,
    at::Tensor& g_out,
    int64_t t1) {
    at::Tensor qC = qn.is_contiguous() ? qn : qn.contiguous();
    at::Tensor kC = kn.is_contiguous() ? kn : kn.contiguous();
    at::Tensor wC = ww.is_contiguous() ? ww : ww.contiguous();
    at::Tensor uC = uu.is_contiguous() ? uu : uu.contiguous();
    at::Tensor gC = gcs.is_contiguous() ? gcs : gcs.contiguous();
    int64_t Hk = qC.size(1);
    int64_t T = qC.size(2);
    int64_t D = qC.size(3);
    int64_t Hv = wC.size(1);
    if (T == 0) return;
    rsi_launch_async(
        "launch_rsi_gdn_p2_pack_5", launch_rsi_gdn_p2_pack_5,
        48U,
        qC.data_ptr(), kC.data_ptr(), wC.data_ptr(), uC.data_ptr(), gC.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(), w_out.data_ptr(), u_out.data_ptr(), g_out.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(t1),
        static_cast<uint32_t>(Hk), static_cast<uint32_t>(Hv), static_cast<uint32_t>(D));
}

void p2p_hccs_allgather_i32_as_i16_zigzag_out_torch(
    const at::Tensor& local_compact,
    at::Tensor& out,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady && st.worldSize == 4, "P2P HCCS not initialized for worldSize=4");
    at::Tensor lcC = local_compact.is_contiguous() ? local_compact : local_compact.contiguous();
    TORCH_CHECK(lcC.scalar_type() == at::kInt && out.scalar_type() == at::kInt, "i32_as_i16_zigzag requires int32");
    TORCH_CHECK(out.is_contiguous() && lcC.dim() == 2 && out.dim() == 2, "2D contiguous tensors required");
    const uint32_t maxChunk = static_cast<uint32_t>(lcC.size(0));
    const uint32_t packedWidth = static_cast<uint32_t>(lcC.size(1));
    const uint32_t outCols = static_cast<uint32_t>(out.size(1));
    TORCH_CHECK(outCols >= packedWidth && packedWidth <= 4096U, "invalid outCols/packedWidth");
    TORCH_CHECK(seg1_starts.size() == 4 && seg1_lens.size() == 4 && seg2_starts.size() == 4 && seg2_lens.size() == 4,
                "seg vectors must have length 4");
    const uint32_t slotStrideElems = ((maxChunk * packedWidth) + 15U) & ~15U;
    TORCH_CHECK(static_cast<uint64_t>(slotStrideElems) * 4ULL * sizeof(int16_t) <= st.slotBytes,
                "i32_as_i16_zigzag exceeds P2P slotBytes");
    uint64_t seg1[4], seg2[4];
    for (int r = 0; r < 4; ++r) {
        seg1[r] = (static_cast<uint64_t>(static_cast<uint32_t>(seg1_starts[r]))) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(seg1_lens[r])) << 32);
        seg2[r] = (static_cast<uint64_t>(static_cast<uint32_t>(seg2_starts[r]))) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(seg2_lens[r])) << 32);
    }
    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_i32_as_i16_zigzag", launch_rsi_p2p_hccs_allgather_i32_as_i16_zigzag,
        48U,
        lcC.data_ptr(), out.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        seg1[0], seg1[1], seg1[2], seg1[3],
        seg2[0], seg2[1], seg2[2], seg2[3],
        slotStrideElems, packedWidth, outCols, st.myRank, st.worldSize, 0U, 0U);
}

void p2p_hccs_allgather_i32_as_i16_zigzag_sub_out_torch(
    const at::Tensor& local_compact,
    at::Tensor& compact_sub,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens,
    int64_t blk,
    int64_t total_rows) {
    auto& st = get_p2p_state();
    TORCH_CHECK(st.peersReady && st.worldSize == 4, "P2P HCCS not initialized for worldSize=4");
    at::Tensor lcC = local_compact.is_contiguous() ? local_compact : local_compact.contiguous();
    TORCH_CHECK(lcC.scalar_type() == at::kInt && compact_sub.scalar_type() == at::kInt, "i32_as_i16_zigzag_sub requires int32");
    TORCH_CHECK(compact_sub.is_contiguous() && lcC.dim() == 2 && compact_sub.dim() == 2, "2D contiguous tensors required");
    const uint32_t maxChunk = static_cast<uint32_t>(lcC.size(0));
    const uint32_t packedWidth = static_cast<uint32_t>(lcC.size(1));
    const uint32_t outCols = static_cast<uint32_t>(compact_sub.size(1));
    TORCH_CHECK(outCols == packedWidth && packedWidth <= 4096U && blk >= 8 && (blk % 8) == 0 && total_rows > 0, "invalid zigzag_sub args");
    TORCH_CHECK(seg1_starts.size() == 4 && seg1_lens.size() == 4 && seg2_starts.size() == 4 && seg2_lens.size() == 4,
                "seg vectors must have length 4");
    const uint32_t slotStrideElems = ((maxChunk * packedWidth) + 15U) & ~15U;
    TORCH_CHECK(static_cast<uint64_t>(slotStrideElems) * 4ULL * sizeof(int16_t) <= st.slotBytes,
                "i32_as_i16_zigzag_sub exceeds P2P slotBytes");
    uint64_t seg1[4], seg2[4];
    for (int r = 0; r < 4; ++r) {
        seg1[r] = (static_cast<uint64_t>(static_cast<uint32_t>(seg1_starts[r]))) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(seg1_lens[r])) << 32);
        seg2[r] = (static_cast<uint64_t>(static_cast<uint32_t>(seg2_starts[r]))) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(seg2_lens[r])) << 32);
    }
    rsi_launch_async(
        "launch_rsi_p2p_hccs_allgather_i32_as_i16_zigzag", launch_rsi_p2p_hccs_allgather_i32_as_i16_zigzag,
        48U,
        lcC.data_ptr(), compact_sub.data_ptr(),
        st.peerBase[0], st.peerBase[1], st.peerBase[2], st.peerBase[3],
        st.peerFlag[0], st.peerFlag[1], st.peerFlag[2], st.peerFlag[3],
        st.slotBytes,
        seg1[0], seg1[1], seg1[2], seg1[3],
        seg2[0], seg2[1], seg2[2], seg2[3],
        slotStrideElems, packedWidth, outCols, st.myRank, st.worldSize,
        static_cast<uint32_t>(blk), static_cast<uint32_t>(total_rows));
}

void gdn_proj_conv_silu_gating_bnsd_dyn_out_torch(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& dyn_meta,
    at::Tensor& conv_state,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& b_out,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias) {
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = conv_w.is_contiguous() ? conv_w : conv_w.contiguous();
    at::Tensor bC = has_bias ? (conv_b.is_contiguous() ? conv_b : conv_b.contiguous()) : wC;
    at::Tensor aC = (a_log.scalar_type() == at::kFloat && a_log.is_contiguous())
                        ? a_log
                        : a_log.to(at::kFloat).contiguous();
    at::Tensor dtC = (dt_bias.scalar_type() == at::kFloat && dt_bias.is_contiguous())
                         ? dt_bias
                         : dt_bias.to(at::kFloat).contiguous();
    int64_t T = pC.size(0);
    int64_t totalCols = pC.size(1);
    if (T == 0) return;
    int64_t qkvDim = (2 * hk + hv) * d;
    uint32_t convDimLast = (conv_state.dim() >= 3 && conv_state.size(-1) == qkvDim) ? 1U : 0U;
    uint32_t slotStride = (conv_state.dim() >= 2) ? static_cast<uint32_t>(conv_state.stride(0)) : 0U;
    rsi_launch_async(
        "launch_rsi_gdn_proj_conv_silu_gating_bnsd_dyn", launch_rsi_gdn_proj_conv_silu_gating_bnsd_dyn,
        48U,
        pC.data_ptr(), wC.data_ptr(), bC.data_ptr(), aC.data_ptr(), dtC.data_ptr(), wC.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(), g_out.data_ptr(), b_out.data_ptr(),
        dyn_meta.data_ptr(), conv_state.data_ptr(),
        static_cast<uint32_t>(T), static_cast<uint32_t>(totalCols), static_cast<uint32_t>(qkvz_cols),
        static_cast<uint32_t>(hk), static_cast<uint32_t>(hv), static_cast<uint32_t>(d),
        has_bias ? 1U : 0U, 0U, slotStride, convDimLast);
}

void gdn_o_bnsd_gated_rmsnorm_quant_dyn_out_torch(
    const at::Tensor& ob,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    const at::Tensor& dyn_meta,
    const at::Tensor& final_state,
    at::Tensor& ssm_state,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t z_col_off,
    double eps,
    int64_t act_id) {
    at::Tensor obC = ob.is_contiguous() ? ob : ob.contiguous();
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = weight.is_contiguous() ? weight : weight.contiguous();
    at::Tensor fsC = (final_state.scalar_type() == at::kFloat && final_state.is_contiguous())
                         ? final_state
                         : final_state.to(at::kFloat).contiguous();
    int64_t hv = obC.size(1);
    int64_t obSeqLen = obC.size(2);
    int64_t headDim = obC.size(3);
    int64_t tPad = pC.size(0);
    int64_t packedStride = pC.size(1);
    if (tPad == 0) return;
    uint32_t wIsFp32 = (wC.scalar_type() == at::kFloat) ? 1U : 0U;
    uint32_t ssmIsFp32 = (ssm_state.scalar_type() == at::kFloat) ? 1U : 0U;
    uint32_t ssmSlotStride = (ssm_state.dim() >= 2) ? static_cast<uint32_t>(ssm_state.stride(0)) : 0U;
    rsi_launch_async(
        "launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant_dyn", launch_rsi_gdn_o_bnsd_gated_rmsnorm_quant_dyn,
        48U,
        obC.data_ptr(), pC.data_ptr(), wC.data_ptr(), out_q.data_ptr(), out_s.data_ptr(),
        dyn_meta.data_ptr(), fsC.data_ptr(), ssm_state.data_ptr(),
        static_cast<uint32_t>(tPad), static_cast<uint32_t>(obSeqLen),
        static_cast<uint32_t>(packedStride), static_cast<uint32_t>(z_col_off),
        static_cast<uint32_t>(hv), static_cast<uint32_t>(headDim),
        static_cast<float>(eps), static_cast<uint32_t>(act_id), wIsFp32,
        ssmSlotStride, ssmIsFp32);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> split_qkv_rmsnorm_mrope_gate_out_torch(
    const at::Tensor& qkv,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    at::Tensor& gate_output,
    double eps,
    double weight_offset,
    int64_t sec_t,
    int64_t sec_h,
    int64_t sec_w,
    bool is_interleaved) {
    at::Tensor qkvC = qkv.is_contiguous() ? qkv : qkv.contiguous();
    at::Tensor qwC = q_weight.is_contiguous() ? q_weight : q_weight.contiguous();
    at::Tensor kwC = k_weight.is_contiguous() ? k_weight : k_weight.contiguous();
    at::Tensor csC = cos_sin.is_contiguous() ? cos_sin : cos_sin.contiguous();
    int64_t numTokens = qkvC.size(0);
    auto opts = qkvC.options();
    at::Tensor qOut = at::empty({numTokens, 1024}, opts);
    at::Tensor kOut = at::empty({numTokens, 256}, opts);
    at::Tensor vOut = at::empty({numTokens, 256}, opts);
    if (numTokens == 0) return {qOut, kOut, vOut};
    TORCH_CHECK(qkvC.size(1) == 2560 && gate_output.is_contiguous(), "split_qkv_rmsnorm_mrope_gate expects [T,2560]");
    TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3 && positions.scalar_type() == at::kLong, "positions must be [3,T] int64");
    uint32_t cacheRows = static_cast<uint32_t>(csC.size(0));
    uint32_t cacheStride = static_cast<uint32_t>(csC.stride(0));
    uint64_t posStrideAxis = static_cast<uint64_t>(positions.stride(0));
    uint64_t posStrideTok = static_cast<uint64_t>(positions.stride(1));
    uint32_t wIsFp32 = (qwC.scalar_type() == at::kFloat) ? 1U : 0U;
    rsi_launch_async(
        "launch_rsi_split_qkv_rmsnorm_mrope_gate", launch_rsi_split_qkv_rmsnorm_mrope_gate,
        48U,
        qkvC.data_ptr(), qwC.data_ptr(), kwC.data_ptr(), csC.data_ptr(), positions.data_ptr(),
        qOut.data_ptr(), kOut.data_ptr(), vOut.data_ptr(), gate_output.data_ptr(),
        static_cast<uint32_t>(numTokens), cacheRows, cacheStride,
        posStrideAxis, posStrideTok,
        static_cast<float>(eps), static_cast<float>(weight_offset),
        static_cast<uint32_t>(sec_t), static_cast<uint32_t>(sec_h), static_cast<uint32_t>(sec_w),
        is_interleaved ? 1U : 0U, wIsFp32);
    return {qOut, kOut, vOut};
}

void qsa_union_bitmap_out_torch(
    const at::Tensor& compact_indices,
    const at::Tensor& visible_lengths,
    const at::Tensor& group_row_map,
    at::Tensor& union_idx_out,
    at::Tensor& union_count_out,
    at::Tensor& exact_mask_out,
    bool fill_tail) {
    at::Tensor cC = compact_indices.is_contiguous() ? compact_indices : compact_indices.contiguous();
    at::Tensor vC = visible_lengths.is_contiguous() ? visible_lengths : visible_lengths.contiguous();
    at::Tensor mC = group_row_map.is_contiguous() ? group_row_map : group_row_map.contiguous();
    TORCH_CHECK(cC.dim() == 2 && cC.scalar_type() == at::kInt, "compact_indices must be 2D int32");
    TORCH_CHECK(vC.dim() == 1 && vC.scalar_type() == at::kInt, "visible_lengths must be 1D int32");
    TORCH_CHECK(mC.dim() == 2 && mC.size(1) == 8 && mC.scalar_type() == at::kInt, "group_row_map must be [G,8] int32");
    int64_t rows = cC.size(0);
    int64_t inputGroups = cC.size(1);
    int64_t groups = mC.size(0);
    int64_t outputWidth = union_idx_out.size(-1);
    TORCH_CHECK(inputGroups <= 1024, "inputGroups > 1024 not supported by bitmap kernel");
    TORCH_CHECK(union_idx_out.is_contiguous() && union_count_out.is_contiguous() && exact_mask_out.is_contiguous(),
                "union output buffers must be contiguous");
    if (groups == 0) return;
    rsi_launch_async(
        "launch_rsi_qsa_union_bitmap", launch_rsi_qsa_union_bitmap,
        48U,
        cC.data_ptr(), vC.data_ptr(), mC.data_ptr(),
        union_idx_out.data_ptr(), union_count_out.data_ptr(), exact_mask_out.data_ptr(),
        static_cast<uint32_t>(rows), static_cast<uint32_t>(groups),
        static_cast<uint32_t>(inputGroups), static_cast<uint32_t>(outputWidth),
        fill_tail ? 1U : 0U);
}

void update_gdn_dyn_meta_4g_torch(
    const at::Tensor& c0, const at::Tensor& c1, const at::Tensor& c2, const at::Tensor& c3,
    const at::Tensor& p0, const at::Tensor& p1, const at::Tensor& p2, const at::Tensor& p3,
    const at::Tensor& slot_grp_map,
    at::Tensor& dyn_meta_tbl,
    int64_t act_t,
    int64_t n_slots) {
    if (n_slots <= 0) return;
    uint32_t cIsI64 = (c0.scalar_type() == at::kLong) ? 1U : 0U;
    uint32_t pIsI64 = (p0.scalar_type() == at::kLong) ? 1U : 0U;
    rsi_launch_stream_only_async(
        "launch_rsi_update_gdn_dyn_meta_4g", launch_rsi_update_gdn_dyn_meta_4g,
        c0.data_ptr(), c1.data_ptr(), c2.data_ptr(), c3.data_ptr(),
        p0.data_ptr(), p1.data_ptr(), p2.data_ptr(), p3.data_ptr(),
        slot_grp_map.data_ptr(), dyn_meta_tbl.data_ptr(),
        static_cast<uint32_t>(act_t), static_cast<uint32_t>(n_slots), cIsI64, pIsI64);
}

std::tuple<at::Tensor, at::Tensor> se_swiglu_gate_split_torch(
    const at::Tensor& mg,
    int64_t inter_dim,
    int64_t router_dim,
    int64_t gate_col) {
    at::Tensor mgC = mg.is_contiguous() ? mg : mg.contiguous();
    TORCH_CHECK(mgC.dim() == 2 && mgC.scalar_type() == at::kBFloat16, "se_swiglu_gate_split expects 2D BF16");
    int64_t M = mgC.size(0);
    int64_t nTot = mgC.size(1);
    TORCH_CHECK((nTot % 16) == 0 && (inter_dim % 16) == 0 && (router_dim % 16) == 0 && (gate_col % 16) == 0,
                "se_swiglu_gate_split dims must be 16-aligned");
    TORCH_CHECK(inter_dim > 0 && inter_dim <= 1024 && router_dim >= 0 && router_dim <= 512 && gate_col + 16 <= nTot,
                "se_swiglu_gate_split dims out of range");
    at::Tensor gaOut = at::empty({M, inter_dim}, mgC.options());
    at::Tensor rtOut = (router_dim > 0) ? at::empty({M, router_dim}, mgC.options().dtype(at::kFloat))
                                        : at::empty({0}, mgC.options().dtype(at::kFloat));
    if (M == 0) return {gaOut, rtOut};
    rsi_launch_async(
        "launch_rsi_se_swiglu_gate_split", launch_rsi_se_swiglu_gate_split,
        48U,
        mgC.data_ptr(), gaOut.data_ptr(),
        (router_dim > 0) ? rtOut.data_ptr() : gaOut.data_ptr(),
        static_cast<uint32_t>(M), static_cast<uint32_t>(nTot),
        static_cast<uint32_t>(inter_dim), static_cast<uint32_t>(router_dim),
        static_cast<uint32_t>(gate_col));
    return {gaOut, rtOut};
}

void gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out_torch(
    const at::Tensor& ob,
    const at::Tensor& corr1,
    const at::Tensor& corr2,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    const at::Tensor& dyn_meta,
    const at::Tensor& final_state,
    at::Tensor& ssm_state,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t t1,
    int64_t t2,
    int64_t z_col_off,
    double eps,
    int64_t act_id) {
    at::Tensor obC = ob.is_contiguous() ? ob : ob.contiguous();
    at::Tensor c1C = corr1.is_contiguous() ? corr1 : corr1.contiguous();
    at::Tensor c2C = corr2.is_contiguous() ? corr2 : corr2.contiguous();
    at::Tensor pC = packed_qkvzba.is_contiguous() ? packed_qkvzba : packed_qkvzba.contiguous();
    at::Tensor wC = weight.is_contiguous() ? weight : weight.contiguous();
    at::Tensor fsC = (final_state.scalar_type() == at::kFloat && final_state.is_contiguous())
                         ? final_state
                         : final_state.to(at::kFloat).contiguous();
    int64_t hv = obC.size(1);
    int64_t obSeqLen = obC.size(2);
    int64_t headDim = obC.size(3);
    int64_t tPad = pC.size(0);
    int64_t packedStride = pC.size(1);
    if (tPad == 0) return;
    uint32_t wIsFp32 = (wC.scalar_type() == at::kFloat) ? 1U : 0U;
    uint32_t ssmIsFp32 = (ssm_state.scalar_type() == at::kFloat) ? 1U : 0U;
    uint32_t ssmSlotStride = (ssm_state.dim() >= 2) ? static_cast<uint32_t>(ssm_state.stride(0)) : 0U;
    rsi_launch_async(
        "launch_rsi_gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn", launch_rsi_gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn,
        48U,
        obC.data_ptr(), c1C.data_ptr(), c2C.data_ptr(),
        pC.data_ptr(), wC.data_ptr(), out_q.data_ptr(), out_s.data_ptr(),
        dyn_meta.data_ptr(), fsC.data_ptr(), ssm_state.data_ptr(),
        static_cast<uint32_t>(tPad), static_cast<uint32_t>(obSeqLen),
        static_cast<uint32_t>(t1), static_cast<uint32_t>(t2),
        static_cast<uint32_t>(packedStride), static_cast<uint32_t>(z_col_off),
        static_cast<uint32_t>(hv), static_cast<uint32_t>(headDim),
        static_cast<float>(eps), static_cast<uint32_t>(act_id), wIsFp32,
        ssmSlotStride, ssmIsFp32);
}

}  // namespace rsi_ascendc
