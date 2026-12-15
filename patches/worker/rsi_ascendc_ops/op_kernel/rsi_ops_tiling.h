#pragma once
#include <cstdint>

struct RsiQsaPackTiling {
    uint32_t rows;
    uint32_t numRequests;
    uint32_t blockTopk;
    uint32_t compressRatio;
    uint32_t outputWidth;
    uint32_t alignedWidth;
    uint32_t strideBlocksRow;
    uint32_t strideSeqLens;
    uint32_t strideOutputRow;
    uint32_t usedCoreNum;
    uint32_t qpIsInt64;
};

struct RsiHcCombineTiling {
    uint32_t rows;
    uint32_t hcCount;
    uint32_t groupDim;
    uint32_t usedCoreNum;
    uint32_t isInt8Fused;  // 0 = BF16 block_output, 1 = INT8 q + FP32 per-channel scale
};
