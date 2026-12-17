#pragma once

#include <cstdlib>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace rsi_ascendc {

inline bool rsi_use_async_dispatch() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("RSI_ASYNC_OP_DISPATCH");
        if (env != nullptr &&
            (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "False") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

template <typename Fn, typename... Args>
inline void rsi_launch_async(const char* op_name, Fn fn, uint32_t blockDim, Args... args) {
    static_assert((std::is_trivially_copyable_v<std::decay_t<Args>> && ...),
                  "rsi_launch_async args must be trivially copyable (raw ptrs / scalars only)");
    if (!rsi_use_async_dispatch()) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        fn(blockDim, aclStream, args...);
        return;
    }
    const auto task_stream = c10_npu::getCurrentNPUStream();
    auto args_tuple = std::make_tuple(args...);
    auto submit = [fn, blockDim, task_stream, args_tuple]() -> int {
        const aclrtStream aclStream = task_stream.stream(false);
        std::apply(
            [&](auto... unpacked) {
                fn(blockDim, aclStream, unpacked...);
            },
            args_tuple);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(op_name, submit);
}

template <typename Fn, typename... Args>
inline void rsi_launch_custom_async(const char* op_name, Fn fn, uint32_t blockDim, void* l2Ctrl, Args... args) {
    static_assert((std::is_trivially_copyable_v<std::decay_t<Args>> && ...),
                  "rsi_launch_custom_async args must be trivially copyable (raw ptrs / scalars only)");
    if (!rsi_use_async_dispatch()) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        fn(blockDim, l2Ctrl, aclStream, args...);
        return;
    }
    const auto task_stream = c10_npu::getCurrentNPUStream();
    auto args_tuple = std::make_tuple(args...);
    auto submit = [fn, blockDim, l2Ctrl, task_stream, args_tuple]() -> int {
        const aclrtStream aclStream = task_stream.stream(false);
        std::apply(
            [&](auto... unpacked) {
                fn(blockDim, l2Ctrl, aclStream, unpacked...);
            },
            args_tuple);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(op_name, submit);
}

template <typename Fn, typename... Args>
inline void rsi_launch_stream_only_async(const char* op_name, Fn fn, Args... args) {
    static_assert((std::is_trivially_copyable_v<std::decay_t<Args>> && ...),
                  "rsi_launch_stream_only_async args must be trivially copyable (raw ptrs / scalars only)");
    if (!rsi_use_async_dispatch()) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        fn(aclStream, args...);
        return;
    }
    const auto task_stream = c10_npu::getCurrentNPUStream();
    auto args_tuple = std::make_tuple(args...);
    auto submit = [fn, task_stream, args_tuple]() -> int {
        const aclrtStream aclStream = task_stream.stream(false);
        std::apply(
            [&](auto... unpacked) {
                fn(aclStream, unpacked...);
            },
            args_tuple);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2(op_name, submit);
}

}  // namespace rsi_ascendc
