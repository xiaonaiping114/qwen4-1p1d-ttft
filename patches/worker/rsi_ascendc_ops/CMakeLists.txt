cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(rsi_ascendc_ops LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('torch_npu').origin))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

add_library(rsi_ascendc_ops SHARED
    op_kernel/rsi_qsa_pack_kernel.asc
    op_kernel/rsi_hc_combine_kernel.asc
    op_kernel/rsi_comm_pack_kernel.asc
    op_kernel/rsi_textgr_kernel.asc
    op_kernel/rsi_decode_textgr_kernel.asc
    op_kernel/rsi_decode_tgr_fast_small.asc
    op_kernel/rsi_w4_meta_sample.asc
    op_kernel/rsi_w5_decode_ops.asc
    op_kernel/rsi_w6_dispatch_ops.asc
    op_kernel/rsi_w7_ops.asc
    op_kernel/rsi_fast_triton_kernel.asc
    op_kernel/rsi_rope_qsa_kernel.asc
    op_kernel/rsi_vit_fast_kernel.asc
    op_kernel/rsi_p2p_hccs_kernel.asc
    op_kernel/rsi_p2p_qsp_kernel.asc
    op_kernel/rsi_gdn_pp_kernel.asc
    op_kernel/rsi_qsa_split_mrope_kernel.asc
    op_kernel/rsi_qsa_union_kernel.asc
    op_extension/rsi_ops_torch.cpp
    op_extension/rsi_p2p_hccs_host.cpp
    op_extension/register.cpp
)

target_include_directories(rsi_ascendc_ops PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_extension
    ${Python3_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${ACL_INCLUDE_DIR}
)

target_link_libraries(rsi_ascendc_ops PRIVATE
    torch_npu
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
    ascendcl
    ascendc_runtime
)

target_link_directories(rsi_ascendc_ops PRIVATE
    ${ACL_LIB_DIR}
    "$ENV{ASCEND_HOME_PATH}/aarch64-linux/lib64"
    ${TORCH_NPU_LIBRARIES}
)

target_compile_options(rsi_ascendc_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

message(STATUS "TORCH_LIBRARY module 'librsi_ascendc_ops.so' will be built for Ascend 910B1 (dav-2201)")
