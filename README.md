# Qwen4-35B-A3B W4A8 on 8× Ascend 910B1 · 1P1D TTFT & TPOT Optimization

**Wave 7.10 单并发 TTFT 344.61 ms，TPOT 7.05 ms/token，16 并发输出吞吐 601.05 tok/s。** 相比 V0，单并发首 token 延迟降低 82.2%。相比 Wave 6，首 token 提前 76.40 ms，单并发 TPOT 降低 13.4%，16 并发全量吞吐提高 9.7%。

[默认配置 · Wave 7.10](config/w7_10_sub7_breakthrough.json) 使用单机 4 卡 Prefill 和 4 卡 Decode。每条请求包含约 10,000 个文本 token 和 16 张 512 × 512 图片，最多生成 512 个 token。全量 MME 得分 **1,956.37**，逐题准确率 **79.06%**。

[![单并发演进，Wave 7.10 平均 TTFT 344.61 ms，TPOT 7.05 ms/token](docs/ttft-c1-wave710.svg)](docs/ttft-c1-wave710.svg)

[![16 并发演进，Wave 7.10 平均 TTFT 3,931.85 ms，TPOT 12.26 ms/token](docs/ttft-c16-wave710.svg)](docs/ttft-c16-wave710.svg)

点击图片可放大。两张原图保留到 Wave 6，右侧续接 9 个 Wave 7 节点。纵轴为平均 TTFT，每个新增节点同时标出 TPOT。下表列出主要版本，[完整实验表](docs/experiments.md)包含中间版本和未采用的方案。

| 版本 | C1 TTFT | C1 TPOT | C1 吞吐 | C16 TTFT | C16 TPOT | C16 吞吐 | MME 总分 | Exact Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [V0 基线](config/b3_off_baseline.json) | 1,938.2 | 9.74 | 74.04 | 14,603.8 | 12.19 | 291.76 | 1,920.78 | 77.59% |
| [Exp 38](config/ttft_38_1p1d_aclgraph_gdn_fastasgi_mtpfix_wave15.json) | 454.4 | 9.92 | 92.65 | 4,720.5 | 13.96 | 521.99 | 1,923.45 | 78.35% |
| [Exp 43](config/ttft_43_1p1d_fastmeta_mergedse_backbone_wave20.json) | 442.4 | 9.71 | 94.72 | 4,675.4 | 14.03 | 520.44 | 未全测 | 未全测 |
| [009](config/ag_iter_009_v215_4kalign_mme1930.json) | 423.20 | 9.82 | 94.06 | 4,091.70 | 14.60 | 536.85 | 1,930.06 | 77.25% |
| Wave 4 | 421.94 | 8.63 | 106.00 | 4,594.83 | 13.25 | 540.68 | 1,836.99 | 76.75% |
| Wave 5 | 420.85 | 8.61 | 106.22 | 4,597.95 | 13.24 | 535.73 | 1,875.86 | 76.92% |
| [Wave 6](config/w6_pd_dispatch_cpp.json) | 421.01 | 8.14 | 111.75 | 4,580.27 | 13.22 | 547.98 | 1,957.74 | 79.19% |
| Wave 7.1 | 387.12 | 8.39 | 109.46 | 4,367.21 | 12.99 | 562.76 | 1,990.25 | 79.40% |
| Wave 7.6C | 382.45 | 7.16 | 126.63 | 4,250.71 | 12.16 | 584.47 | 2,014.64 | 79.70% |
| Wave 7.7B | 370.78 | 7.09 | 128.21 | 4,091.19 | 12.17 | 594.00 | 1,948.55 | 79.02% |
| Wave 7.8 | 365.98 | 7.07 | 128.73 | 4,107.08 | 12.25 | 592.41 | 1,969.04 | 79.11% |
| Wave 7.9 | 350.18 | 7.03 | 129.89 | 3,949.19 | 12.07 | 598.77 | 1,924.43 | 78.98% |
| **Wave 7.10** | **344.61** | **7.05** | **129.76** | **3,931.85** | **12.26** | **601.05** | **1,956.37** | **79.06%** |

C1、C16 分别表示单并发和 16 并发。TTFT 为平均首 token 延迟（ms），TPOT 为首 token 之后每个输出 token 的平均耗时（ms/token），两列吞吐均为对应并发下的输出吞吐量（tok/s），按该阶段生成的 token 总数除以阶段总耗时计算。

**全量与稳态**　首页统计全部 64 条并发请求，吞吐包含轮间等待。只看后三轮，Wave 7.10 的平均 TTFT 约为 3,367 ms，扣除轮间等待的吞吐约为 677.1 tok/s。

**为什么选 Wave 7.10**　相比 Wave 7.9，单并发首 token 提前 5.57 ms，16 并发全量吞吐增加 2.28 tok/s，MME 提高 31.94 分。代价是单并发和 16 并发 TPOT 分别增加 0.02 和 0.19 ms/token。全量 MME 答对 1,877 / 2,374 题，未知答案和服务错误均为 0，超过 1,905.8 分的门槛。Wave 7.6C 的 MME 总分在本系列中最高。

## 实验环境

| 项目 | 实测设置 |
|---|---|
| 服务器 | 昇腾 A2 单机，8 × Ascend 910B1，每卡 64 GiB，HCCS 全互联。Kunpeng 920，192 vCPU，8 个 NUMA 节点，1.5 TiB 内存 |
| Docker 镜像 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`，实测本地镜像 ID 前缀 `0e8b443dc96e` |
| 推理框架 | vLLM 0.34.0，V2 ModelRunner，vLLM Ascend，MooncakeConnectorV2，AscendC 目标架构 `dav-2201` |
| 模型 | `Qwen4-35B-A3B-w4a8`，40 层（30 GDN + 10 QSA），256 个专家，BF16 KV，MTP 每步最多 2 个草稿 token，Engram 卸载到 CPU |
| 并行策略 | P 使用 0–3 卡，D 使用 4–7 卡。两端各 TP4、EP4、DP1、PP1，块大小 1,024，上下文上限 262,144，最多 32 条序列 |
| Wave 7.10 | P 每批最多 16,384 token，PIECEWISE 图模式，ViT 按图片并行。D 每批最多 8,192 token，FULL_AND_PIECEWISE。两端关闭前缀缓存和多模态处理器缓存 |

[vLLM Ascend 官方 Qwen4 教程](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen4-35B-A3B.html) 将该 A2 镜像列为实验性支持。官方参考组合为 HDK 26.2.RC1、CANN 9.3.0、torch_npu 2.10.0.post7、vLLM 0.34.0（`65ada0c4`）和基于 0.34.0rc1 的 vLLM Ascend。镜像标签可能更新，比较结果时请同时记录镜像 ID、权重版本和驱动版本。

### 一条请求怎么走

```text
客户端 ──► Proxy :18510 ──► Prefill :18511  (NPU 0–3) ──► 图像预处理与视觉编码
              │                 │
              │                 └── Mooncake KV 传输 33610 → 33630
              └────────────► Decode  :18513  (NPU 4–7) ──► 后续 token
```

从 Exp 8 开始，流式聊天请求的第一个 token 由 P 端生成，代理收到后立即发给客户端。D 端复用这个 token 和已处理的输入，接着生成后续内容。这样，用户看到首个 token 之前无需再等 D 端完成 KV 拉取和首步调度。KV 传输仍会影响后续输出，因此同时观察 TPOT、吞吐和 MTP 接受率。

## 代码改动

[安装脚本](setup.sh) 先复制 vLLM 和 vLLM Ascend，再把公共补丁与编译好的算子装入副本。Wave 7.10 的[框架补丁](patches/wave710/framework.patch)涵盖 9 个 vLLM 和 16 个 vLLM Ascend 文件，启动时按配置只读挂载。原镜像和外部源码目录保持原样。

### Wave 7.10 相比 Wave 6 改了什么

| 环节 | 改动 | 源码 |
|---|---|---|
| P 端 MoE | 每张 P 卡复制 256 个 W4A8 专家，直接处理本地序列分片，省去 MoE 前后的聚合与归约。共享专家与路由专家并行执行 | [本地 MoE](patches/worker/patch_rsi_moe_sp_fast.py) · [权重加载](patches/wave710/framework.patch) |
| P 端注意力与图像 | Q/O 按两卡分组，单请求时让 KV 和门控投影与索引计算并行。ViT 预处理直接写入锁页内存 | [QSA](patches/worker/patch_rsi_qsa_preag_quant.py) · [ViT](patches/worker/patch_rsi_vit_opt.py) |
| D 端投机解码 | 每步草稿上限从 3 调为 2，启用本地 argmax、HCCS 跨卡选优和融合贪心验证，恢复单 token 图捕获 | [MTP](patches/worker/patch_rsi_mtp_local_argmax.py) · [Wave 7 算子](patches/worker/rsi_ascendc_ops/op_kernel/rsi_w7_ops.asc) |
| D 端计算与通信 | 融合 QSA 元数据构造及门控计算，在小批量 MoE 上使用 P2P 归约，合并共享专家加法、归约和 HC | [HCCS 内核](patches/worker/rsi_ascendc_ops/op_kernel/rsi_p2p_hccs_kernel.asc) · [C++ 封装](patches/worker/rsi_ascendc_ops/op_extension/rsi_p2p_hccs_host.cpp) |
| CPU 调度 | 调整 P 端 Sidecar 核列表，减少与 D 端计算的争用，绑定 Worker 和 Decode EngineCore 的 CPU | [NUMA](patches/worker/patch_rsi_numa_bind.py) · [EngineCore](patches/wave710/framework.patch) |

**精度适用范围**　P 端 QSA 的 top-k 设为 508，D 端沿用模型默认值。D 端启用 W8A8 输出头，MoE 剪枝关闭。MME 评估短提示下的图文问答，无法据此判断长上下文任务的精度变化。部署前建议用实际业务数据复测。

### 沿用的 C++ 和 AscendC 实现

| 环节 | 改动 | 源码 |
|---|---|---|
| 请求转发 | P 端首 token 直出，D 端复用输入和首 token | [C++17 代理](proxy/rsi_pd_proxy.cpp) |
| P 端图片处理 | 16 路 HTTP 预取，16 个解码线程调用 libjpeg，将 RGB 像素按 CHW 布局写入共享内存 | [C++ 取图与解码](patches/platform/patch_mm_opt/rsi_http_fast.cpp) · [流水线](patches/platform/patch_mm_opt/http_pipeline.py) |
| D 端请求准备 | C++ 将 Base64 解码为 token ID 并校验词表范围，复用 P 端传递的位置偏移 | [输入复用](patches/platform/patch_rsi_pd_skip_decode_mm.py) · [ASGI](patches/platform/patch_rsi_fast_asgi.py) |
| D 端模型执行 | 在小批量 Decode 上融合 HCCS 归约和 HC | [HCCS](patches/worker/rsi_ascendc_ops/op_kernel/rsi_p2p_hccs_kernel.asc) · [TextGR](patches/worker/patch_rsi_textgr_fast.py) |
| D 端图外调度 | 将准备输入、统计草稿、回写草稿三组共 25 次下发融合为 3 个 AscendC 核，分别为 7 合 1、10 合 1、8 合 1 | [Wave 6 内核](patches/worker/rsi_ascendc_ops/op_kernel/rsi_w6_dispatch_ops.asc) · [C++ 封装与注册](patches/worker/rsi_ascendc_ops/op_extension) |

[AscendC 算子目录](patches/worker/rsi_ascendc_ops) 含 18 个 `.asc` 文件。构建清单见 [CMakeLists.txt](patches/worker/rsi_ascendc_ops/CMakeLists.txt)。仅 D 端打开 `RSI_W6_FUSED_DISPATCH` 和 `RSI_W6_D_RENDER_FAST`。P、D 都打开 W5 贪心采样和 QSA 长度计算，关闭 W5 槽映射和草稿更新开关。

### 优化历程

| 阶段 | 主要改动及实现位置 | 单并发 TTFT |
|---|---|---:|
| V0 → V4 | [Sidecar](patches/platform/patch_mm_opt) 多进程解码与共享内存传图，HCCS 组内通信，单块 Prefill，[ViT 并行](patches/worker/patch_rsi_vit_opt.py) 和 [MTP 局部 argmax](patches/worker/patch_rsi_mtp_local_argmax.py) | 1,144.3 ms |
| Exp 1–8 | 修复 HC Combine 补丁加载，启用 INT8 通信和安全图切分，加入 [C++17 代理](proxy/rsi_pd_proxy.cpp) 与[首 token 复用](patches/platform/patch_rsi_first_token_reuse.py) | 795.9 ms |
| Exp 10–17 | [INT8 FlashComm1](patches/worker/patch_rsi_int8_flashcomm1.py) 压缩集合通信，让共享专家和 [MoE 路由](patches/worker/patch_rsi_moe_sp_fast.py) 在本地序列分片计算，修复异步 MTP 同步 | 636.0 ms |
| Exp 18–28 | [AscendC](patches/worker/rsi_ascendc_ops) 融合 TextGR、PLE、量化和归约，[QSA](patches/worker/patch_rsi_qsa_sp.py) 分摊索引工作，[HCCS P2P](patches/worker/patch_rsi_p2p_hccs.py) 减少跨卡等待 | 503.95 ms |
| Exp 30–38 | [GDN 并行前缀与图捕获](patches/worker/patch_rsi_gdn_parallel_prefix.py)，按路由统计[重排专家](patches/worker/patch_rsi_moe_balanced_ep.py)，[Prefill MTP](patches/worker/patch_rsi_prefill_mtp_cache_only.py) 只写所需 KV | 454.4 ms |
| Exp 39–43 | [C++ epoll 预取图片](patches/platform/patch_mm_opt/rsi_http_fast.cpp)，[ASGI 提前触发](patches/platform/patch_rsi_fast_asgi.py)，合并共享专家和路由矩阵乘，复用 [GDN 元数据及图更新资源](patches/worker/patch_rsi_mallm_backbone_opt.py) | 442.4 ms |
| Exp 44–46 | [GDN](patches/worker/patch_rsi_gdn_parallel_prefix.py) 第三阶段融合、FP32 路由、QSA MRoPE 和[边取图边分发](patches/platform/patch_mm_opt/http_pipeline.py) | 427.81 ms |
| Exp 47–51 | 调整 ViT 和 HTTP 并发，隔离图捕获与普通执行的 GDN 工作区，改用 [OpCommand 异步下发](patches/worker/rsi_ascendc_ops/op_extension/rsi_async_dispatch.h) | 426.05 ms |
| Exp 52–54 | [40 层 LPT v2](config/moe_ep4_lpt_perm_v2.json) 重排专家，评估 QSA 独立图与 [ND 输出投影](patches/worker/patch_rsi_qsa_preag_quant.py) | 429.67 ms |
| **009** | [V2.15 BF16 算子](patches/worker/rsi_ascendc_ops) 和 [4 KiB 槽对齐](config/cache_overlay.py)，保留 ND 投影，关闭独立 QSA 图及两端 LM head W8A8 | **423.20 ms** |
| Wave 1–3 | 优化 ViT 同步和 Decode 小批量计算，修复 ASGI 流式处理 | 425.69 ms |
| Wave 4 | C++ JPEG 解码、元数据与采样融合 | 421.94 ms |
| Wave 5 | HCCS 归约与 HC 融合、AscendC 贪心采样 | 420.85 ms |
| Wave 6 | Decode 图外调度融合和 C++ token 校验 | 421.01 ms |
| Wave 7.1–7.4 | 本地 MoE、P2P 采样与融合验证 | 380.34 ms |
| Wave 7.6C–7.7B | MTP 双草稿、QSA 打包和单 token 图捕获 | 370.78 ms |
| Wave 7.8–7.9 | 双卡 Q/O、ViT 直接写入锁页内存、缩小 P 端 QSA 候选集 | 350.18 ms |
| **Wave 7.10** | P 端计算重叠、D 端门控融合与 CPU 绑核 | **344.61 ms** |

### 配置与历史复现

- **缓存布局**　P、D 共用只读 `cache_config.py`，按至少 512 字节对齐区域，按至少 4,096 字节对齐整个槽。两端布局必须一致。
- **专家布局**　P 端启用 `RSI_PREFILL_SP_LOCAL_MOE=1`，显存利用率参数设为 0.65。D 端保留 [40 层 EP4 排列](config/moe_ep4_lpt_perm_v2.json)，显存利用率参数设为 0.85。
- **历史版本**　不同版本的框架补丁分开挂载，公共补丁和算子随当前源码一起编译。严格复现旧版时，请分别使用 [Wave 6 源码快照](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/tree/e6a3f1a90398e498dfc7601c10c1ae986450ed76) 或 [009 源码快照](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/tree/61af022d98f141cf3f596fc75f4d8640375d40f0) 在新目录编译。

## 部署与复现

### 1. 准备独立的八卡环境

宿主机需要 Linux、Git、Bash、Python 3、curl、Docker、Ascend 容器运行时和可用的 `npu-smi`。容器需具备 CANN 编译工具链、CMake、g++、PyTorch、torch_npu、Mooncake、torchvision、pyzmq、aiohttp、pandas、Pillow 和 transformers。C++ JPEG 解码依赖镜像中兼容 libjpeg 62 的 64 位 ABI，请使用与实测匹配的镜像。请使用可信的专用测试机。后端采用 host 网络、特权容器和 `--trust-remote-code`，HTTP 服务绑定本机回环地址，不应直接对公网开放。

```bash
git clone https://github.com/xiaonaiping114/qwen4-1p1d-ttft.git
cd qwen4-1p1d-ttft
docker pull quay.io/ascend/vllm-ascend:qwen4-35b-a3b
docker image inspect --format '{{.Id}}' quay.io/ascend/vllm-ascend:qwen4-35b-a3b
npu-smi info
npu-smi info -t topo
ip -br addr
cp .env.example .env
```

按[官方教程](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen4-35B-A3B.html)准备 A2 用的 `Eco-Tech/Qwen4-35B-A3B-w4a8` 权重和 tokenizer。在本机 `.env` 填写 `WEIGHTS`（含 config.json 的绝对目录）、`LOCAL_IP`（通信网卡 IPv4）和 `NIC`（该网卡名）。文件使用 Bash 赋值语法，默认被 Git 忽略。若 CPU 拓扑不同，请先核对配置中的 `VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET`、[NUMA 绑核表](patches/worker/patch_rsi_numa_bind.py) 和 [Decode EngineCore 的 CPU 列表](patches/wave710/framework.patch)（搜索 `RSI_W7_PIN_D_CORE`）。

**基础源码要求**　原实验从已部署的容器复制了两个框架目录。默认从镜像的 `/vllm-workspace/` 提取。若镜像缺少对应模块，请将 `BASE_SRC` 指向包含配套 `vllm/` 和 `vllm-ascend/` 的本地父目录。安装前会检查 `vllm_ascend/patch/` 下的 `platform/patch_qwen4_config.py`、`platform/patch_qwen4_frontend.py`、`platform/patch_qsa_roce_graph.py` 和 `worker/patch_qsa_perf.py`。这些文件由基础环境提供，本仓库不含完整框架。缺失时不要直接关闭图切分，早期实验曾因此出现生成错误。

### 2. 编译并启动

```bash
bash setup.sh
bash config/launch_rsi.sh img-server
bash config/launch_rsi.sh start
bash config/launch_rsi.sh status
curl -fsS http://127.0.0.1:18510/v1/models
curl -fsS http://127.0.0.1:8888/count
```

[setup.sh](setup.sh) 只需在新目录执行一次。它准备 `src/` 框架副本，编译 `librsi_ascendc_ops.so`、`librsi_http_fast.so` 与 `rsi_pd_proxy`，再生成 2,048 张测试图。已有 `src/` 时会退出。默认启动 Wave 7.10，P、D 均健康后才启动代理。基线用 Python 代理，Wave 7.10、Wave 6、009、Exp 38 和 Exp 43 用 C++ 代理，带 `--strip-d-messages --reuse-prefilled-tokens`。发布脚本将 C++ 代理放进同镜像的独立 CPU 容器，历史实验在宿主机直接运行它。

安装阶段，[补丁脚本](config/framework_overlay.py) 分别在 `src/wave6/` 和 `src/wave710/` 下从基础源码生成独立副本。若 Git 报补丁无法应用，请核对基础源码版本。编译后自动检查 C++ token 解码、词表校验和 JPEG 动态库符号。已有旧版部署时请另建目录重新编译。

启动 Wave 7.10、Wave 6 或 009 时，[启动脚本](config/launch_rsi.sh) 从本地副本 `src/vllm-ascend/vllm_ascend/models/qwen4_exp/cache_config.py` 生成 `src/cache_config_009.py`，只读挂载到 P 和 D。基础文件缺失、替换位置不唯一或已有副本冲突时会停止。若提示哈希与 009 参考文件不同，请检查基础框架版本。V0 和 Exp 系列不加载这份缓存补丁。

确认模型名为 `Qwen4-35B-A3B`，图像计数为 2,048。启动失败时查看 `docker logs ttft-lab-p`、`docker logs ttft-lab-d` 和 `docker logs ttft-lab-proxy`。检查两端补丁是否加载、图是否捕获，以及是否出现动态库加载失败或回退。

发送首条多模态请求后，在 P 端检查 `RSI_PREFILL_SP_LOCAL_MOE` 和 `SP-Local Replicated MoE`，在 D 端检查 `Pinned Decode EngineCore`、`W6 Dispatch`、`W6 D-Render` 和 `Point E`。若要逐元素验证三组融合算子，可在独立空闲的 Ascend 测试容器中运行 [调度算子检查](patches/wave6/check_dispatch_npu.py)。脚本使用容器内的 `npu:0` 和默认框架路径下已编译的动态库。

### 3. 在同一配置上测性能和精度

```bash
bash eval/scripts/run_perf.sh w7_10_sub7_breakthrough 10 20 4 16

# 已有 MME.tsv 时可跳过下载
curl -fL https://opencompass.openxlab.space/utils/VLMEval/MME.tsv -o eval/datasets/MME.tsv
bash eval/scripts/run_mme.sh w7_10_sub7_breakthrough 16 0
```

- **性能数据**由[图片生成器](eval/scripts/gen_images_512.py)和[压测脚本](eval/scripts/mm_perf_eval.py)合成。每请求使用独立文本和 16 张互不重复的 JPEG。文本经模型 tokenizer 校准，整条输入约 14,171 token。`temperature=0`，`max_tokens=512`。先预热 10 条，再串行 20 条，最后分 4 轮各并发 16 条，轮间隔 1 秒。正式请求共 84 条，要求全部成功，前缀缓存命中率为 0%。每次干净启动只做一次正式压测。
- **指标口径**为代理客户端收到首个非空推理或正文增量的时间。只计正文的延迟另存为 `content_ttft_ms`。16 并发均值涵盖全部 64 条，稳态取后 3 轮。吞吐用生成 token 总数除以该阶段总墙钟时间，含轮间等待。
- **精度数据**采用 [VLMEvalKit 的 MME.tsv](https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/image_yorn.py)，共 14 个任务、2,374 道是非题。[评测脚本](eval/scripts/mme_eval_local.py)关闭思考，最多生成 8 个 token。每项得分为逐题正确率与同图两题全对率之和，所有任务相加得到总分。Exact Acc 单独统计逐题正确率。历史通过标准为全量完成、服务错误为 0、总分至少 1,905.8。
- **结果检查**查看 `eval/results/perf/perf_w7_10_sub7_breakthrough.json` 的 `phases.c1` 和 `phases.c16`，核对成功数、`ttft_ms.avg`、`tpot_ms.avg`、输出吞吐及 P/D 缓存计数。若 `/metrics` 抓取失败，零值无法证明没有缓存命中。精度摘要位于 `eval/results/mme/mme_w7_10_sub7_breakthrough.summary.json`，核对 `rows`、`exact_acc`、`scores.perception + scores.reasoning` 和 `failure_class_counts.pipeline_or_serving_issue`。

### 4. 切换到 Exp 43 或 V0 基线

```bash
bash config/launch_rsi.sh stop
bash config/launch_rsi.sh start config/ttft_43_1p1d_fastmeta_mergedse_backbone_wave20.json
bash eval/scripts/run_perf.sh exp43 10 20 4 16
bash eval/scripts/run_mme.sh exp43 16 0

bash config/launch_rsi.sh stop
bash config/launch_rsi.sh start config/b3_off_baseline.json
bash eval/scripts/run_perf.sh v0 10 20 4 16
bash eval/scripts/run_mme.sh v0 16 0
bash config/launch_rsi.sh stop-all
```

`stop` 保留图片服务，`stop-all` 同时停止图片服务。脚本使用固定的 `ttft-lab-{p,d,proxy,img}` 容器名，启动前请确认这些名字和端口未被其他任务占用。

## 不用 NPU 的自检

```bash
python3 -m pip install numpy Pillow requests
python3 -B patches/test_patches_local.py
```

12 项离线检查覆盖语法与配置、CPU 列表、图像预处理、跨实例元数据、性能分析、代理选项、Triton 辅助逻辑、补丁重复安装、009 缓存对齐、Wave 6 与 Wave 7.10 框架隔离和算子注册。离线测试不运行 NPU。首页数字来自原实验环境，发布副本仍需在兼容的八卡环境中编译和复测。

仓库只含源码、配置、图表与评测工具。镜像、权重、数据集和逐请求原始结果另行准备。来自 vLLM 和 vLLM Ascend 的文件保留原版权头和 [Apache 2.0 文本](docs/third-party/Apache-2.0.txt)。
