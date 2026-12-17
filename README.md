# Qwen4-35B-A3B W4A8 on 8× Ascend 910B1 · 1P1D TTFT Optimization

**单并发 TTFT 从 1,938.2 ms 降到 423.20 ms（−78.2%），16 并发从 14,603.8 ms 降到 4,091.70 ms（−72.0%）。**

默认版本为 [ag_iter_009_v215_4kalign_mme1930](config/ag_iter_009_v215_4kalign_mme1930.json)。单机 4 卡 Prefill + 4 卡 Decode，每个请求包含约 10,000 个文本 token 和 16 张 512 × 512 图片。两张图沿用原报告的选点方式，分别展示单并发和 16 并发平均 TTFT 下降的节点。点击图片可放大查看各版本的改动和降幅。

[![单并发平均 TTFT 从 V0 的 1938.2 ms 降至 009 的 423.20 ms，复测 425.02 ms](docs/ttft-c1.svg)](docs/ttft-c1.svg)

[![16 并发平均 TTFT 从 V0 的 14603.8 ms 降至 009 的 4091.70 ms，复测 4677.85 ms](docs/ttft-c16.svg)](docs/ttft-c16.svg)

| 版本 | C1 TTFT | C1 TPOT | C16 TTFT | C16 TPOT | C16 输出 | MME 总分 | Exact Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| [V0 基线](config/b3_off_baseline.json) | 1,938.2 | 9.74 | 14,603.8 | 12.19 | 291.8 | 1,920.78 | 77.59% |
| [Exp 38](config/ttft_38_1p1d_aclgraph_gdn_fastasgi_mtpfix_wave15.json) | 454.4 | 9.92 | 4,720.5 | 13.96 | 521.99 | 1,923.45 | 78.35% |
| [Exp 43](config/ttft_43_1p1d_fastmeta_mergedse_backbone_wave20.json) | 442.4 | 9.71 | 4,675.4 | 14.03 | 520.44 | 未全测 | 未全测 |
| **009 原测** | **423.20** | **9.82** | **4,091.70** | **14.60** | **536.85** | **1,930.06** | **77.25%** |
| 009 冷启动复测 | 425.02 | 9.98 | 4,677.85 | 14.36 | 518.41 | 1,865.88 | 77.21% |

C1、C16 分别表示单并发和 16 并发。TTFT 为平均首 token 延迟（ms），TPOT 为首 token 之后每个输出 token 的平均耗时（ms/token），C16 输出为总吞吐量（tok/s）。

**精度仍有波动。** 009 两次使用相同的配置、算子库和缓存补丁，全量 MME 分别答对 1,834 和 1,833 题（共 2,374 题），服务错误和未知答案均为 0。原测总分比 V0 高 9.28 分，逐题正确率低 0.34 个百分点。复测总分低于历史验收线 1,905.8。建议部署前重复全量评测。

**如何比较延迟。** 原测复用了刚跑完 MME 的服务，复测重新启动服务后预热。两次各完成 84/84 条正式请求。16 并发取全部 64 条，去掉首轮后分别约为 4,088.33 和 4,109.67 ms。[查看分轮结果、精度差异和历史实验](docs/experiments.md)。

## 实验环境

| 项目 | 实测设置 |
|---|---|
| 服务器 | 昇腾 A2 单机，8 × Ascend 910B1，每卡 64 GiB，HCCS 全互联。Kunpeng 920，192 vCPU，8 个 NUMA 节点，1.5 TiB 内存 |
| Docker 镜像 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`，实测本地镜像 ID 前缀 `0e8b443dc96e` |
| 推理框架 | vLLM 0.34.0，V2 ModelRunner，vLLM Ascend，MooncakeConnectorV2，AscendC 目标架构 `dav-2201` |
| 模型 | `Qwen4-35B-A3B-w4a8`，40 层（30 GDN + 10 QSA），256 个专家，BF16 KV，MTP 每步最多 3 个草稿 token，Engram 卸载到 CPU |
| 并行策略 | P 使用 0–3 卡，D 使用 4–7 卡。两端各 TP4、EP4、DP1、PP1，块大小 1,024，上下文上限 262,144，最多 32 条序列 |
| 009 | P 每批最多 16,384 token，PIECEWISE 图模式，ViT 按图片并行。D 每批最多 8,192 token，FULL_AND_PIECEWISE。两端关闭前缀缓存和多模态处理器缓存 |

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

安装脚本把 [platform](patches/platform) 和 [worker](patches/worker) 复制进独立的框架副本，通过两个 `__init__.py` 按环境变量注册补丁。vLLM 源码保持原样。代理、启动脚本、压测和评测工具独立运行。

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

### 009 的关键设置

- **缓存布局**　P、D 共用同一个只读 `cache_config.py`。区域对齐按 512 字节与各 dtype 大小的最小公倍数计算，整个槽的分配大小再按至少 4,096 字节向上取整。两端布局必须一致。
- **算子和通信**　两端设 `RSI_ASYNC_OP_DISPATCH=1`。P 端使用 40 层、每层 256 个专家的 EP4 排列，`RSI_QSA_OPROJ_ND=1`，`RSI_QSA_NPUGRAPH=0`。P 的 PIECEWISE 图仍开启。
- **精度相关开关**　P、D 均设 `RSI_LM_HEAD_W8A8=0`，P 端另设 `RSI_TEXTGR_INT8_NORM=0` 和 `RSI_OVERLAP_SE_DOWNPROJ=0`。模型权重仍为 W4A8。
- **图片流水线**　P 端 C++ 取图使用 16 条连接、每条深度 1，图片就绪后即可交给 Sidecar。P、D 的 Sidecar 进程数分别为 16 和 8，D 只读图头。

历史各行取阶段末次实测。切换 JSON 会改变运行参数，算子和补丁仍使用当前源码。需要查看上一版代码时，可打开[此前的公开快照](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/tree/fff9564f80204a22cdd40257a88ac89299778ac6)。

## 部署与复现

### 1. 准备独立的八卡环境

宿主机需要 Linux、Bash、Python 3、curl、Docker、Ascend 容器运行时和可用的 `npu-smi`。容器需具备 CANN 编译工具链、CMake、g++、PyTorch、torch_npu、Mooncake、torchvision、pyzmq、aiohttp、pandas、Pillow 和 transformers。请使用可信的专用测试机。后端采用 host 网络、特权容器和 `--trust-remote-code`，HTTP 服务绑定本机回环地址，不应直接对公网开放。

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

按[官方教程](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen4-35B-A3B.html)准备 A2 用的 `Eco-Tech/Qwen4-35B-A3B-w4a8` 权重和 tokenizer。在本机 `.env` 填写 `WEIGHTS`（含 config.json 的绝对目录）、`LOCAL_IP`（通信网卡 IPv4）和 `NIC`（该网卡名）。文件使用 Bash 赋值语法，默认被 Git 忽略。若 CPU 拓扑不同，请先核对配置中的 `VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET` 和 [NUMA 绑核表](patches/worker/patch_rsi_numa_bind.py)。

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

[setup.sh](setup.sh) 只需在新目录执行一次。它准备 `src/` 框架副本，编译 `librsi_ascendc_ops.so`、`librsi_http_fast.so` 与 `rsi_pd_proxy`，再生成 2,048 张测试图。已有 `src/` 时会退出。默认启动 009，P、D 均健康后才启动代理。基线用 Python 代理，009、Exp 38 和 Exp 43 用 C++ 代理，带 `--strip-d-messages --reuse-prefilled-tokens`。发布脚本将 C++ 代理放进同镜像的独立 CPU 容器，历史实验在宿主机直接运行它。

009 启动时，[启动脚本](config/launch_rsi.sh) 从本地副本 `src/vllm-ascend/vllm_ascend/models/qwen4_exp/cache_config.py` 生成 `src/cache_config_009.py`，只读挂载到 P 和 D。基础文件缺失、替换位置不唯一或已有副本冲突时会停止。若提示哈希与原测不同，请检查基础框架版本。旧配置不加载此挂载。已有旧版部署时请另建目录重新编译，避免沿用旧库。

确认模型名为 `Qwen4-35B-A3B`，图像计数为 2,048。启动失败时查看 `docker logs ttft-lab-p`、`docker logs ttft-lab-d` 和 `docker logs ttft-lab-proxy`。检查两端补丁是否加载、图是否捕获，以及是否出现动态库加载失败或回退。

### 3. 在同一配置上测性能和精度

```bash
bash eval/scripts/run_perf.sh iter009 10 20 4 16

# 已有 MME.tsv 时可跳过下载
curl -fL https://opencompass.openxlab.space/utils/VLMEval/MME.tsv -o eval/datasets/MME.tsv
bash eval/scripts/run_mme.sh iter009 16 0
```

- **性能数据**由[图片生成器](eval/scripts/gen_images_512.py)和[压测脚本](eval/scripts/mm_perf_eval.py)合成。每请求使用独立文本和 16 张互不重复的 JPEG。文本经模型 tokenizer 校准，整条输入约 14,171 token。`temperature=0`，`max_tokens=512`。先预热 10 条，再串行 20 条，最后分 4 轮各并发 16 条，轮间隔 1 秒。正式请求共 84 条，要求全部成功，前缀缓存命中率为 0%。每次干净启动只做一次正式压测。
- **指标口径**为代理客户端收到首个非空推理或正文增量的时间。只计正文的延迟另存为 `content_ttft_ms`。16 并发均值涵盖全部 64 条，稳态取后 3 轮。吞吐用生成 token 总数除以该阶段总墙钟时间，含轮间等待。
- **精度数据**采用 [VLMEvalKit 的 MME.tsv](https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/image_yorn.py)，共 14 个任务、2,374 道是非题。[评测脚本](eval/scripts/mme_eval_local.py)关闭思考，最多生成 8 个 token。每项得分为逐题正确率与同图两题全对率之和，所有任务相加得到总分。Exact Acc 单独统计逐题正确率。历史通过标准为全量完成、服务错误为 0、总分至少 1,905.8。
- **结果检查**查看 `eval/results/perf/perf_iter009.json` 的 `phases.c1` 和 `phases.c16`，核对成功数、`ttft_ms.avg`、输出吞吐及 P/D 缓存计数。若 `/metrics` 抓取失败，零值无法证明没有缓存命中。精度摘要位于 `eval/results/mme/mme_iter009.summary.json`，核对 `rows`、`exact_acc`、`scores.perception + scores.reasoning` 和 `failure_class_counts.pipeline_or_serving_issue`。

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

十项检查覆盖语法与配置、CPU 列表、图像预处理、跨实例元数据、性能分析、代理选项、Triton 辅助逻辑、补丁重复安装、009 配置与缓存对齐。发布时已通过这组检查并在本机编译 C++ 代理。AscendC、Linux epoll 动态库、容器部署和八卡结果仍需在目标机验证。

仓库只含源码、配置、图表与评测工具。镜像、权重、数据集和逐请求原始结果另行准备。来自 vLLM Ascend 的文件保留原版权头和 [Apache 2.0 文本](docs/third-party/Apache-2.0.txt)。
