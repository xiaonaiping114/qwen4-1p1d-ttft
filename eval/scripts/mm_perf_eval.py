#!/usr/bin/env python3
"""Frozen Multimodal Performance Benchmark: ~10k unique text tokens + 16 unique 512x512 images.

Critical Rules Enforced:
  1. Strictly unique text AND unique 16 images per request (0% overlap across all requests
     in Warmup, C=1, and C=16) so Automatic Prefix Caching (APC) hit rate is 0%.
  2. Refuses to run formal eval twice against the same clean engine boot (checks flag file)
     so APC / warm caches cannot contaminate repeated runs.
  3. Polls P (:18511/metrics) and D (:18513/metrics) Prometheus counters before/after each
     phase to mathematically verify APC hit rate == 0% and record MTP acceptance rate.
  4. Calibrates unique text length against the real Qwen4 tokenizer (/weights) so text tokens
     alone are ~10,000 tokens (total prompt ~14,100 tokens with 16x256 vision tokens).
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

NUM_IMAGES_PER_REQ = 16
TOTAL_AVAILABLE_IMAGES = 2048

# Diverse domain sentences so every paragraph and every request is distinct
_SENTENCES = [
    "在分布式多模态推理集群中，节点间高带宽互联与内存拓扑直接决定首字时延与吞吐表现。",
    "视觉编码器将高分辨率图像切分为规则图块后映射至隐空间，并与语言模型词嵌入拼接。",
    "针对长上下文场景，稀疏注意力机制通过动态筛选关键键值块显著降低显存访问带宽压力。",
    "混合专家架构在每层前向计算中仅激活少量路由专家，兼顾超大参数容量与较低单步计算量。",
    "分离式预填充与解码架构把计算密集型预填充与访存密集型自回归解码解耦到不同硬件卡组。",
    "在昇腾处理器上，图捕获技术能够消除大量宿主机侧算子逐个下发的调度气泡与同步开销。",
    "量化感知压缩将专家权重转为四比特整数并配合每令牌动态激活量化，在精度与带宽间取得平衡。",
    "多令牌投机解码通过轻量草稿头预测后续候选序列，并在单次前向中并行验证以提升生成速率。",
    "工业质检系统常需同时分析十余张不同角度拍摄的局部高清影像并结合工艺规范给出结论。",
    "医疗影像辅助诊断需要把多期断层扫描切片与病历文本、检验指标和既往史进行综合推理。",
    "自动驾驶感知评估平台会汇总环视多摄像头画面与传感器日志，定位复杂路况下的长尾风险。",
    "金融研报分析引擎需解析海量财务附注、走势图表和行业政策，提炼关键估值变化驱动因素。",
    "云原生服务网格通过细粒度流量调度与熔断保护，保障高并发突发流量下尾延迟依然可控。",
    "现代编译器通过算子融合、循环分块与双缓冲流水线隐藏片上缓存搬运延迟，提升硬件利用率。",
    "高性能通信库依据设备物理拓扑自动选择片内高速通道或跨节点高速网络以优化集合通信效率。",
    "评测基准必须保证每条样本的图像像素和文本前缀完全互异，防止前缀缓存命中掩盖真实算力。",
    "遥感卫星多光谱解译任务常在单次推理中拼接多时相地块影像，追踪植被覆盖与水体变化。",
    "电商智能客服在售后争议处理中会核验买家上传的多张实拍细节图与订单物流时间线记录。",
    "科研文献综述系统将实验电镜图、相图曲线和正文字段联合编码，自动交叉校验数据一致性。",
    "芯片物理设计验证流程会比对版图热力图、时序报告与功耗日志，识别局部拥塞与热点区域。",
    "视频安防检索系统按关键帧采样多张画面并附带时间轴摘要，实现跨时段异常事件快速回溯。",
    "航空发动机健康监测结合多传感器频谱图与维修工单文本，预测叶片疲劳与轴承早期退化。",
    "电力巡检无人机回传多视角绝缘子与导线照片，融合气象监测数据判断覆冰和闪络隐患。",
    "城市交通态势感知汇总多路口实景截图与卡口流量统计，动态推演拥堵传播与信号配时方案。",
]

_TOPICS = [
    "硬件微架构", "视觉语言对齐", "工业检测流水线", "分布式调度",
    "算子编译优化", "通信拓扑分析", "高并发压测", "长文档检索",
    "量化精度审计", "多模态融合", "显存池管理", "端到端延迟拆解",
]


def build_unique_text(req_id: int, target_text_tokens: int, tokens_per_para: float) -> str:
    """Build strictly unique ~target_text_tokens text with unique prefix and unique body."""
    rng = random.Random(20261211 + req_id * 104729)
    n_paras = max(1, int(round(target_text_tokens / tokens_per_para)))
    tag = hashlib.sha256(f"qwen4-rsi-req-{req_id}".encode()).hexdigest()[:12]
    parts = [
        f"[独立测试样本 req_id={req_id:04d} uid={tag} 场景=10K文本+16图512x512]"
    ]
    for p in range(n_paras):
        topic = _TOPICS[(req_id * 7 + p * 3) % len(_TOPICS)]
        picked = rng.sample(_SENTENCES, 4)
        metric_a = rng.randint(1000, 99999)
        metric_b = rng.randint(100, 9999)
        parts.append(
            f"段落{req_id:04d}-{p:03d}[{topic}|编号{metric_a}|校验{metric_b}]："
            + "".join(picked)
        )
    parts.append(
        f"[请求{req_id:04d}结尾 uid={tag}] 请结合上述全部16张独立图像（编号{req_id*16:04d}至{req_id*16+15:04d}）与文本记录，给出条理清晰的综合分析报告。"
    )
    return "\n".join(parts)


def calibrate_tokens_per_para(weights_dir: str, target_text_tokens: int) -> tuple[float, int]:
    """Use the real Qwen4 tokenizer once to calibrate exact text token count."""
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(weights_dir, trust_remote_code=True)
    probe_text = build_unique_text(req_id=9999, target_text_tokens=target_text_tokens, tokens_per_para=160.0)
    # Probe had n_paras = round(target/160)
    n_probe_paras = max(1, int(round(target_text_tokens / 160.0)))
    actual_toks = len(tok.encode(probe_text))
    tpp = actual_toks / float(n_probe_paras)

    # Verify calibrated req 0 and req 1
    t0 = build_unique_text(req_id=0, target_text_tokens=target_text_tokens, tokens_per_para=tpp)
    t1 = build_unique_text(req_id=1, target_text_tokens=target_text_tokens, tokens_per_para=tpp)
    len0 = len(tok.encode(t0))
    len1 = len(tok.encode(t1))
    assert t0[:120] != t1[:120], "Prefix collision detected!"
    print(
        f"[calibrate] tokens_per_para={tpp:.2f}  verified req0={len0} toks, req1={len1} toks "
        f"(target={target_text_tokens})",
        flush=True,
    )
    return tpp, len0


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    patterns = {
        "prefix_cache_hits": r"^vllm:prefix_cache_hits_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "prefix_cache_queries": r"^vllm:prefix_cache_queries_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "spec_accepted": r"^vllm:spec_decode_num_accepted_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "spec_draft": r"^vllm:spec_decode_num_draft_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "prompt_tokens_total": r"^vllm:prompt_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
        "gen_tokens_total": r"^vllm:generation_tokens_total\{[^}]*\}\s+([0-9eE.+\-]+)",
    }
    for key, pat in patterns.items():
        vals = [float(m.group(1)) for m in re.finditer(pat, text, flags=re.MULTILINE)]
        if vals:
            out[key] = sum(vals)
    return out


async def fetch_metrics(session: aiohttp.ClientSession, url: str) -> dict[str, float]:
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status == 200:
                return parse_prometheus_metrics(await resp.text())
    except Exception:
        pass
    return {}


def diff_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    d: dict[str, float] = {}
    for k in set(before) | set(after):
        d[k] = after.get(k, 0.0) - before.get(k, 0.0)
    q = d.get("prefix_cache_queries", 0.0)
    h = d.get("prefix_cache_hits", 0.0)
    d["apc_hit_rate_pct"] = (h / q * 100.0) if q > 0 else 0.0
    sd = d.get("spec_draft", 0.0)
    sa = d.get("spec_accepted", 0.0)
    d["mtp_accept_rate_pct"] = (sa / sd * 100.0) if sd > 0 else 0.0
    return d


def build_image_urls(req_id: int, img_base_url: str) -> list[str]:
    start_idx = req_id * NUM_IMAGES_PER_REQ
    if start_idx + NUM_IMAGES_PER_REQ > TOTAL_AVAILABLE_IMAGES:
        raise ValueError(
            f"req_id={req_id} exceeds unique image pool ({TOTAL_AVAILABLE_IMAGES} images)!"
        )
    return [f"{img_base_url}/img_{start_idx + i:04d}.jpg" for i in range(NUM_IMAGES_PER_REQ)]


def build_payload(req_id: int, model: str, img_base_url: str, text: str, max_tokens: int) -> dict[str, Any]:
    urls = build_image_urls(req_id, img_base_url)
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": u}} for u in urls
    ]
    content.append({"type": "text", "text": text})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def send_streaming_request(
    session: aiohttp.ClientSession,
    api_url: str,
    model: str,
    img_base_url: str,
    req_id: int,
    text: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = build_payload(req_id, model, img_base_url, text, max_tokens)
    t_start = time.perf_counter()
    ttft = None
    content_ttft = None
    prompt_tokens = 0
    completion_tokens = 0

    try:
        async with session.post(
            api_url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=600),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {}) or {}
                    reasoning = delta.get("reasoning_content", "") or delta.get("reasoning", "")
                    content = delta.get("content", "") or ""
                    if (reasoning or content) and ttft is None:
                        ttft = time.perf_counter()
                    if content and content_ttft is None:
                        content_ttft = time.perf_counter()
                usage = data.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens = int(usage.get("completion_tokens", 0) or 0)

        t_end = time.perf_counter()
        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = (ttft - t_start) * 1000.0 if ttft is not None else e2e_ms
        content_ttft_ms = (content_ttft - t_start) * 1000.0 if content_ttft is not None else 0.0
        tpot_ms = (
            (e2e_ms - ttft_ms) / (completion_tokens - 1)
            if (completion_tokens > 1 and ttft is not None)
            else 0.0
        )
        return {
            "req_id": req_id,
            "success": True,
            "ttft_ms": ttft_ms,
            "content_ttft_ms": content_ttft_ms,
            "tpot_ms": tpot_ms,
            "e2e_ms": e2e_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "error": None,
        }
    except Exception as exc:
        t_end = time.perf_counter()
        return {
            "req_id": req_id,
            "success": False,
            "ttft_ms": 0.0,
            "content_ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "e2e_ms": (t_end - t_start) * 1000.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "error": str(exc),
        }


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(len(sorted_vals) * p), len(sorted_vals) - 1)
    return sorted_vals[idx]


def summarize_phase(
    results: list[dict[str, Any]],
    wall_s: float,
    label: str,
    p_metrics: dict[str, float],
    d_metrics: dict[str, float],
) -> dict[str, Any]:
    ok = [r for r in results if r["success"]]
    fail = [r for r in results if not r["success"]]
    ttfts = sorted(r["ttft_ms"] for r in ok)
    cttfts = sorted(r["content_ttft_ms"] for r in ok if r["content_ttft_ms"] > 0)
    tpots = sorted(r["tpot_ms"] for r in ok if r["tpot_ms"] > 0)
    e2es = sorted(r["e2e_ms"] for r in ok)
    total_prompt = sum(r["prompt_tokens"] for r in ok)
    total_comp = sum(r["completion_tokens"] for r in ok)

    summary = {
        "label": label,
        "total": len(results),
        "success": len(ok),
        "failed": len(fail),
        "wall_s": round(wall_s, 3),
        "avg_prompt_tokens": round(statistics.mean([r["prompt_tokens"] for r in ok]), 1) if ok else 0.0,
        "avg_completion_tokens": round(statistics.mean([r["completion_tokens"] for r in ok]), 1) if ok else 0.0,
        "output_throughput_tok_s": round(total_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "total_throughput_tok_s": round((total_prompt + total_comp) / wall_s, 2) if wall_s > 0 else 0.0,
        "ttft_ms": {
            "avg": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
            "p50": round(percentile(ttfts, 0.50), 2),
            "p75": round(percentile(ttfts, 0.75), 2),
            "p90": round(percentile(ttfts, 0.90), 2),
            "p95": round(percentile(ttfts, 0.95), 2),
            "min": round(ttfts[0], 2) if ttfts else 0.0,
            "max": round(ttfts[-1], 2) if ttfts else 0.0,
        },
        "content_ttft_ms": {
            "count": len(cttfts),
            "avg": round(statistics.mean(cttfts), 2) if cttfts else 0.0,
            "p50": round(percentile(cttfts, 0.50), 2),
            "p90": round(percentile(cttfts, 0.90), 2),
        },
        "tpot_ms": {
            "avg": round(statistics.mean(tpots), 2) if tpots else 0.0,
            "p50": round(percentile(tpots, 0.50), 2),
            "p90": round(percentile(tpots, 0.90), 2),
            "max": round(tpots[-1], 2) if tpots else 0.0,
        },
        "e2e_ms": {
            "avg": round(statistics.mean(e2es), 2) if e2es else 0.0,
            "p50": round(percentile(e2es, 0.50), 2),
            "p90": round(percentile(e2es, 0.90), 2),
            "max": round(e2es[-1], 2) if e2es else 0.0,
        },
        "p_apc_hit_rate_pct": round(p_metrics.get("apc_hit_rate_pct", 0.0), 4),
        "p_apc_hits": p_metrics.get("prefix_cache_hits", 0.0),
        "p_apc_queries": p_metrics.get("prefix_cache_queries", 0.0),
        "d_apc_hit_rate_pct": round(d_metrics.get("apc_hit_rate_pct", 0.0), 4),
        "mtp_accept_rate_pct": round(d_metrics.get("mtp_accept_rate_pct", 0.0), 2),
        "errors": [f"req={r['req_id']}: {r['error'][:160]}" for r in fail[:5]],
    }

    print(f"\n{'='*68}", flush=True)
    print(f"  {label}", flush=True)
    print(f"{'='*68}", flush=True)
    print(
        f"  Success: {len(ok)}/{len(results)}  Wall: {wall_s:.2f}s  "
        f"Prompt: {summary['avg_prompt_tokens']:.0f} tok  Comp: {summary['avg_completion_tokens']:.1f} tok",
        flush=True,
    )
    print(
        f"  TTFT(ms): AVG={summary['ttft_ms']['avg']:.1f}  P50={summary['ttft_ms']['p50']:.1f}  "
        f"P90={summary['ttft_ms']['p90']:.1f}  P95={summary['ttft_ms']['p95']:.1f}  MAX={summary['ttft_ms']['max']:.1f}",
        flush=True,
    )
    if cttfts:
        print(
            f"  Content-TTFT(ms) [{len(cttfts)}/{len(ok)}]: "
            f"AVG={summary['content_ttft_ms']['avg']:.1f}  P50={summary['content_ttft_ms']['p50']:.1f}  "
            f"P90={summary['content_ttft_ms']['p90']:.1f}",
            flush=True,
        )
    print(
        f"  TPOT(ms): AVG={summary['tpot_ms']['avg']:.2f}  P50={summary['tpot_ms']['p50']:.2f}  "
        f"P90={summary['tpot_ms']['p90']:.2f}  MAX={summary['tpot_ms']['max']:.2f}",
        flush=True,
    )
    print(
        f"  E2E(ms):  AVG={summary['e2e_ms']['avg']:.1f}  Output-Tput: {summary['output_throughput_tok_s']:.2f} tok/s",
        flush=True,
    )
    print(
        f"  APC Hit Rate: P={summary['p_apc_hit_rate_pct']:.3f}% ({summary['p_apc_hits']:.0f}/{summary['p_apc_queries']:.0f})  "
        f"D={summary['d_apc_hit_rate_pct']:.3f}%  |  MTP Accept: {summary['mtp_accept_rate_pct']:.2f}%",
        flush=True,
    )
    if fail:
        for e in summary["errors"]:
            print(f"  [ERR] {e}", flush=True)
    return summary


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    flag_path = Path(args.once_flag) if args.once_flag else None
    if not args.allow_probe and flag_path and flag_path.exists():
        raise RuntimeError(
            f"Clean-cache guard tripped: {flag_path} already exists! "
            "Restart the service cleanly before running formal perf eval again."
        )

    tpp, verified_text_toks = calibrate_tokens_per_para(args.weights, args.target_text_tokens)

    # Pre-generate all unique texts so client CPU does not bottleneck C=16 burst launch
    total_reqs = args.warmup + args.c1_requests + args.c16_bursts * args.c16_per_burst
    req_ids = [args.start_req_id + k for k in range(total_reqs)]
    print(
        f"[prepare] Pre-building {total_reqs} strictly unique 10k-token texts "
        f"(req_ids {req_ids[0]}..{req_ids[-1]}, images {req_ids[0]*16:04d}..{req_ids[-1]*16+15:04d})...",
        flush=True,
    )
    texts = {
        rid: build_unique_text(rid, args.target_text_tokens, tpp)
        for rid in req_ids
    }
    # Assert 100% uniqueness
    assert len(set(texts.values())) == total_reqs, "Duplicate text detected!"

    if not args.allow_probe and flag_path:
        flag_path.parent.mkdir(parents=True, exist_ok=True)
        flag_path.write_text(f"started_at={time.time()}\n", encoding="utf-8")

    connector = aiohttp.TCPConnector(limit=128)
    out: dict[str, Any] = {
        "config": {
            "api_url": args.api_url,
            "model": args.model,
            "image_base_url": args.image_base_url,
            "target_text_tokens": args.target_text_tokens,
            "verified_text_tokens_req0": verified_text_toks,
            "images_per_req": NUM_IMAGES_PER_REQ,
            "image_resolution": "512x512",
            "max_tokens": args.max_tokens,
            "warmup": args.warmup,
            "c1_requests": args.c1_requests,
            "c16_bursts": args.c16_bursts,
            "c16_per_burst": args.c16_per_burst,
            "start_req_id": args.start_req_id,
        },
        "phases": {},
    }

    async with aiohttp.ClientSession(connector=connector) as session:
        cursor = 0

        # ---- Phase 1: Warmup ----
        if args.warmup > 0:
            print(f"\n[Phase 1] Warmup: C=1, {args.warmup} unique requests ...", flush=True)
            pm0 = await fetch_metrics(session, args.p_metrics_url)
            dm0 = await fetch_metrics(session, args.d_metrics_url)
            t0 = time.perf_counter()
            w_res = []
            for i in range(args.warmup):
                rid = req_ids[cursor]
                cursor += 1
                r = await send_streaming_request(
                    session, args.api_url, args.model, args.image_base_url, rid, texts[rid], args.max_tokens
                )
                w_res.append(r)
                st = "OK" if r["success"] else f"FAIL: {r['error'][:60]}"
                print(
                    f"  warmup[{i}] req={rid} prompt={r['prompt_tokens']} comp={r['completion_tokens']} "
                    f"ttft={r['ttft_ms']:.0f}ms tpot={r['tpot_ms']:.2f}ms e2e={r['e2e_ms']:.0f}ms {st}",
                    flush=True,
                )
            wall = time.perf_counter() - t0
            pm1 = await fetch_metrics(session, args.p_metrics_url)
            dm1 = await fetch_metrics(session, args.d_metrics_url)
            out["phases"]["warmup"] = summarize_phase(
                w_res, wall, f"Warmup (C=1, {args.warmup} req)", diff_metrics(pm0, pm1), diff_metrics(dm0, dm1)
            )

        # ---- Phase 2: C=1 ----
        if args.c1_requests > 0:
            print(f"\n[Phase 2] Single Concurrency: C=1, {args.c1_requests} unique requests ...", flush=True)
            pm0 = await fetch_metrics(session, args.p_metrics_url)
            dm0 = await fetch_metrics(session, args.d_metrics_url)
            t0 = time.perf_counter()
            c1_res = []
            for i in range(args.c1_requests):
                rid = req_ids[cursor]
                cursor += 1
                r = await send_streaming_request(
                    session, args.api_url, args.model, args.image_base_url, rid, texts[rid], args.max_tokens
                )
                c1_res.append(r)
                st = "OK" if r["success"] else f"FAIL: {r['error'][:60]}"
                print(
                    f"  c1[{i:02d}] req={rid} prompt={r['prompt_tokens']} comp={r['completion_tokens']} "
                    f"ttft={r['ttft_ms']:.0f}ms tpot={r['tpot_ms']:.2f}ms e2e={r['e2e_ms']:.0f}ms {st}",
                    flush=True,
                )
            wall = time.perf_counter() - t0
            pm1 = await fetch_metrics(session, args.p_metrics_url)
            dm1 = await fetch_metrics(session, args.d_metrics_url)
            out["phases"]["c1"] = summarize_phase(
                c1_res, wall, f"Single Concurrency (C=1, {args.c1_requests} req)", diff_metrics(pm0, pm1), diff_metrics(dm0, dm1)
            )

        # ---- Phase 3: C=16 ----
        total_c16 = args.c16_bursts * args.c16_per_burst
        if total_c16 > 0:
            print(
                f"\n[Phase 3] {args.c16_per_burst} Concurrency: {total_c16} unique requests "
                f"({args.c16_bursts} bursts x {args.c16_per_burst}) ...",
                flush=True,
            )
            pm0 = await fetch_metrics(session, args.p_metrics_url)
            dm0 = await fetch_metrics(session, args.d_metrics_url)
            t0 = time.perf_counter()
            c16_res = []
            for b in range(args.c16_bursts):
                tasks = []
                for _ in range(args.c16_per_burst):
                    rid = req_ids[cursor]
                    cursor += 1
                    tasks.append(
                        send_streaming_request(
                            session, args.api_url, args.model, args.image_base_url, rid, texts[rid], args.max_tokens
                        )
                    )
                bt0 = time.perf_counter()
                bres = await asyncio.gather(*tasks)
                bwall = time.perf_counter() - bt0
                c16_res.extend(bres)
                ok_n = sum(1 for r in bres if r["success"])
                avg_ttft = statistics.mean([r["ttft_ms"] for r in bres if r["success"]]) if ok_n else 0.0
                avg_tpot = statistics.mean([r["tpot_ms"] for r in bres if r["success"] and r["tpot_ms"] > 0]) if ok_n else 0.0
                print(
                    f"  burst[{b}] {ok_n}/{args.c16_per_burst} OK  wall={bwall:.2f}s  "
                    f"avg_ttft={avg_ttft:.0f}ms  avg_tpot={avg_tpot:.2f}ms",
                    flush=True,
                )
                if b < args.c16_bursts - 1:
                    await asyncio.sleep(1.0)
            wall = time.perf_counter() - t0
            pm1 = await fetch_metrics(session, args.p_metrics_url)
            dm1 = await fetch_metrics(session, args.d_metrics_url)
            out["phases"]["c16"] = summarize_phase(
                c16_res,
                wall,
                f"{args.c16_per_burst} Concurrency (C={args.c16_per_burst}, {total_c16} req)",
                diff_metrics(pm0, pm1),
                diff_metrics(dm0, dm1),
            )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[saved] {out_path}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frozen 10k-text + 16x(512x512) MM Perf Benchmark")
    p.add_argument("--api-url", default="http://127.0.0.1:18510/v1/chat/completions")
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--image-base-url", default="http://127.0.0.1:8888")
    p.add_argument("--weights", default="/weights")
    p.add_argument("--p-metrics-url", default="http://127.0.0.1:18511/metrics")
    p.add_argument("--d-metrics-url", default="http://127.0.0.1:18513/metrics")
    p.add_argument("--target-text-tokens", type=int, default=10000)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--c1-requests", type=int, default=20)
    p.add_argument("--c16-bursts", type=int, default=4)
    p.add_argument("--c16-per-burst", type=int, default=16)
    p.add_argument("--start-req-id", type=int, default=0)
    p.add_argument("--once-flag", default="/rsi/logs/PERF_EVAL_DONE.flag")
    p.add_argument("--allow-probe", action="store_true", help="Allow profiling probes without tripping once-flag")
    p.add_argument("--out-json", default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run_benchmark(args))
