#!/usr/bin/env python3
"""Decompose 10k-text + 16x(512x512) TTFT into P-only vs Proxy(P+Mooncake+D) + text-only vs MM."""
import asyncio
import json
import sys
import time
import aiohttp

sys.path.insert(0, "/rsi/eval/scripts")
import mm_perf_eval as mpe


async def time_one(session, url, payload, label):
    t0 = time.perf_counter()
    ttft = None
    ptok = 0
    async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{label} HTTP {resp.status}: {(await resp.text())[:200]}")
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:]
            if ds == "[DONE]":
                break
            data = json.loads(ds)
            ch = data.get("choices", [])
            if ch and ttft is None:
                d = ch[0].get("delta", {}) or {}
                if d.get("reasoning_content") or d.get("reasoning") or d.get("content"):
                    ttft = time.perf_counter()
            if data.get("usage"):
                ptok = data["usage"].get("prompt_tokens", 0)
    t1 = time.perf_counter()
    ttft_ms = (ttft - t0) * 1000.0 if ttft else (t1 - t0) * 1000.0
    print(f"  {label:<32s} prompt_tok={ptok:<6d} ttft={ttft_ms:7.1f} ms  e2e={(t1-t0)*1000:7.1f} ms", flush=True)
    return ttft_ms


async def main():
    tpp, _ = mpe.calibrate_tokens_per_para("/weights", 10000)
    async with aiohttp.ClientSession() as session:
        # 1. Text-only 10k direct to P (measures pure 10k LLM prefill on P)
        t_txt = mpe.build_unique_text(110, 10000, tpp)
        p_txt = {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": [{"type": "text", "text": t_txt}]}],
            "max_tokens": 1, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        }
        p_txt_ms = await time_one(session, "http://127.0.0.1:18511/v1/chat/completions", p_txt, "P-only  10k-text (0 img)")

        # 2. Text-only 14.1k direct to P (measures pure 14.1k LLM prefill without ViT/MM)
        t_14k = mpe.build_unique_text(111, 14100, tpp)
        p_14k = {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": [{"type": "text", "text": t_14k}]}],
            "max_tokens": 1, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        }
        p_14k_ms = await time_one(session, "http://127.0.0.1:18511/v1/chat/completions", p_14k, "P-only  14.1k-text (0 img)")

        # 3. MM 10k+16img direct to P (measures API-MM + ViT + 14.1k LLM prefill on P)
        t_mm1 = mpe.build_unique_text(112, 10000, tpp)
        p_mm1 = mpe.build_payload(112, "Qwen4-35B-A3B", "http://127.0.0.1:8888", t_mm1, 1)
        p_mm_ms = await time_one(session, "http://127.0.0.1:18511/v1/chat/completions", p_mm1, "P-only  10k+16img (512x512)")

        # 4. MM 10k+16img via Proxy (measures P + Mooncake + D redundant MM + D first step)
        t_mm2 = mpe.build_unique_text(113, 10000, tpp)
        p_mm2 = mpe.build_payload(113, "Qwen4-35B-A3B", "http://127.0.0.1:8888", t_mm2, 1)
        proxy_mm_ms = await time_one(session, "http://127.0.0.1:18510/v1/chat/completions", p_mm2, "Proxy   10k+16img (512x512)")

        # 5. Text-only 14.1k via Proxy (measures P + Mooncake + D first step WITHOUT D MM!)
        t_14k2 = mpe.build_unique_text(114, 14100, tpp)
        p_14k2 = {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": [{"type": "text", "text": t_14k2}]}],
            "max_tokens": 1, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
        }
        proxy_14k_ms = await time_one(session, "http://127.0.0.1:18510/v1/chat/completions", p_14k2, "Proxy   14.1k-text (0 img)")

        print("\n=== TTFT DECOMPOSITION SUMMARY ===")
        print(f"  1) Pure 14.1k LLM prefill on P:                     {p_14k_ms:7.1f} ms")
        print(f"  2) P-side MM preprocess + ViT overhead (MM - 14k):  {p_mm_ms - p_14k_ms:+7.1f} ms")
        print(f"  3) Proxy->D overhead for 14.1k text (KV+D step):    {proxy_14k_ms - p_14k_ms:+7.1f} ms")
        print(f"  4) Proxy->D overhead for 10k+16img (KV+D_MM+D):     {proxy_mm_ms - p_mm_ms:+7.1f} ms")
        print(f"  5) Estimated D-side redundant 16-img MM overhead:   {(proxy_mm_ms - p_mm_ms) - (proxy_14k_ms - p_14k_ms):+7.1f} ms")
        print(f"  6) Total Proxy 10k+16img TTFT:                      {proxy_mm_ms:7.1f} ms")


if __name__ == "__main__":
    asyncio.run(main())
