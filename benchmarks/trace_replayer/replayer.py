#!/usr/bin/env python3
"""Async Coding Agent trace replayer supporting OpenAI-compatible servers, lifecycle webhooks, and dry-run mock mode."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from typing import Dict, List, Optional

import httpx


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s)) - 1)))
    return s[idx]


def _make_prompt_text(prompt_tokens: int, session_id: str, shared_prefix_tokens: int) -> str:
    sys_blk = f"SYSTEM_PREFIX_{shared_prefix_tokens} " * max(1, shared_prefix_tokens // 4)
    uniq_tokens = max(0, prompt_tokens - shared_prefix_tokens)
    body = f"SESS_{session_id}_TOK " * max(1, uniq_tokens // 4)
    return (sys_blk + body)[: max(32, prompt_tokens * 4)]


class ReplayMetrics:
    def __init__(self, ttft_slo_ms: float = 1500.0, tpot_slo_ms: float = 40.0):
        self.ttft_slo_ms = ttft_slo_ms
        self.tpot_slo_ms = tpot_slo_ms
        self.ttft_ms: List[float] = []
        self.tpot_ms: List[float] = []
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.output_tokens_total = 0
        self.slo_ok = 0
        self.slo_fail = 0
        self.errors = 0
        self.lifecycle_sent = 0
        self.wall_s = 0.0

    def record(self, ttft_ms: float, tpot_ms: float, prompt_toks: int, cached_toks: int, out_toks: int):
        self.ttft_ms.append(ttft_ms)
        self.tpot_ms.append(tpot_ms)
        self.prompt_tokens_total += prompt_toks
        self.cached_tokens_total += cached_toks
        self.output_tokens_total += out_toks
        if ttft_ms <= self.ttft_slo_ms and tpot_ms <= self.tpot_slo_ms:
            self.slo_ok += 1
        else:
            self.slo_fail += 1

    def summary(self) -> Dict:
        n = len(self.ttft_ms)
        reuse = (self.cached_tokens_total / self.prompt_tokens_total) if self.prompt_tokens_total else 0.0
        goodput_rps = self.slo_ok / self.wall_s if self.wall_s > 0 else 0.0
        out_tps = self.output_tokens_total / self.wall_s if self.wall_s > 0 else 0.0
        return {
            "requests_completed": n,
            "errors": self.errors,
            "lifecycle_signals_sent": self.lifecycle_sent,
            "wall_s": round(self.wall_s, 3),
            "prefix_reuse_ratio": round(reuse, 4),
            "slo_ttft_ms": self.ttft_slo_ms,
            "slo_tpot_ms": self.tpot_slo_ms,
            "slo_attainment": round(self.slo_ok / max(n, 1), 4),
            "goodput_req_per_s": round(goodput_rps, 3),
            "output_tok_per_s": round(out_tps, 1),
            "ttft_ms": {
                "p50": round(_percentile(self.ttft_ms, 0.50), 2),
                "p90": round(_percentile(self.ttft_ms, 0.90), 2),
                "p95": round(_percentile(self.ttft_ms, 0.95), 2),
                "p99": round(_percentile(self.ttft_ms, 0.99), 2),
            },
            "tpot_ms": {
                "p50": round(_percentile(self.tpot_ms, 0.50), 2),
                "p90": round(_percentile(self.tpot_ms, 0.90), 2),
                "p95": round(_percentile(self.tpot_ms, 0.95), 2),
                "p99": round(_percentile(self.tpot_ms, 0.99), 2),
            },
        }


async def replay_trace(
    trace_path: str,
    endpoint: Optional[str],
    signal_endpoint: Optional[str],
    model: str,
    max_concurrency: int,
    max_requests: Optional[int],
    dry_run: bool,
    speedup: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
) -> Dict:
    events = []
    with open(trace_path) as f:
        meta = json.loads(f.readline())
        for line in f:
            events.append(json.loads(line))

    if max_requests is not None:
        req_count = 0
        trimmed = []
        for ev in events:
            trimmed.append(ev)
            if ev["event"] == "request":
                req_count += 1
                if req_count >= max_requests:
                    break
        events = trimmed

    metrics = ReplayMetrics(ttft_slo_ms=ttft_slo_ms, tpot_slo_ms=tpot_slo_ms)
    sem = asyncio.Semaphore(max_concurrency)
    session_cached_len: Dict[str, int] = {}

    async def handle_event(client: httpx.AsyncClient, ev: Dict, t_start: float):
        if not dry_run:
            target_delay = ev["ts"] / max(speedup, 1e-6)
            now = time.perf_counter() - t_start
            if target_delay > now:
                await asyncio.sleep(min(target_delay - now, 300.0))

        etype = ev["event"]
        sid = ev["session_id"]
        if etype != "request":
            if etype in ("compaction", "history_rewrite", "tools_break"):
                session_cached_len[sid] = ev.get("keep_prefix_tokens", 0)
            elif etype == "close":
                session_cached_len.pop(sid, None)
            if signal_endpoint and not dry_run:
                try:
                    await client.post(signal_endpoint, json=ev, timeout=5.0)
                except Exception:
                    pass
            metrics.lifecycle_sent += 1
            return

        async with sem:
            ptoks = ev["prompt_tokens"]
            otoks = ev["output_tokens"]
            if dry_run:
                cached = min(session_cached_len.get(sid, ev.get("shared_prefix_tokens", 0)), ptoks)
                if ev.get("prefix_break") is not None:
                    cached = min(cached, ev.get("keep_prefix_tokens", 0))
                uncached = max(0, ptoks - cached)
                ttft = 45.0 + uncached * 0.14 + cached * 0.008
                tpot = 18.0 + (0.4 * max(0, max_concurrency - 16)) * 0.35
                session_cached_len[sid] = ptoks
                metrics.record(ttft, tpot, ptoks, cached, otoks)
                return

            payload = {
                "model": model,
                "prompt": _make_prompt_text(ptoks, sid, ev.get("shared_prefix_tokens", 4096)),
                "max_tokens": otoks,
                "temperature": 0.0,
                "stream": True,
                "extra_body": {"session_id": sid, "turn": ev["turn"]},
            }
            req_t0 = time.perf_counter()
            first_tok_t = None
            chunks = 0
            try:
                async with client.stream("POST", f"{endpoint.rstrip('/')}/v1/completions", json=payload, timeout=180.0) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunks += 1
                end_t = time.perf_counter()
                ttft_ms = ((first_tok_t or end_t) - req_t0) * 1000.0
                decode_ms = max(0.0, (end_t - (first_tok_t or end_t)) * 1000.0)
                tpot_ms = decode_ms / max(chunks - 1, 1)
                cached = min(session_cached_len.get(sid, ev.get("shared_prefix_tokens", 0)), ptoks)
                session_cached_len[sid] = ptoks
                metrics.record(ttft_ms, tpot_ms, ptoks, cached, max(chunks, 1))
            except Exception:
                metrics.errors += 1

    t0 = time.perf_counter()
    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(handle_event(client, ev, t0) for ev in events))
    metrics.wall_s = time.perf_counter() - t0
    summary = metrics.summary()
    summary["trace_meta"] = meta
    summary["dry_run"] = dry_run
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--signal-endpoint", default=None)
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--ttft-slo-ms", type=float, default=1500.0)
    ap.add_argument("--tpot-slo-ms", type=float, default=40.0)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    res = asyncio.run(
        replay_trace(
            trace_path=args.trace,
            endpoint=args.endpoint,
            signal_endpoint=args.signal_endpoint,
            model=args.model,
            max_concurrency=args.max_concurrency,
            max_requests=args.max_requests,
            dry_run=args.dry_run,
            speedup=args.speedup,
            ttft_slo_ms=args.ttft_slo_ms,
            tpot_slo_ms=args.tpot_slo_ms,
        )
    )
    print(json.dumps(res, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
