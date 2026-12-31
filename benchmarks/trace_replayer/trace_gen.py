#!/usr/bin/env python3
"""Reproducible Coding Agent multi-turn trace generator matching PyTorch Day 2026 stats."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Dict, List


def _lognormal_gap(rng: random.Random, median_s: float = 5.2, p99_s: float = 81.4) -> float:
    mu = math.log(median_s)
    sigma = (math.log(p99_s) - mu) / 2.32634787
    val = rng.lognormvariate(mu, sigma)
    return min(max(val, 0.5), 180.0)


def generate_coding_session(
    session_id: str,
    rng: random.Random,
    start_time_s: float,
    time_scale: float = 1.0,
    shared_sys_prefix_tokens: int = 4096,
    compaction_prob: float = 0.08,
    rewrite_prob: float = 0.03,
    tools_break_prob: float = 0.02,
    max_context_tokens: int = 131072,
    session_type: str = "coding_agent",
) -> Dict:
    events: List[Dict] = []
    if session_type == "chat":
        num_turns = rng.randint(1, 6)
        ctx_len = rng.randint(512, 2048)
        t = start_time_s
        for turn in range(num_turns):
            delta = rng.randint(64, 512)
            out_toks = rng.randint(128, 512)
            if turn > 0:
                gap = rng.uniform(5.0, 40.0) * time_scale
                events.append({
                    "event": "tool_wait",
                    "session_id": session_id,
                    "turn": turn - 1,
                    "ts": round(t, 4),
                    "est_wait_s": round(gap, 3),
                    "session_type": session_type,
                })
                t += gap
                events.append({
                    "event": "wakeup",
                    "session_id": session_id,
                    "turn": turn,
                    "ts": round(t, 4),
                    "session_type": session_type,
                })
            events.append({
                "event": "request",
                "session_id": session_id,
                "turn": turn,
                "ts": round(t, 4),
                "shared_prefix_tokens": min(1024, ctx_len),
                "prompt_tokens": ctx_len + delta,
                "delta_tokens": delta,
                "output_tokens": out_toks,
                "prefix_break": None,
                "keep_prefix_tokens": ctx_len if turn > 0 else 0,
                "session_type": session_type,
            })
            ctx_len += delta + out_toks
            t += max(0.2, (delta / 8000.0 + out_toks / 40.0)) * time_scale
        events.append({
            "event": "close",
            "session_id": session_id,
            "turn": num_turns - 1,
            "ts": round(t, 4),
            "session_type": session_type,
        })
        return {"session_id": session_id, "session_type": session_type, "num_turns": num_turns, "events": events}

    num_turns = int(round(rng.triangular(15, 50, 33)))
    init_prompt = rng.randint(8192, 16384)
    ctx_len = init_prompt
    t = start_time_s
    for turn in range(num_turns):
        prefix_break = None
        keep_prefix = ctx_len if turn > 0 else shared_sys_prefix_tokens
        if turn > 0:
            gap = _lognormal_gap(rng) * time_scale
            events.append({
                "event": "tool_wait",
                "session_id": session_id,
                "turn": turn - 1,
                "ts": round(t, 4),
                "est_wait_s": round(gap, 3),
                "session_type": session_type,
            })
            t += gap

            r = rng.random()
            if ctx_len > 65000 and r < compaction_prob * 2.5:
                prefix_break = "compaction"
                keep_prefix = shared_sys_prefix_tokens + rng.randint(1024, 4096)
                ctx_len = keep_prefix + rng.randint(2048, 6144)
            elif r < compaction_prob:
                prefix_break = "compaction"
                keep_prefix = shared_sys_prefix_tokens + rng.randint(2048, 8192)
                ctx_len = min(ctx_len, keep_prefix + rng.randint(2048, 6144))
            elif r < compaction_prob + rewrite_prob:
                prefix_break = "history_rewrite"
                keep_prefix = shared_sys_prefix_tokens
            elif r < compaction_prob + rewrite_prob + tools_break_prob:
                prefix_break = "tools_break"
                keep_prefix = 0

            if prefix_break is not None:
                events.append({
                    "event": prefix_break,
                    "session_id": session_id,
                    "turn": turn,
                    "ts": round(t, 4),
                    "keep_prefix_tokens": keep_prefix,
                    "old_context_tokens": ctx_len,
                    "session_type": session_type,
                })

            events.append({
                "event": "wakeup",
                "session_id": session_id,
                "turn": turn,
                "ts": round(t, 4),
                "est_arrival_ms": 200,
                "session_type": session_type,
            })

        delta = rng.randint(1600, 6200) if turn > 0 else (init_prompt - shared_sys_prefix_tokens)
        out_toks = rng.randint(250, 640)
        prompt_tokens = min(ctx_len + (delta if turn > 0 else 0), max_context_tokens)
        if turn == 0:
            prompt_tokens = init_prompt
        actual_delta = delta if turn > 0 else max(0, init_prompt - shared_sys_prefix_tokens)

        events.append({
            "event": "request",
            "session_id": session_id,
            "turn": turn,
            "ts": round(t, 4),
            "shared_prefix_tokens": shared_sys_prefix_tokens,
            "prompt_tokens": prompt_tokens,
            "delta_tokens": actual_delta,
            "output_tokens": out_toks,
            "prefix_break": prefix_break,
            "keep_prefix_tokens": keep_prefix,
            "session_type": session_type,
        })
        ctx_len = min(prompt_tokens + out_toks, max_context_tokens)
        t += max(0.3, (actual_delta / 10000.0 + out_toks / 40.0)) * time_scale

    events.append({
        "event": "close",
        "session_id": session_id,
        "turn": num_turns - 1,
        "ts": round(t, 4),
        "session_type": session_type,
    })
    return {"session_id": session_id, "session_type": session_type, "num_turns": num_turns, "events": events}


def generate_trace(
    num_sessions: int = 64,
    seed: int = 2026,
    arrival_span_s: float = 60.0,
    time_scale: float = 1.0,
    traffic_shift: bool = False,
) -> Dict:
    rng = random.Random(seed)
    all_events: List[Dict] = []
    sessions_meta = []
    for i in range(num_sessions):
        start_s = (i / max(num_sessions - 1, 1)) * arrival_span_s * time_scale
        stype = "coding_agent"
        if traffic_shift and i >= num_sessions // 2:
            stype = "chat" if (i % 2 == 0) else "coding_agent"
        s = generate_coding_session(
            session_id=f"sess_{i:04d}",
            rng=rng,
            start_time_s=start_s,
            time_scale=time_scale,
            session_type=stype,
        )
        sessions_meta.append({
            "session_id": s["session_id"],
            "session_type": s["session_type"],
            "num_turns": s["num_turns"],
        })
        all_events.extend(s["events"])
    all_events.sort(key=lambda e: (e["ts"], 0 if e["event"] != "request" else 1))
    return {
        "meta": {
            "num_sessions": num_sessions,
            "seed": seed,
            "arrival_span_s": arrival_span_s,
            "time_scale": time_scale,
            "traffic_shift": traffic_shift,
            "total_events": len(all_events),
            "total_requests": sum(1 for e in all_events if e["event"] == "request"),
        },
        "sessions": sessions_meta,
        "events": all_events,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-sessions", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--arrival-span-s", type=float, default=60.0)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--traffic-shift", action="store_true")
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    trace = generate_trace(
        num_sessions=args.num_sessions,
        seed=args.seed,
        arrival_span_s=args.arrival_span_s,
        time_scale=args.time_scale,
        traffic_shift=args.traffic_shift,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(trace["meta"], f)
        f.write("\n")
        for ev in trace["events"]:
            f.write(json.dumps(ev) + "\n")

    reqs = [e for e in trace["events"] if e["event"] == "request"]
    breaks = sum(1 for e in reqs if e["prefix_break"] is not None)
    turns = sorted(s["num_turns"] for s in trace["sessions"])
    prompts = sorted(e["prompt_tokens"] for e in reqs)
    deltas = sorted(e["delta_tokens"] for e in reqs)
    waits = sorted(e["est_wait_s"] for e in trace["events"] if e["event"] == "tool_wait")
    pct = lambda arr, p: arr[min(len(arr) - 1, int(len(arr) * p))] if arr else 0
    print(f"Generated {args.output}")
    print(f"  sessions={args.num_sessions}, total_requests={len(reqs)}, prefix_breaks={breaks} ({100*breaks/max(len(reqs),1):.1f}%)")
    print(f"  turns: median={pct(turns,0.5)}, min={turns[0]}, max={turns[-1]}")
    print(f"  prompt_tokens: P50={pct(prompts,0.5)}, P90={pct(prompts,0.9)}, max={prompts[-1]}")
    print(f"  delta_tokens: P50={pct(deltas,0.5)}, P90={pct(deltas,0.9)}")
    print(f"  tool_wait_s: P50={pct(waits,0.5):.2f}s, P90={pct(waits,0.9):.2f}s, P99={pct(waits,0.99):.2f}s")


if __name__ == "__main__":
    main()
