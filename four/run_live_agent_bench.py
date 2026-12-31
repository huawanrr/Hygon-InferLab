#!/usr/bin/env python3
"""Async streaming Coding Agent benchmark against a live vLLM OpenAI endpoint."""
import argparse
from hashlib import sha256
from pathlib import Path
import os
import asyncio
import json
import math
import random
import re
import time
import urllib.request
from typing import Dict, List, Optional

try:
    import aiohttp
except ImportError:
    aiohttp = None


def percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 4)
    return round(s[f] * (c - k) + s[c] * (k - f), 4)


def fetch_metrics(base_url: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if any(k in line for k in ("prefix_cache_hits", "prefix_cache_queries", "prompt_tokens_total", "generation_tokens_total", "request_success_total","spec_decode_num_","num_preemptions_total","request_queue_time_seconds_sum","request_prefill_time_seconds_sum")):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    key = re.sub(r"\{.*\}", "", parts[0]).strip()
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def make_code_block(seed_id: int, target_chars: int) -> str:
    unit = (
        f"def handler_{seed_id}(req_id: int, payload: dict) -> dict:\n"
        f"    # Service worker block {seed_id}\n"
        f"    tokens = payload.get('tokens', [])\n"
        f"    score = sum((t * 31 + req_id) % 997 for t in tokens)\n"
        f"    return {{'req_id': req_id, 'score': score, 'ok': True}}\n\n"
    )
    reps = max(1, target_chars // len(unit))
    return (unit * reps)[:target_chars]


def build_sessions(num_sessions: int, turns_per_session: int, base_chars: int, turn_chars: int, prefix_break_prob: float, seed: int = 42):
    rng = random.Random(seed)
    shared_sys = (
        "You are an autonomous Coding Agent working inside a large monorepo. "
        "Follow tool schemas strictly and keep replies concise.\n\n"
        + make_code_block(0, 3000)
    )
    sessions = []
    for s in range(num_sessions):
        repo_ctx = make_code_block(100 + s, base_chars)
        prefix = shared_sys + f"# Session {s} repository context\n" + repo_ctx
        turns = []
        for t in range(turns_per_session):
            is_break = (t > 0 and rng.random() < prefix_break_prob)
            if is_break:
                # Simulate compaction/context rewrite breaking prefix cache
                prefix = shared_sys + f"# Session {s} compacted at turn {t}\n" + make_code_block(1000 + s * 100 + t, base_chars // 2 + turn_chars)
            else:
                prefix = prefix + f"# Turn {t} tool output\n" + make_code_block(2000 + s * 100 + t, turn_chars)
            prompt = prefix + f"\n# Task turn {t}: Summarize the latest handler function name and return a brief 2-line patch suggestion.\n"
            turns.append({"session": s, "turn": t, "is_break": is_break, "prompt": prompt, "prompt_chars": len(prompt)})
        sessions.append(turns)
    return sessions


def stream_sync_urllib(url: str, payload: dict, timeout: float = 300.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    chunk_times = []
    usage = None
    out_chars = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or choices[0].get("text") or ""
                if txt:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    chunk_times.append(now)
                    out_chars += len(txt)
    total_s = time.perf_counter() - t0
    return ttft, total_s, chunk_times, usage, out_chars


async def run_benchmark(args):
    sessions = build_sessions(
        num_sessions=args.num_sessions,
        turns_per_session=args.turns,
        base_chars=args.base_chars,
        turn_chars=args.turn_chars,
        prefix_break_prob=args.prefix_break_prob,
        seed=args.seed,
    )
    urls = args.base_url.split(",")
    def snapshot():
        metrics = {}
        for endpoint in urls:
            for k, v in fetch_metrics(endpoint).items():
                metrics[k] = metrics.get(k, 0) + v
        return metrics
    metrics_before = snapshot()

    sem = asyncio.Semaphore(args.concurrency)
    records = []
    errors = []

    import random
    rng=random.Random(args.seed+113)
    arrival=[0.]
    for i in range(1,len(sessions)):
        arrival.append(arrival[-1]+(rng.expovariate(len(sessions)/args.arrival_span) if args.arrival_span else 0.))
    prompt_hashes={(r["session"],r["turn"]):sha256(r["prompt"].encode()).hexdigest() for sess in sessions for r in sess}
    wall_t0 = time.perf_counter()

    async def run_session(sess_turns):
        at=arrival[sess_turns[0]["session"]]
        if at: await asyncio.sleep(max(0,wall_t0+at-time.perf_counter()))
        for turn in sess_turns:
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": turn["prompt"]}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            url = urls[turn["session"] % len(urls)] + "/v1/chat/completions"
            if args.salt:
                payload["cache_salt"] = args.salt
            async with sem:
                try:
                    pieces=[]
                    t0 = time.perf_counter()
                    if aiohttp is not None:
                        ttft = None
                        chunk_times = []
                        complete = False
                        usage = None
                        out_chars = 0
                        timeout = aiohttp.ClientTimeout(total=300)
                        async with session.post(url, json=payload, headers={**({"X-BW-Cold-Chunk":os.environ["BENCH_CHUNK"]} if os.getenv("BENCH_CHUNK") else {}),**({"X-BW-Join":os.environ["BENCH_JOIN"]} if os.getenv("BENCH_JOIN") else {}),**({"X-BW-Policy":os.environ["BW_POLICY"]} if os.getenv("BW_POLICY") else {}),**({"X-BW-Variant":args.variant} if args.variant else {}),"X-Turn": str(turn["turn"]), "X-Session": f"{args.salt}-{turn['session']}"}, timeout=timeout) as resp:
                            if resp.status != 200:
                                txt = await resp.text()
                                raise RuntimeError(f"HTTP {resp.status}: {txt[:200]}")
                            async for raw in resp.content:
                                line = raw.decode("utf-8", errors="replace").strip()
                                if not line.startswith("data:"):
                                    continue
                                body = line[5:].strip()
                                if body == "[DONE]":
                                    complete = True
                                    break
                                try:
                                    obj = json.loads(body)
                                except Exception as exc:
                                    raise ValueError("invalid SSE json") from exc
                                if obj.get("error"):raise RuntimeError(str(obj["error"])[:200])
                                if obj.get("usage"):
                                    usage = obj["usage"]
                                choices = obj.get("choices") or []
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                                    if txt:
                                        now = time.perf_counter()
                                        if ttft is None:
                                            ttft = now - t0
                                        chunk_times.append(now)
                                        pieces.append(txt)
                                        out_chars += len(txt)
                        if not complete:raise RuntimeError("stream interrupted")
                        total_s = time.perf_counter() - t0
                    else:
                        ttft, total_s, chunk_times, usage, out_chars = await asyncio.to_thread(stream_sync_urllib, url, payload, 300.0)

                    ptok = (usage or {}).get("prompt_tokens", 0)
                    ctok = (usage or {}).get("completion_tokens", 0)
                    if not ptok or not ctok or ttft is None:
                        raise RuntimeError("missing usage or empty stream")
                    tpot = None
                    if ttft is not None and ctok > 1:
                        tpot = (total_s - ttft) / (ctok - 1)
                    records.append({
                        "session": turn["session"],
                        "turn": turn["turn"],
                        "is_break": turn["is_break"],
                        "ttft_s": ttft,
                        "total_s": total_s,
                        "tpot_s": tpot,
                        "arrival_s":at,
                        "sent_s":t0-wall_t0,
                        "prompt_sha256":prompt_hashes[turn["session"],turn["turn"]],
                        "reply_sha256":sha256("".join(pieces).encode()).hexdigest() if pieces else None,
                        "first_gap_ms":1000*(chunk_times[1]-chunk_times[0]) if len(chunk_times)>1 else None,
                        "peak_gap_ms":1000*max((b-a for a,b in zip(chunk_times,chunk_times[1:])),default=0.0),
                        "visible_chunks":len(chunk_times),
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "out_chars": out_chars,
                    })
                except Exception as e:
                    errors.append({"session": turn["session"], "turn": turn["turn"], "error": str(e)})

    if aiohttp is not None:
        conn = aiohttp.TCPConnector(limit=max(64, args.concurrency * 2))
        async with aiohttp.ClientSession(connector=conn) as session:
            await asyncio.gather(*(run_session(s) for s in sessions))
    else:
        await asyncio.gather(*(run_session(s) for s in sessions))

    wall_s = time.perf_counter() - wall_t0
    metrics_after = snapshot()

    ttfts = [r["ttft_s"] for r in records if r["ttft_s"] is not None]
    tpots_ms = [r["tpot_s"] * 1000.0 for r in records if r["tpot_s"] is not None]
    tot_in = sum(r["prompt_tokens"] for r in records)
    tot_out = sum(r["completion_tokens"] for r in records)
    slo_ok = sum(1 for r in records if (r["ttft_s"] is not None and r["ttft_s"] < 2.0) and (r["tpot_s"] is None or r["tpot_s"] * 1000.0 < 50.0))

    delta_metrics = {}
    for k in set(metrics_before) | set(metrics_after):
        delta_metrics[k] = round(metrics_after.get(k, 0.0) - metrics_before.get(k, 0.0), 3)

    pc_hits = delta_metrics.get("vllm:prefix_cache_hits_total")
    pc_queries = delta_metrics.get("vllm:prefix_cache_queries_total")
    hit_rate = round(pc_hits / pc_queries, 4) if (pc_hits is not None and pc_queries and pc_queries > 0) else None

    summary = {
        "label": args.label,
        "settings": vars(args),
        "client_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
        "policy":os.getenv("BW_POLICY"),
        "slo_req_per_s": round(slo_ok / wall_s, 4),
        "tpot_p95_ms": percentile(tpots_ms, 95),
        "model": args.model,
        "concurrency": args.concurrency,
        "num_sessions": args.num_sessions,
        "turns_per_session": args.turns,
        "total_requests": len(records) + len(errors),
        "succeeded": len(records),
        "failed": len(errors),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_completion_tokens": tot_out,
        "prompt_tok_per_s": round(tot_in / wall_s, 2) if wall_s > 0 else 0,
        "output_tok_per_s": round(tot_out / wall_s, 2) if wall_s > 0 else 0,
        "req_per_s": round(len(records) / wall_s, 3) if wall_s > 0 else 0,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p90_s": percentile(ttfts, 90),
        "ttft_p95_s": percentile(ttfts, 95),
        "ttft_p99_s": percentile(ttfts, 99),
        "tpot_p50_ms": percentile(tpots_ms, 50),
        "tpot_p90_ms": percentile(tpots_ms, 90),
        "tpot_p99_ms": percentile(tpots_ms, 99),
        "slo_goodput_pct": round(100.0 * slo_ok / (len(records)+len(errors)), 2) if records else 0.0,
        "slo_spec": "TTFT < 2.0s AND TPOT < 50ms",
        "prefix_cache_hit_rate": hit_rate,
        "metrics_delta": delta_metrics,
        "sample_errors": errors[:5],
        "use_aiohttp": aiohttp is not None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "records": records}, f, indent=2, ensure_ascii=False)
        print(f"[bench] Saved to {args.out}")


    if errors or len(records) != args.num_sessions * args.turns:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--variant",default=os.environ.get("BW_VARIANT",""))
    ap.add_argument("--arrival-span",type=float,default=0.)
    ap.add_argument("--salt", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="b0")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--num-sessions", type=int, default=8)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--base-chars", type=int, default=8000)
    ap.add_argument("--turn-chars", type=int, default=1600)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prefix-break-prob", type=float, default=0.125)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.arrival_span<0: ap.error("arrival span must be nonnegative")
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
