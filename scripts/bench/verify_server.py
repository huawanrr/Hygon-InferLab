#!/usr/bin/env python3
"""4-point real-content acceptance test for a running vLLM OpenAI server."""
import argparse
import os
import json
import sys
import time
import urllib.error
import urllib.request


def http_get(url: str, timeout: float = 10.0):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def http_post_json(url: str, payload: dict, timeout: float = 180.0):
    if os.environ.get("BW_VERIFY_SALT"):
        payload=dict(payload,cache_salt=os.environ["BW_VERIFY_SALT"])
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        return r.status, json.loads(body), dt


def wait_ready(base_url: str, timeout_s: int):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            st, _ = http_get(f"{base_url}/health", timeout=5)
            if st == 200:
                st2, body = http_get(f"{base_url}/v1/models", timeout=10)
                if st2 == 200:
                    models = json.loads(body).get("data", [])
                    if models:
                        return models[0]["id"]
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"Server at {base_url} not ready within {timeout_s}s")


def build_long_code_context(target_chars: int = 38000, needle: str = "X-BW1000-CANARY-7492"):
    header = (
        "You are reviewing a distributed LLM inference repository. "
        "Read the source files below carefully and answer the final question accurately.\n\n"
    )
    block = (
        "File: src/scheduler/block_manager.py\n"
        "class BlockManager:\n"
        "    def __init__(self, num_blocks: int, block_size: int = 16):\n"
        "        self.num_blocks = num_blocks\n"
        "        self.block_size = block_size\n"
        "        self.free_list = list(range(num_blocks))\n"
        "        self.ref_counts = [0] * num_blocks\n"
        "    def allocate(self, count: int) -> list:\n"
        "        if len(self.free_list) < count:\n"
        "            raise MemoryError('KV cache exhausted')\n"
        "        out = self.free_list[-count:]\n"
        "        del self.free_list[-count:]\n"
        "        for b in out:\n"
        "            self.ref_counts[b] = 1\n"
        "        return out\n"
        "    def release(self, blocks: list) -> None:\n"
        "        for b in blocks:\n"
        "            self.ref_counts[b] -= 1\n"
        "            if self.ref_counts[b] == 0:\n"
        "                self.free_list.append(b)\n\n"
    )
    chunks = [header]
    cur = len(header)
    i = 0
    while cur < target_chars:
        s = block.replace("block_manager.py", f"module_{i:03d}.py").replace("BlockManager", f"BlockManager{i:03d}")
        chunks.append(s)
        cur += len(s)
        i += 1
    chunks.append(
        f"File: config/production_token.yaml\n"
        f"# Internal verification setting\n"
        f"canary_header_value: \"{needle}\"\n"
        f"region: cn-hygon-bw1000\n"
        f"pd_ratio: \"4P4D\"\n\n"
    )
    return "".join(chunks)


def is_garbage(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    if t.count("#") > max(10, len(t) // 3):
        return True
    if len(set(t)) <= 3 and len(t) > 15:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--wait-timeout", type=int, default=600)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model_id = args.model or wait_ready(args.base_url, args.wait_timeout)
    if args.model:
        wait_ready(args.base_url, args.wait_timeout)
    print(f"[verify] Server ready, model={model_id}")

    results = {"model": model_id, "base_url": args.base_url, "tests": {}, "all_passed": False}

    # Test 1: Factual + logprobs=True (catches logits NaN JSON error!)
    t1_ok = False
    try:
        st, body, dt = http_post_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
                "temperature": 0,
                "max_tokens": 64,
                "logprobs": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        choice = body["choices"][0]
        msg = choice["message"]
        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        fr = choice.get("finish_reason")
        lp = choice.get("logprobs")
        t1_ok = (st == 200 and bool(text) and fr == "stop" and "paris" in text.lower() and lp is not None)
        results["tests"]["t1_factual_logprobs"] = {
            "passed": t1_ok, "status": st, "latency_s": round(dt, 4),
            "finish_reason": fr, "has_logprobs": lp is not None,
            "usage": body.get("usage"), "text": text[:300],
        }
    except Exception as e:
        results["tests"]["t1_factual_logprobs"] = {"passed": False, "error": str(e)}
    print(f"[verify] Test 1 (factual+logprobs): {'PASS' if t1_ok else 'FAIL'} -> {results['tests']['t1_factual_logprobs']}")

    # Test 2: Code generation
    t2_ok = False
    try:
        st, body, dt = http_post_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Write a Python function def fib(n) returning the nth Fibonacci number."}],
                "temperature": 0,
                "max_tokens": 192,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        choice = body["choices"][0]
        msg = choice["message"]
        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        t2_ok = (st == 200 and bool(text) and "def fib" in text and not is_garbage(text))
        results["tests"]["t2_code"] = {
            "passed": t2_ok, "status": st, "latency_s": round(dt, 4),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"), "text": text[:300],
        }
    except Exception as e:
        results["tests"]["t2_code"] = {"passed": False, "error": str(e)}
    print(f"[verify] Test 2 (code): {'PASS' if t2_ok else 'FAIL'} -> {results['tests']['t2_code']}")

    # Test 3: Cross-threshold long prompt (~10K tokens) with needle
    needle = "X-BW1000-CANARY-7492"
    long_prefix = build_long_code_context(target_chars=38000, needle=needle)
    t3_ok = False
    t3_dt = None
    try:
        st, body, dt = http_post_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": long_prefix + "Question: What is the exact value of canary_header_value in config/production_token.yaml? Reply with the exact value only.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
        )
        t3_dt = dt
        choice = body["choices"][0]
        msg = choice["message"]
        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        t3_ok = (st == 200 and bool(text) and not is_garbage(text) and needle in text)
        results["tests"]["t3_long_needle_10k"] = {
            "passed": t3_ok, "status": st, "latency_s": round(dt, 4),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"), "text": text[:300],
        }
    except Exception as e:
        results["tests"]["t3_long_needle_10k"] = {"passed": False, "error": str(e)}
    print(f"[verify] Test 3 (long ~10K needle): {'PASS' if t3_ok else 'FAIL'} -> {results['tests']['t3_long_needle_10k']}")

    # Test 4: Prefix cache repeat with 32-token suffix change
    t4_ok = False
    try:
        st, body, dt = http_post_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": long_prefix + "Follow-up check: Also read the pd_ratio and canary_header_value in config/production_token.yaml and print both on one line separated by a space.",
                    }
                ],
                "temperature": 0,
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
        )
        choice = body["choices"][0]
        msg = choice["message"]
        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        speedup = (t3_dt / dt) if (t3_dt and dt > 0) else None
        t4_ok = (st == 200 and bool(text) and not is_garbage(text) and needle in text and "4P4D" in text)
        results["tests"]["t4_prefix_cache_repeat"] = {
            "passed": t4_ok, "status": st, "cold_latency_s": round(t3_dt, 4) if t3_dt else None,
            "warm_latency_s": round(dt, 4), "e2e_speedup": round(speedup, 2) if speedup else None,
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"), "text": text[:300],
        }
    except Exception as e:
        results["tests"]["t4_prefix_cache_repeat"] = {"passed": False, "error": str(e)}
    print(f"[verify] Test 4 (prefix repeat): {'PASS' if t4_ok else 'FAIL'} -> {results['tests']['t4_prefix_cache_repeat']}")

    all_passed = all([t1_ok, t2_ok, t3_ok, t4_ok])
    results["all_passed"] = all_passed
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[verify] Saved report to {args.out}")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
