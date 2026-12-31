#!/usr/bin/env python3
"""Measure 1/4/8-GPU concurrent Pinned Host DRAM <-> HBM aggregate bandwidth."""
import json
from pathlib import Path
import os
import threading
import time
import torch

def measure_group(gpu_ids, direction="H2D", size_mb=64, warmup=5, iters=20):
    nbytes = size_mb * 1024 * 1024
    numel = nbytes // 2
    host_bufs = []
    dev_bufs = []
    streams = []
    for gid in gpu_ids:
        with torch.cuda.device(gid):
            h = torch.empty(numel, dtype=torch.bfloat16, pin_memory=True)
            h.fill_(1.0)
            d = torch.empty(numel, dtype=torch.bfloat16, device=f"cuda:{gid}")
            d.fill_(2.0)
            s = torch.cuda.Stream(device=gid)
            host_bufs.append(h)
            dev_bufs.append(d)
            streams.append(s)
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    # Warmup
    for _ in range(warmup):
        for gid, h, d, s in zip(gpu_ids, host_bufs, dev_bufs, streams):
            with torch.cuda.device(gid), torch.cuda.stream(s):
                if direction == "H2D":
                    d.copy_(h, non_blocking=True)
                else:
                    h.copy_(d, non_blocking=True)
    for gid in gpu_ids:
        torch.cuda.synchronize(gid)

    barrier = threading.Barrier(len(gpu_ids))
    per_gpu_times = [0.0] * len(gpu_ids)

    def worker(idx, gid, h, d, s):
        with torch.cuda.device(gid):
            barrier.wait()
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                for _ in range(iters):
                    if direction == "H2D":
                        d.copy_(h, non_blocking=True)
                    else:
                        h.copy_(d, non_blocking=True)
            s.synchronize()
            per_gpu_times[idx] = time.perf_counter() - t0

    threads = [
        threading.Thread(target=worker, args=(i, gid, h, d, s))
        for i, (gid, h, d, s) in enumerate(zip(gpu_ids, host_bufs, dev_bufs, streams))
    ]
    t_wall0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_wall = time.perf_counter() - t_wall0

    total_bytes = len(gpu_ids) * iters * nbytes
    agg_gbps = (total_bytes / 1e9) / max(per_gpu_times)
    per_gpu_gbps = [round((iters * nbytes / 1e9) / dt, 2) for dt in per_gpu_times]
    avg_ms = (max(per_gpu_times) / iters) * 1000
    del host_bufs, dev_bufs, streams
    return {
        "gpus": gpu_ids,
        "direction": direction,
        "size_mb": size_mb,
        "iters": iters,
        "avg_ms": round(avg_ms, 3),
        "aggregate_GBps": round(agg_gbps, 2),
        "per_gpu_GBps": per_gpu_gbps,
        "wall_s": round(t_wall, 4),
    }

def main():
    out_path = Path(__file__).resolve().parents[2] / "results" / "m0_h2d_agg.json"
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 8, f"Expected 8 GPUs, got {n_gpus}. Did you unset HIP_VISIBLE_DEVICES?"
    configs = [
        ("1GPU_0", [0]),
        ("1GPU_4", [4]),
        ("4GPU_0_3", [0, 1, 2, 3]),
        ("4GPU_4_7", [4, 5, 6, 7]),
        ("8GPU_ALL", list(range(8))),
    ]
    results = {"device_count": n_gpus, "benchmarks": []}
    for name, gids in configs:
        for direction in ("H2D", "D2H"):
            r = measure_group(gids, direction=direction, size_mb=64, warmup=5, iters=20)
            r["config"] = name
            results["benchmarks"].append(r)
            print(f"{name:10s} | {direction} | 64MB x{len(gids)} | avg {r['avg_ms']:6.3f} ms | agg {r['aggregate_GBps']:7.2f} GB/s | per_gpu {r['per_gpu_GBps']}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
