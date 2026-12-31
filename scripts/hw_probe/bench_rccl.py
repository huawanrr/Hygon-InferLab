#!/usr/bin/env python3
"""Benchmark RCCL/torch.distributed AllReduce & AllToAll on BW1000."""
import json
import os
import sys
import time
import torch
import torch.distributed as dist

def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    label = sys.argv[2] if len(sys.argv) > 2 else f"N{world_size}"

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")

    sizes_mb = [1, 4, 16, 64, 128, 256]
    warmup = 5
    iters = 20
    dtype = torch.bfloat16
    elem_bytes = 2

    results = {
        "label": label,
        "world_size": world_size,
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES", "ALL"),
        "dtype": "bfloat16",
        "warmup": warmup,
        "iters": iters,
        "all_reduce": [],
        "all_to_all": [],
    }

    for sz_mb in sizes_mb:
        nbytes = sz_mb * 1024 * 1024
        numel = nbytes // elem_bytes
        # Make divisible by world_size for all_to_all_single
        numel = (numel // world_size) * world_size
        actual_bytes = numel * elem_bytes

        # --- AllReduce ---
        x = torch.randn(numel, dtype=dtype, device=device)
        for _ in range(warmup):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        algbw = (actual_bytes / 1e9) / dt
        busbw = algbw * (2.0 * (world_size - 1) / world_size)
        if rank == 0:
            results["all_reduce"].append({
                "size_mb": sz_mb,
                "actual_bytes": actual_bytes,
                "avg_ms": round(dt * 1000, 4),
                "algbw_GBps": round(algbw, 2),
                "busbw_GBps": round(busbw, 2),
            })

        # --- AllToAll ---
        inp = torch.randn(numel, dtype=dtype, device=device)
        out = torch.empty_like(inp)
        for _ in range(warmup):
            dist.all_to_all_single(out, inp)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_to_all_single(out, inp)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        algbw = (actual_bytes / 1e9) / dt
        busbw = algbw * ((world_size - 1) / world_size)
        if rank == 0:
            results["all_to_all"].append({
                "size_mb": sz_mb,
                "actual_bytes": actual_bytes,
                "avg_ms": round(dt * 1000, 4),
                "algbw_GBps": round(algbw, 2),
                "busbw_GBps": round(busbw, 2),
            })

        del x, inp, out

    if rank == 0:
        print(f"=== RCCL {label} (world={world_size}, HIP_VISIBLE={results['hip_visible_devices']}) ===")
        print("AllReduce:")
        for r in results["all_reduce"]:
            print(f"  {r['size_mb']:4d} MB | {r['avg_ms']:8.3f} ms | algBW {r['algbw_GBps']:7.2f} GB/s | busBW {r['busbw_GBps']:7.2f} GB/s")
        print("AllToAll:")
        for r in results["all_to_all"]:
            print(f"  {r['size_mb']:4d} MB | {r['avg_ms']:8.3f} ms | algBW {r['algbw_GBps']:7.2f} GB/s | busBW {r['busbw_GBps']:7.2f} GB/s")
        if out_path:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
