#!/usr/bin/env python3
"""Benchmark Naive per-layer/per-block P->D KV copy vs GPU Gather/Scatter large-packet P2P on BW1000."""
import json
from pathlib import Path
import os
import sys
import threading
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_patches.kv_connector_gs.gather_scatter import (
    Qwen4HybridCacheLayout,
    pack_hybrid_kv_triton,
    unpack_hybrid_kv_triton,
    pack_hybrid_kv_torch,
    unpack_hybrid_kv_torch,
    chunk_copy_p2p,
)


def bench_pair(src_gpu: int, dst_gpu: int, seq_len: int = 8192, warmup: int = 3, iters: int = 10, verify: bool = True):
    layout = Qwen4HybridCacheLayout()
    num_sel_blocks = seq_len // layout.block_size
    num_sel_slots = 1
    total_pool_blocks = max(num_sel_blocks * 4, 2048)
    total_pool_slots = 64

    total_numel = layout.total_transfer_numel(num_sel_blocks, num_sel_slots)
    total_bytes = layout.total_transfer_bytes(num_sel_blocks, num_sel_slots)
    total_mb = total_bytes / (1024 * 1024)

    with torch.cuda.device(src_gpu):
        src_qsa = torch.randn(layout.num_qsa_layers, total_pool_blocks, layout.qsa_block_numel, dtype=layout.dtype, device=f"cuda:{src_gpu}")
        src_dn = torch.randn(layout.num_deltanet_layers, total_pool_slots, layout.dn_state_numel, dtype=layout.dtype, device=f"cuda:{src_gpu}")
        gen = torch.Generator(device="cpu").manual_seed(1234)
        src_bids = torch.randperm(total_pool_blocks, generator=gen)[:num_sel_blocks].to(f"cuda:{src_gpu}", dtype=torch.int64)
        src_sids = torch.tensor([7], device=f"cuda:{src_gpu}", dtype=torch.int64)
        send_buf = torch.empty(total_numel, dtype=layout.dtype, device=f"cuda:{src_gpu}")

    with torch.cuda.device(dst_gpu):
        dst_qsa_naive = torch.zeros_like(src_qsa, device=f"cuda:{dst_gpu}")
        dst_dn_naive = torch.zeros_like(src_dn, device=f"cuda:{dst_gpu}")
        dst_qsa_gs_tri = torch.zeros_like(src_qsa, device=f"cuda:{dst_gpu}")
        dst_dn_gs_tri = torch.zeros_like(src_dn, device=f"cuda:{dst_gpu}")
        dst_qsa_gs_pt = torch.zeros_like(src_qsa, device=f"cuda:{dst_gpu}")
        dst_dn_gs_pt = torch.zeros_like(src_dn, device=f"cuda:{dst_gpu}")
        dst_bids = torch.randperm(total_pool_blocks, generator=gen)[:num_sel_blocks].to(f"cuda:{dst_gpu}", dtype=torch.int64)
        dst_sids = torch.tensor([19], device=f"cuda:{dst_gpu}", dtype=torch.int64)
        recv_buf = torch.empty(total_numel, dtype=layout.dtype, device=f"cuda:{dst_gpu}")

    src_bids_cpu = src_bids.cpu().tolist()
    dst_bids_cpu = dst_bids.cpu().tolist()
    src_sids_cpu = src_sids.cpu().tolist()
    dst_sids_cpu = dst_sids.cpu().tolist()

    def run_naive(dq, dd):
        calls = 0
        for l in range(layout.num_qsa_layers):
            for sb, db in zip(src_bids_cpu, dst_bids_cpu):
                dq[l, db].copy_(src_qsa[l, sb], non_blocking=True)
                calls += 1
        for l in range(layout.num_deltanet_layers):
            for ss, ds in zip(src_sids_cpu, dst_sids_cpu):
                dd[l, ds].copy_(src_dn[l, ss], non_blocking=True)
                calls += 1
        return calls

    def run_gs_triton(dq, dd, chunk_bytes=8 * 1024 * 1024):
        pack_hybrid_kv_triton(src_qsa, src_dn, src_bids, src_sids, send_buf)
        torch.cuda.synchronize(src_gpu)
        pkts = chunk_copy_p2p(recv_buf, send_buf, chunk_bytes=chunk_bytes)
        torch.cuda.synchronize(dst_gpu)
        unpack_hybrid_kv_triton(recv_buf, dq, dd, dst_bids, dst_sids)
        return pkts

    def run_gs_torch(dq, dd, chunk_bytes=8 * 1024 * 1024):
        pack_hybrid_kv_torch(src_qsa, src_dn, src_bids, src_sids, send_buf)
        torch.cuda.synchronize(src_gpu)
        pkts = chunk_copy_p2p(recv_buf, send_buf, chunk_bytes=chunk_bytes)
        torch.cuda.synchronize(dst_gpu)
        unpack_hybrid_kv_torch(recv_buf, dq, dd, dst_bids, dst_sids)
        return pkts

    exact_triton = True
    exact_torch = True
    if verify:
        run_naive(dst_qsa_naive, dst_dn_naive)
        run_gs_triton(dst_qsa_gs_tri, dst_dn_gs_tri)
        run_gs_torch(dst_qsa_gs_pt, dst_dn_gs_pt)
        torch.cuda.synchronize(src_gpu)
        torch.cuda.synchronize(dst_gpu)
        exact_triton = bool(torch.equal(dst_qsa_naive, dst_qsa_gs_tri) and torch.equal(dst_dn_naive, dst_dn_gs_tri))
        exact_torch = bool(torch.equal(dst_qsa_naive, dst_qsa_gs_pt) and torch.equal(dst_dn_naive, dst_dn_gs_pt))
        assert exact_triton, "Triton Gather/Scatter mismatch!"
        assert exact_torch, "PyTorch Gather/Scatter mismatch!"

    def time_fn(fn):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(src_gpu)
        torch.cuda.synchronize(dst_gpu)
        t0 = time.perf_counter()
        calls = 0
        for _ in range(iters):
            calls = fn()
        torch.cuda.synchronize(src_gpu)
        torch.cuda.synchronize(dst_gpu)
        dt = (time.perf_counter() - t0) / iters
        return dt * 1000.0, (total_bytes / 1e9) / dt, calls

    naive_ms, naive_gbps, naive_calls = time_fn(lambda: run_naive(dst_qsa_naive, dst_dn_naive))
    tri_ms, tri_gbps, tri_pkts = time_fn(lambda: run_gs_triton(dst_qsa_gs_tri, dst_dn_gs_tri))
    pt_ms, pt_gbps, pt_pkts = time_fn(lambda: run_gs_torch(dst_qsa_gs_pt, dst_dn_gs_pt))

    torch.cuda.synchronize(src_gpu)
    torch.cuda.synchronize(dst_gpu)
    t0 = time.perf_counter()
    for _ in range(iters):
        pack_hybrid_kv_triton(src_qsa, src_dn, src_bids, src_sids, send_buf)
    torch.cuda.synchronize(src_gpu)
    pack_ms = (time.perf_counter() - t0) / iters * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters):
        chunk_copy_p2p(recv_buf, send_buf, 8 * 1024 * 1024)
    torch.cuda.synchronize(dst_gpu)
    xfer_ms = (time.perf_counter() - t0) / iters * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters):
        unpack_hybrid_kv_triton(recv_buf, dst_qsa_gs_tri, dst_dn_gs_tri, dst_bids, dst_sids)
    torch.cuda.synchronize(dst_gpu)
    unpack_ms = (time.perf_counter() - t0) / iters * 1000.0

    res = {
        "pair": f"GPU{src_gpu}->GPU{dst_gpu}",
        "seq_len": seq_len,
        "num_qsa_layers": layout.num_qsa_layers,
        "num_deltanet_layers": layout.num_deltanet_layers,
        "num_blocks": num_sel_blocks,
        "total_mb": round(total_mb, 2),
        "total_bytes": total_bytes,
        "bit_exact_triton": exact_triton,
        "bit_exact_torch": exact_torch,
        "naive": {"avg_ms": round(naive_ms, 3), "eff_GBps": round(naive_gbps, 2), "p2p_calls": naive_calls},
        "gs_triton": {
            "avg_ms": round(tri_ms, 3),
            "eff_GBps": round(tri_gbps, 2),
            "p2p_calls": tri_pkts,
            "breakdown_ms": {"pack": round(pack_ms, 3), "p2p_xfer": round(xfer_ms, 3), "unpack": round(unpack_ms, 3)},
            "speedup_vs_naive": round(naive_ms / tri_ms, 2),
            "pkt_reduction": round(naive_calls / tri_pkts, 1),
        },
        "gs_torch": {
            "avg_ms": round(pt_ms, 3),
            "eff_GBps": round(pt_gbps, 2),
            "p2p_calls": pt_pkts,
            "speedup_vs_naive": round(naive_ms / pt_ms, 2),
        },
    }
    print(json.dumps(res, indent=2))
    return res


def bench_4p4d_parallel(seq_len: int = 8192, warmup: int = 3, iters: int = 10):
    pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
    layout = Qwen4HybridCacheLayout()
    num_sel_blocks = seq_len // layout.block_size
    num_sel_slots = 1
    total_pool_blocks = max(num_sel_blocks * 4, 2048)
    total_pool_slots = 64
    total_numel = layout.total_transfer_numel(num_sel_blocks, num_sel_slots)
    total_bytes = layout.total_transfer_bytes(num_sel_blocks, num_sel_slots)

    envs = []
    for s, d in pairs:
        with torch.cuda.device(s):
            sq = torch.randn(layout.num_qsa_layers, total_pool_blocks, layout.qsa_block_numel, dtype=layout.dtype, device=f"cuda:{s}")
            sd = torch.randn(layout.num_deltanet_layers, total_pool_slots, layout.dn_state_numel, dtype=layout.dtype, device=f"cuda:{s}")
            sb = torch.arange(num_sel_blocks, device=f"cuda:{s}", dtype=torch.int64) * 2
            ss = torch.tensor([3], device=f"cuda:{s}", dtype=torch.int64)
            sbuf = torch.empty(total_numel, dtype=layout.dtype, device=f"cuda:{s}")
        with torch.cuda.device(d):
            dq = torch.zeros_like(sq, device=f"cuda:{d}")
            dd = torch.zeros_like(sd, device=f"cuda:{d}")
            db = torch.arange(num_sel_blocks, device=f"cuda:{d}", dtype=torch.int64) * 2 + 1
            ds = torch.tensor([5], device=f"cuda:{d}", dtype=torch.int64)
            rbuf = torch.empty(total_numel, dtype=layout.dtype, device=f"cuda:{d}")
        envs.append((s, d, sq, sd, sb, ss, sbuf, dq, dd, db, ds, rbuf))

    barrier = threading.Barrier(len(envs))
    times = [0.0] * len(envs)

    def worker(idx, e):
        s, d, sq, sd, sb, ss, sbuf, dq, dd, db, ds, rbuf = e
        for _ in range(warmup):
            pack_hybrid_kv_triton(sq, sd, sb, ss, sbuf)
            torch.cuda.synchronize(s)
            chunk_copy_p2p(rbuf, sbuf, 8 * 1024 * 1024)
            torch.cuda.synchronize(d)
            unpack_hybrid_kv_triton(rbuf, dq, dd, db, ds)
            torch.cuda.synchronize(d)
        barrier.wait()
        t0 = time.perf_counter()
        for _ in range(iters):
            pack_hybrid_kv_triton(sq, sd, sb, ss, sbuf)
            torch.cuda.synchronize(s)
            chunk_copy_p2p(rbuf, sbuf, 8 * 1024 * 1024)
            torch.cuda.synchronize(d)
            unpack_hybrid_kv_triton(rbuf, dq, dd, db, ds)
            torch.cuda.synchronize(d)
        times[idx] = (time.perf_counter() - t0) / iters

    ts = [threading.Thread(target=worker, args=(i, e)) for i, e in enumerate(envs)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    max_ms = max(times) * 1000.0
    agg_gbps = (len(envs) * total_bytes / 1e9) / max(times)
    res = {
        "mode": "4P_to_4D_parallel_triton_gs",
        "pairs": [f"{s}->{d}" for s, d in pairs],
        "seq_len": seq_len,
        "per_pair_mb": round(total_bytes / (1024 * 1024), 2),
        "total_mb": round(len(envs) * total_bytes / (1024 * 1024), 2),
        "max_pair_ms": round(max_ms, 3),
        "per_pair_ms": [round(t * 1000.0, 3) for t in times],
        "aggregate_eff_GBps": round(agg_gbps, 2),
    }
    print(json.dumps(res, indent=2))
    return res


def main():
    out_path = Path(__file__).resolve().parents[2] / "results" / "m0_pd_kv_transfer.json"
    assert torch.cuda.device_count() >= 8, "Need 8 GPUs (unset HIP_VISIBLE_DEVICES)"
    results = {
        "single_pair_8k": bench_pair(0, 4, seq_len=8192, warmup=3, iters=10, verify=True),
        "single_pair_16k": bench_pair(0, 4, seq_len=16384, warmup=2, iters=8, verify=True),
        "parallel_4p4d_8k": bench_4p4d_parallel(seq_len=8192, warmup=3, iters=10),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
