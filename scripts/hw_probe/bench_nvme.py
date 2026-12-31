#!/usr/bin/env python3
"""Benchmark O_DIRECT sequential & random read/write on NVMe (single-disk & thread scaling)."""
import json
from pathlib import Path
import mmap
import os
import random
import shutil
import tempfile
import threading
import time

def aligned_buf(size):
    buf = mmap.mmap(-1, size)
    buf.write(b"\x5a" * size)
    return buf

def run_file_io(path, file_size_mb, block_kb, mode, num_threads, total_ops_per_thread):
    block_size = block_kb * 1024
    num_blocks = (file_size_mb * 1024 * 1024) // block_size
    flags = os.O_DIRECT | (os.O_WRONLY | os.O_CREAT if "write" in mode else os.O_RDONLY)

    if "write" in mode and not os.path.exists(path):
        fd0 = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
        os.close(fd0)

    barrier = threading.Barrier(num_threads)
    bytes_done = [0] * num_threads
    times = [0.0] * num_threads

    def worker(tid):
        fd = os.open(path, flags, 0o644)
        buf = aligned_buf(block_size)
        mv = memoryview(buf)
        rng = random.Random(42 + tid)
        offsets = []
        if "seq" in mode:
            chunk = num_blocks // num_threads
            start = tid * chunk
            for i in range(total_ops_per_thread):
                offsets.append(((start + (i % max(chunk, 1))) % num_blocks) * block_size)
        else:
            for _ in range(total_ops_per_thread):
                offsets.append(rng.randrange(num_blocks) * block_size)

        barrier.wait()
        t0 = time.perf_counter()
        done = 0
        for off in offsets:
            if "write" in mode:
                os.pwrite(fd, mv, off)
            else:
                os.preadv(fd, [mv], off)
            done += block_size
        if "write" in mode:
            os.fsync(fd)
        times[tid] = time.perf_counter() - t0
        bytes_done[tid] = done
        mv.release()
        buf.close()
        os.close(fd)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = max(times)
    total_bytes = sum(bytes_done)
    return {
        "mode": mode,
        "block_kb": block_kb,
        "threads": num_threads,
        "total_mb": round(total_bytes / (1024 * 1024), 1),
        "elapsed_s": round(wall, 4),
        "bandwidth_GBps": round((total_bytes / 1e9) / wall, 3),
    }

def main():
    test_dir = tempfile.mkdtemp(prefix="nvme0_bench-", dir="/tmp")
    test_file = os.path.join(test_dir, "kv_probe.bin")
    file_size_mb = 1024  # 1 GiB
    out_path = Path(__file__).resolve().parents[2] / "results" / "m0_nvme.json"

    results = {
        "test_dir": test_dir,
        "file_size_mb": file_size_mb,
        "note": "The O_DIRECT probe targets the filesystem hosting /tmp.",
        "benchmarks": [],
    }
    try:
        # Initial sequential write to populate 1 GiB file
        init_w = run_file_io(test_file, file_size_mb, 1024, "seq_write", 1, 1024)
        print(f"seq_write 1024KB x1T: {init_w['bandwidth_GBps']:.3f} GB/s ({init_w['elapsed_s']:.2f}s)")
        results["benchmarks"].append(init_w)

        configs = [
            (256, "seq_read", 1, 2048),
            (256, "seq_read", 4, 512),
            (256, "seq_read", 8, 256),
            (1024, "seq_read", 1, 1024),
            (1024, "seq_read", 4, 256),
            (1024, "seq_read", 8, 128),
            (256, "rand_read", 1, 2048),
            (256, "rand_read", 4, 512),
            (256, "rand_read", 8, 256),
            (1024, "rand_read", 4, 256),
            (1024, "rand_read", 8, 128),
            (256, "seq_write", 4, 512),
            (1024, "seq_write", 4, 256),
            (256, "rand_write", 4, 256),
        ]
        for blk_kb, mode, nthr, ops in configs:
            r = run_file_io(test_file, file_size_mb, blk_kb, mode, nthr, ops)
            results["benchmarks"].append(r)
            print(f"{mode:10s} {blk_kb:4d}KB x{nthr}T: {r['bandwidth_GBps']:.3f} GB/s ({r['total_mb']:.0f} MB in {r['elapsed_s']:.3f}s)")
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)
        print("Cleaned up", test_dir)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
