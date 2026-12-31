import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from eight import audit


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "evidence" / "replay"
REFERENCE = ROOT / "eight" / "reference.jsonl"
LONG = ("dual", "ep8", *(f"hfinal-B{n}" for n in range(1, 6)), "hr5guard-B1", "hr5guard-B4", "hr5guard-B5")
SHORT = ("hr5guard-c16", "hr5guard-c32")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_long(path, reference):
    rows = {}
    tier = dict(saved=0, loaded=0, read_ahead=0, archive_bytes=0)
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["session"], int(row["turn"])
            require(key in reference and key not in rows, f"Unexpected or repeated turn {key}")
            ref = reference[key]
            require(row["prompt_sha256"] == ref["prompt_hash"], f"Prompt mismatch {key}")
            start, stop, ttft, tpot, gap = (float(row[x]) for x in ("start_s", "stop_s", "ttft_s", "tpot_ms", "peak_gap_ms"))
            prompt, output = int(row["prompt_tokens"]), int(row["completion_tokens"])
            require(all(isfinite(t) and t >= 0 for t in (start, stop, ttft, tpot, gap)), f"Bad time {key}")
            require(0 < output <= ref["event"]["output_tokens"] and 0 < prompt <= 65536 - output, f"Bad length {key}")
            require(abs(stop - start - ttft - tpot * max(1, output - 1) / 1000) < 1e-5, f"Timing mismatch {key}")
            require(row["break"] in ("0", "1") and row["route"] in ("first", "ppd", "native"), f"Bad route {key}")
            for field in tier:
                count = int(row[field])
                require(count >= 0, f"Negative {field} {key}")
                tier[field] += count
            rows[key] = dict(usage=dict(prompt_tokens=prompt, completion_tokens=output), event=ref["event"],
                             start=start, stop=stop, ttft_s=ttft, tpot_ms=tpot, compact=row["break"] == "1",
                             gap=gap, route=row["route"])
    require(rows.keys() == reference.keys(), f"Incomplete run {path.name}")
    for (sid, turn), row in rows.items():
        if turn:
            require(rows[sid, turn-1]["stop"] <= row["start"], f"Overlapping session {sid}")
    data = list(rows.values())
    wall = max(r["stop"] for r in data) - min(r["start"] for r in data)
    return dict(audit.describe(data, wall), **tier, gap_over_500=sum(r["gap"] > 500 for r in data),
                ppd=sum(r["route"] == "ppd" for r in data), inputs=sum(r["usage"]["prompt_tokens"] for r in data),
                long50k=sum(r["usage"]["prompt_tokens"] >= 50000 for r in data))


def verify(folder=DATA):
    index = json.loads((folder / "index.json").read_bytes())
    require(sha256(REFERENCE.read_bytes()).hexdigest() == index["reference_sha256"], "Bad reference digest")
    reference = audit.records(REFERENCE)
    require(len(reference) == 282 and len({key[0] for key in reference}) == 8, "Incomplete workload")
    for record in reference.values():
        require(sha256(record["reply"].encode()).hexdigest() == record["reply_hash"], "Bad reference reply")
    runs = index["runs"]
    require(set(runs) == set(LONG + SHORT), "Unexpected run list")
    results = {}
    for name in LONG + SHORT:
        path = folder / (name + (".csv" if name in LONG else ".json"))
        require(sha256(path.read_bytes()).hexdigest() == runs[name]["sha256"], f"Bad digest {name}")
        stats = check_long(path, reference) if name in LONG else audit.short(path)
        require(stats == runs[name]["metrics"], f"Metrics differ for {name}")
        results[name] = stats
    return results


def show(results):
    print("Historical experiments only | TTFT < 2 s and TPOT < 50 ms")
    print(f"{'run':16s} {'met':>8s} {'good tok/s':>12s} {'TTFT p95 s':>12s} {'follow p95 s':>14s} {'TPOT p99 ms':>13s}")
    for name, stats in results.items():
        count = f"{stats['ok']}/{stats['n']}"
        print(f"{name:16s} {count:>8s} {stats['good_tps']:12.3f} {stats['ttft95']:12.3f} "
              f"{stats['follow95']:14.3f} {stats['tpot99']:13.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute metrics from recorded BW1000 request timings.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    stats = verify()
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        show(stats)
