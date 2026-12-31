import json,re
from pathlib import Path
from run_live_agent_bench import percentile

for mode in ("pd","ipc"):
    d=Path("results")/mode
    log=(d/"8100.log").read_text(errors="replace")
    rows=[]
    for line in log.splitlines():
        if "KV Transfer metrics:" in line or "IPC_VERIFIED" in line or "BW_GROUP" in line or "BW_SEND" in line or "IPC_COPY" in line:
            rows.append(line)
    (d/"transfer_evidence.txt").write_text("\n".join(rows)+"\n")
    windows=re.findall(r"Num successful transfers=(\d+), Avg xfer time \(ms\)=([0-9.]+), P90 xfer time \(ms\)=([0-9.]+), Avg MB per transfer=([0-9.]+)",log)
    sends=re.findall(r"BW_SEND (\d+) (\d+) (-?\d+)",log)
    n=sum(int(w[0]) for w in windows)
    report=dict(includes_verification=True,includes_ppd=mode=="pd",windows=len(windows),reported_batches=n,
                mean_ms=sum(int(w[0])*float(w[1]) for w in windows)/max(n,1),
                sends=len(sends),bytes=sum(int(s[1]) for s in sends),errors=sum(int(s[2])!=0 for s in sends))
    if mode=="ipc":
        samples=[float(x)*1000 for x in re.findall(r"IPC_COPY \d+ \d+ \d+ ([0-9.e+-]+)",log)]
        report.update(median_ms=percentile(samples,50),p99_ms=percentile(samples,99),verified=[int(x) for x in re.findall(r"IPC_VERIFIED (\d+)",log)])
    print(mode,report)
    (d/"transfer_stats.json").write_text(json.dumps(report,indent=2))
