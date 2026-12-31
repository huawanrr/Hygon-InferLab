import sys
import json
import re
from pathlib import Path
from trace_parts import events,index
from collections import Counter
from audit import pct

def inspect(d,label):
    groups,routes=index(events(d))
    source=d/"both"/(label+".parts.json")
    records=json.loads(source.read_text())["records"]
    transfers=[r for r in records if r["d_external"]]
    ranks=Counter()
    missed=[]
    for r in records:
        tid=r["tid"]
        trace=groups[tid]
        if r["d_external"]:
            h=trace["hetero"]
            if len(h)!=1 or h[0]["external"]!=r["d_external"] or h[0]["n"]!=r["d_local"]+r["d_external"]:
                raise ValueError(("missing bridge",tid))
            ranks[h[0]["dp_rank"]]+=1
            if h[0]["dp_rank"]!=r["session"]%4:raise ValueError(("wrong DP destination",tid))
        if r["d_external"] or r["d_local"]:
            a=trace["release"]
            if len(a)!=1 or a[0]["expired"]:missed.append(tid)
    dlog=(d/"8101.log").read_text(errors="replace")
    markers=re.findall(r"BW_PLE_PEERS_OK (\d+) (\d+) (\d+) (\d+)",dlog)
    report=dict(n=len(records),moves=len(transfers),ranks=dict(ranks),local_only=len(records)-len(transfers),
        verified=sorted({z["dp_rank"] for g in groups.values() for z in g["hetero"] if z["verified"]}),
        missed=missed,p95_ms=pct([1000*r["ipc"] for r in transfers],95),
        bytes=sum(r["hetero"]["bytes"] for r in transfers),rows=markers)
    print(report)
    (d/(label+".bridge.json")).write_text(json.dumps(report,indent=2))
    if set(ranks)!={0,1,2,3} or report["verified"]!=[0,1,2,3] or missed:raise ValueError("bridge test failed")
    if not len(markers)==4 or any((v[2],v[3])!=("384","3") for v in markers):raise ValueError("PLE validation failed")

if __name__=="__main__":inspect(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "c4")
