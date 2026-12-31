import json
import statistics
import sys
from pathlib import Path
from trace_parts import events,index

def main(folder,packet,out):
    g,_=index(events(folder))
    observations=[]
    for k,grp in g.items():
        if not grp["P_hit"] or not grp["P_out"] or not grp["P_alloc"]:continue
        n=grp["P_hit"][-1]["n"]
        if n<3000 or grp["P_hit"][-1]["local"] or k[1]!="v":continue
        elapsed=grp["P_out"][-1]["stamp"]-grp["P_alloc"][0]["stamp"]
        observations.append(dict(tid=k,n=n,seconds=elapsed,ms_1k=1e6*elapsed/n))
    runs=json.loads(packet.read_text())["packets"][1:]
    rates=[r["loaded"]["bytes"]/r["get_s"]/1e9 for r in runs]
    if not observations or not rates:raise ValueError("missing cold P or packet samples")
    cfg=dict(P_ms_1k=min(r["ms_1k"] for r in observations),read_GBps=min(rates),observations=observations,reads=rates)
    if not .01<cfg["read_GBps"]<200 or not 1<cfg["P_ms_1k"]<10000:raise ValueError("invalid calibration")
    history=folder.parent/"hgraph"/"long8.parts.json"
    if history.exists():
        rows=json.loads(history.read_text())["records"]
        q=[1000*(r["p_queue"]+r["p_before"])/r["p_inflight"] for r in rows if r.get("p_inflight",0)>0 and r["p_service"]>0]
        d=[1e6*r["d_residual"]/r["d_tail"] for r in rows if 750<=r["d_tail"] and r["d_residual"]>0]
        if not q or not d:raise ValueError("missing long service samples")
        cfg.update(p_waiter_ms=statistics.median(q),d_extra_ms_1k=statistics.median(d),
            long_source="hgraph/long8.parts.json",queue_n=len(q),decode_n=len(d))
    out.write_text(json.dumps(cfg,indent=2))
    print("calibrated",cfg["P_ms_1k"],cfg["read_GBps"])

if __name__=="__main__":main(*map(Path,sys.argv[1:]))
