import json
import math
import sys
import statistics
from collections import defaultdict
from pathlib import Path

def pick(evaluations):
    if len(evaluations)!=2 or set(r["kind"] for r in evaluations)!={"uniform","skew"}:raise ValueError("missing distribution")
    a,b=evaluations
    if any(a[k]!=b[k] for k in ("role","m","local_experts","width","experts","inputs","topk","invocation","file")):raise ValueError("different shapes")
    variants={}
    for k in sorted(a["variants"].keys()&b["variants"].keys()):
        evidence=[r["variants"][k] for r in evaluations]
        if any("median" not in q or q["different"] or q["maximum"]!=0 or not q["stable"] for q in evidence):continue
        if any(q["cfg"]!=evidence[0]["cfg"] or q["n"]!=a["m"]*a["inputs"] for q in evidence):raise ValueError("inconsistent run")
        ratios={}
        for row,q in zip(evaluations,evidence):
            if len(q["ms"])!=7 or any(not x>0 or not math.isfinite(x) for x in q["ms"]):raise ValueError("bad samples")
            if statistics.median(q["ms"])!=q["median"]:raise ValueError("bad median")
            ratios[row["kind"]]=row["variants"]["default"]["median"]/q["median"]
        variants[k]=dict(speedups=ratios,minimum=min(ratios.values()),cfg=evidence[0]["cfg"])
    best=max(variants,key=lambda k:variants[k]["minimum"])
    winner=best if variants[best]["minimum"]>=1.08 else "default"
    return dict(m=a["m"],role=a["role"],file=a["file"],choice=winner,config=variants[winner]["cfg"],
        gains=variants[winner]["speedups"],tested=len(a["variants"]),exact=len(variants),
        best_minimum=variants[best]["minimum"],default=a["variants"]["default"]["cfg"])

def table(results):
    if len({x["m"] for x in results})!=len(results) or len({x["file"] for x in results})!=1:raise ValueError("mixed/double measurements")
    limits=[(1,32),(33,64),(65,96),(97,128),(129,512),(513,16384)]
    items={}
    for low,high in limits:
        candidates=[row for row in results if low<=row["m"]<=high]
        if not candidates:raise ValueError(("missing range",low,high))
        default=candidates[0]["default"]
        if any(r["default"]!=default for r in candidates):raise ValueError(("unmatched default",low,high))
        for row in candidates:items[row["m"]]=row["config"]
        for border in (low,high):items.setdefault(border,default)
    return dict(sorted(items.items()))

def main(folder):
    grouped=defaultdict(list)
    for f in sorted(folder.glob("*.json")):
        if not f.stem.startswith(("tp_","dp_")) or not f.with_suffix(".done").exists():continue
        data=json.loads(f.read_text())
        if len(data["measurements"])!=2*len(data["sizes"]):raise ValueError("incomplete run")
        for r in data["measurements"]:grouped[r["role"],r["m"]].append(r)
    details=[pick(evs) for key,evs in sorted(grouped.items())]
    if not details:raise ValueError("empty probe")
    out=folder/"configs"
    out.mkdir(exist_ok=True)
    for role in ("tp","dp"):
        rows=[r for r in details if r["role"]==role]
        if not rows:continue
        if not all(r["file"] in ("E=256,N=128,device_name=BW.json","E=64,N=512,device_name=BW.json") for r in rows):raise ValueError("unsupported target")
        settings=table(rows)
        file=out/rows[0]["file"]
        data=json.dumps(settings,indent=2)
        if file.exists() and file.read_text()!=data:raise FileExistsError(file)
        file.write_text(data)
        print(role,len(rows),sum(r["choice"]!="default" for r in rows),"changes")
    (folder/"picks.json").write_text(json.dumps(details,indent=2))

if __name__=="__main__":main(Path(sys.argv[1]))
