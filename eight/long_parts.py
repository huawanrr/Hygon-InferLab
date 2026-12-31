import json
import sys
from pathlib import Path
from collections import Counter
from audit import records,pct,good
from trace_parts import events,index,parts,summarize

def main(folder,job):
    data=records(folder/(job+".jsonl"))
    groups,routes=index(events(folder))
    rows=[]
    stats={}
    for (key,turn),r in data.items():
        event=routes[r["salt"]+key,turn]
        g=groups[event["tid"]]
        x=parts(event,g)
        if x["path"]=="ppd":
            if x["d_external"]!=0 or x["ranks"]!=0 or x["p_local"] is not None or not x["d_local"]:
                raise ValueError(("invalid bypass",event))
        if x["path"]=="store":
            saved=g["store_get"]
            if len(saved)!=1 or saved[0]["n"]!=x["d_external"] or x["p_local"] is not None or x["hetero"] or x["ranks"]:
                raise ValueError(("invalid storage extent",event))
        elif x["hetero"]:
            move=x["hetero"]
            if move["external"]!=x["d_external"] or move["n"]!=x["d_local"]+x["d_external"] or not move["bytes"]:
                raise ValueError(("invalid HMA extent",event))
            if len(g["release"])!=1 or g["release"][0]["expired"]:raise ValueError(("bridge not released",event))
        elif x["d_external"] and x["ranks"]!=4:raise ValueError(("incomplete transfer",event))
        if x["d_tail"]<1 or x["d_local"]+x["d_external"]+x["d_tail"]!=r["usage"]["prompt_tokens"]+(x["path"]=="first"):
            raise ValueError(("inconsistent transfer count",event))
        rows.append(dict(**x,key=key,turn=turn,compact=r["compact"],ttft_s=r["ttft_s"],tpot_ms=r["tpot_ms"],
            first_gap_ms=r["first_gap_ms"],peak_gap_ms=r["peak_gap_ms"],ok=good(r),n=r["usage"]["prompt_tokens"],
            keep=g["keep"],returned=g["return"]))
    for name,subset in (("all",rows),("follow",[r for r in rows if r["turn"]>0 and not r["compact"]]),
                        ("break",[r for r in rows if r["compact"]]),("prefix50k",[r for r in rows if r["n"]>=50000])):
        if not subset:continue
        detail=summarize(subset)
        detail["ok"]=sum(r["ok"] for r in subset)
        detail["tokens"]=sum(r["n"] for r in subset)
        detail["local"]=sum(r["d_local"] for r in subset)
        detail["external"]=sum(r["d_external"] for r in subset)
        detail["tail"]=sum(r["d_tail"] for r in subset)
        detail["tpot99"]=pct([r["tpot_ms"] for r in subset],99)
        detail["bytes"]=sum({(rank,b):size for r in subset for rank,b,size,n in r["batches"]}.values())
        detail["paths"]=dict(Counter(r["path"] for r in subset))
        detail["dp_ranks"]=dict(Counter(r["hetero"]["dp_rank"] for r in subset if r["hetero"]))
        detail["bridge_bytes"]=sum(r["hetero"]["bytes"] for r in subset if r["hetero"])
        stats[name]=detail
    for role in ("P","D"):
        keep=[j for r in rows for j in r["keep"] if j["role"]==role]
        returned=[j for r in rows for j in r["returned"] if j["role"]==role]
        stats[role]=dict(keep=len(keep),returned=len(returned),joint=sum(j["boundary"]>0 for j in keep),
            shared=sum(j["shared"] for j in returned),usable=sum(j["shared"] and j["complete"] for j in returned),
            counters=max(keep,key=lambda e:e["stamp"])["counters"] if keep else {})
    (folder/(job+".parts.json")).write_text(json.dumps(dict(summary=stats,records=rows),indent=2))
    print(stats["all"])
    print(stats["P"],stats["D"])

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
