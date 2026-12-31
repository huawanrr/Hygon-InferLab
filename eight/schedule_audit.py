from collections import defaultdict
from pathlib import Path
from statistics import median
import json
from trace_parts import events,index
from audit import good

def replay(folder,stage,trace=None):
    g,rr=trace or index(events(folder))
    route={p["tid"]:p for p in rr.values()}
    def read(d,s):
        return {(v["event"]["session_id"],v["event"]["turn"]):v for l in (d/("long_"+s+".jsonl")).open() if l.endswith("\n") for v in [json.loads(l)]}
    ref=folder
    if (folder/"tail/compare.json").is_file():
        ref=folder.parent/json.loads((folder/"tail/compare.json").read_bytes())["control"]
        if ref==folder or ref.parent!=folder.parent or not ref.name.isidentifier():
            raise ValueError("wrong control")
    a,b=read(ref,"B1"),read(folder,stage)
    delays=defaultdict(list)
    for tid,group in g.items():
        for y in group["P_yield"]:
            delays[y["ahead"]].append((tid,y))
    if len(a)!=282 or set(a)!=set(b):raise ValueError("missing turns")
    rows=[]
    for k,v in b.items():
        r=rr[v["salt"]+k[0],k[1]]
        tid=r["tid"]
        group=g[tid]
        batches=sorted(group["P_batch"],key=lambda x:x["step"])
        if not batches:
            if r["path"]=="first":raise ValueError("missing P data")
            continue
        cold=[[(u,n) for u,n in zip(x["tid"],x["counts"]) if u!=tid and u in route and not route[u]["growing"]] for x in batches]
        widths=[x["counts"][x["tid"].index(tid)] for x in batches]
        peers={u for x in batches for u in x["tid"] if u!=tid and u in route and route[u]["growing"]}
        impacted=False
        third=False
        for u,y in delays[tid]:
            if y["consecutive"]==3:
                prior=[x for x in g[u]["P_yield"] if x["used"]==y["used"] and x["stamp"]<=y["stamp"]]
                if ([v["consecutive"] for v in prior]!=[1,2,3] or any(v["ahead"]!=tid for v in prior)
                    or not 0<y["remaining"]<=528 or not r["growing"] or route[u]["growing"]
                    or y["remaining"]!=widths[-1] or not y["stamp"]<batches[-1]["scheduled"]
                    or u in batches[-1]["tid"]):raise ValueError(("unverified third yield",u,tid))
                third=True
            if len(widths)<3 or y["consecutive"]!=2:continue
            if any(u==other for other,n in cold[-1]) and 0<widths[-1]<=528 and y["stamp"]<batches[-1]["scheduled"]:
                impacted=True
        row=dict(sid=k[0],turn=k[1],tid=tid,ok=good(v),ttft=v["ttft_s"],tpot=v["tpot_ms"],was=good(a[k]),growing=r["growing"],
            policy=v["policy"],steps=len(widths),cold=any(cold),final=bool(cold[-1]),affected=impacted,third=third,ms=batches[-1]["gpu_ms"],
            mixed=any(len(z["tid"])>1 for z in batches),warm_joint=bool(peers),widths=widths)
        rows.append(row)
    return rows

def classify(rows):
    metrics={}
    for key,pred in [("all",lambda v:True),("earlier",lambda v:v["was"]),("lost",lambda v:v["was"] and not v["ok"]),
            ("alone",lambda v:not v["mixed"]),("warm_joint",lambda v:v["warm_joint"]),
            ("mixed",lambda v:v["mixed"]),("cold",lambda v:v["cold"]),("last_cold",lambda v:v["final"]),
            ("three",lambda v:v["steps"]==3),("exposed",lambda v:v["affected"]),("third",lambda v:v["third"])]:
        group=[v for v in rows if v["growing"] and pred(v)]
        if not group:continue
        metrics[key]=dict(n=len(group),ok=sum(v["ok"] for v in group),was=sum(v["was"] for v in group),
            near=sum(2<=v["ttft"]<2.5 for v in group),p50=round(median(v["ttft"] for v in group),3),
            last_ms=round(median(v["ms"] for v in group),1))
    return metrics

def check(d):
    trace=index(events(d))
    result={}
    tail=json.loads((d/"manifest.json").read_bytes())["env"].get("BW_TAIL_YIELD")=="1"
    from route_report import completed
    for stage in (completed(d) if d.name=="hr5tail" else ("B4","B5") if tail else ("B1","B4","B5")):
        rows=replay(d,stage,trace)
        if any(x["third"] for x in rows) != (tail and stage!="B1"):raise ValueError("unexpected third yield")
        result[stage]=dict(summary=classify(rows),rows=rows)
    return result
