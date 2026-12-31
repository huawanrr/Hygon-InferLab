import json
import sys
from collections import Counter
from audit import records,pct
from report import load,root,rel
from trace_parts import events,index,parts

def event_segments(route,g,row):
    t0=row["start"]
    t1=t0+row["ttft_s"]
    facts=[]
    def add(k,a,b):
        if a is None or b is None:return
        if b<a-.0005:raise ValueError((k,a,b))
        if b>a:facts.append((k,max(a,t0),min(b,t1)))
    p=g["P_alloc"]
    if p:
        at=route.get("submit_at")
        if at:add("gate",at-route.get("gate_wait",0),at)
        add("pqueue",g["P_in"][0]["stamp"],p[0]["stamp"])
        add("pservice",p[0]["stamp"],g["P_out"][0]["stamp"])
    if g["D_in"] and g["D_alloc"]:
        add("dqueue",g["D_in"][0]["stamp"],g["D_alloc"][0]["stamp"])
    for x in g["hetero"]:
        stop=x.get("transfer_end",x["stamp"])
        post=x.get("transfer_post",stop-x["move"])
        add("prep",x.get("transfer_start",post-x["pack"]),post)
        add("waitcopy",post,stop)
    for x in g["store_lane"]:
        a=x["stamp"]-x["elapsed"]
        add("archive_queue",a-x["queued"],a)
        add("restore" if x["operation"]=="restore" else "save",a,x["stamp"])
    for x in g["D_rank_batch"]:
        add("dhost",x["host_start"],x["host_stop"])
    derived=[]
    duplicates=0
    points=sorted(set([t0,t1]+[v for _,a,b in facts if b>a for v in (a,b)]))
    for i,a in enumerate(points[:-1]):
        b=points[i+1]
        matches=[k for k,l,h in facts if a>=l and b<=h]
        if len(matches)>1:duplicates+=b-a
        tag=matches[0] if matches else "other"
        if derived and derived[-1][0]==tag:derived[-1][2]=b-t0
        else:derived.append([tag,a-t0,b-t0])
    if abs(sum(b-a for k,a,b in derived)-row["ttft_s"])>.0001:raise ValueError("TTFT intervals")
    return derived,duplicates

def inspect(folder):
    raw=list(events(folder))
    groups,routes=index(raw)
    result={}
    for p in folder.glob("long*.jsonl"):
        if not p.with_suffix(".done").exists() or not p.with_suffix(".parts.json").exists():continue
        req=records(p)
        begin=min(r["start"] for r in req.values())
        stop=max(r["stop"] for r in req.values())
        rows=[]
        storage=[]
        for key,row in sorted(req.items(),key=lambda item:item[1]["start"]):
            sid,t=key
            route=routes[row["salt"]+sid,t]
            g=groups[route["tid"]]
            info=parts(route,g)
            for kind,sign in (("store_put",1),("tier_gc",-1)):
                for x in g[kind]:storage.append((x["stamp"]-begin,x["bytes"]*sign))
            segments,overlap=event_segments(route,g,row)
            rows.append(dict(sid=sid,t=t,tid=route["tid"],start=row["start"]-begin,stop=row["stop"]-begin,
                n=row["usage"]["prompt_tokens"],hash=row["prompt_hash"],local=info["d_local"],external=info["d_external"],p_local=info["p_local"],
                tail=info["d_tail"],compact=row["compact"],ttft=row["ttft_s"],tpot=row["tpot_ms"],path=info["path"],
                store=(g["store_get"] or [None])[0],p_batches=sum(x["gpu_ms"] for x in g["P_batch"]),
                d_batches=sum(x["gpu_ms"] for x in g["D_rank_batch"]),segments=segments,overlap=overlap))
        balance=0
        occupancy=[]
        for t,b in sorted(storage):
            balance+=b
            if balance<0:raise ValueError((p,"negative occupancy"))
            occupancy.append([t,balance])
        if p.with_suffix(".tier.json").exists() and balance:raise ValueError((p,"missing retirements",balance))
        measured=[]
        for e in raw:
            if e["kind"]!="pressure" or not begin<=e["stamp"]<=stop or not e["p"] or not e["d"]:continue
            measured.append(dict(t=e["stamp"]-begin,p=max(e["p"]),d=max(e["d"]),inflight=e["inflight"],
                clients=e["clients"],waiting=e["waiters"]))
        result[p.stem]=dict(rows=rows,pressure=measured,store=occupancy,elapsed=stop-begin,
            peak_bytes=max([b for t,b in occupancy],default=0),max_hbm=max([x["d"] for x in measured],default=None))
    with (folder/"timeline.json").open("w",encoding="utf8") as file:json.dump(result,file,allow_nan=False)
    print(folder.name,len(result),sum(len(x["pressure"]) for x in result.values()))

if __name__=="__main__":
    for name in sys.argv[1:] or ("hgraph","harc","hcore","hacc","hfront","hfront2","hjoin","hroute","hfinal","heplb","dgate","hbalance","hbal64","mtp","hclean","hfp32"):
        folder=root/name
        if (folder/"router.log").is_file():inspect(folder)
