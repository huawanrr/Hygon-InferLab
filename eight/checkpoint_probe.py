import asyncio
import json
from pathlib import Path
import sys
from uuid import uuid4

async def collect(d):
    import aiohttp
    from cross_probe import observe
    from tail_probe import question
    with (d/"boundary.jsonl").open("x") as f:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as client:
            for stage in ("B1","B4","B5"):
                key=uuid4().hex+"-1"
                for turn,role in enumerate(("seed","warm")):
                    text,target=question(role,4800)
                    h={"X-Session":key,"X-Turn":str(turn),"X-BW-Variant":"first","X-BW-Prefill":"interleave",
                       "X-BW-Trial":"1","X-BW-Trajectory":"1","X-BW-Stage":stage}
                    if stage!="B1":h["X-BW-Policy"]="active"
                    row=await observe(client,key,text,target,stage,turn,h.get("X-BW-Policy"),"interleave",h)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
                    print(stage,turn,row["usage"]["prompt_tokens"],row["answer"]==target,flush=True)
                    if row["answer"].strip()!=target:raise ValueError("wrong canary")

def require(x,reason):
    if not x:raise ValueError(reason)

def archival(d,schedules):
    from trace_parts import events,index
    from collections import Counter
    groups,_=index(events(d))
    result={}
    for stage,data in schedules.items():
        counts=Counter()
        for row in data["rows"]:
            if not row["growing"]:continue
            g=groups[row["tid"]]
            n=g["P_in"][0]["n"]
            local=g["P_hit"][-1]["local"]
            widths=row["widths"]
            policy=row["policy"] or "ordinary"
            counts[policy]+=1
            require(n==local+sum(widths) and all(t>0 for t in widths),"unmatched P batch")
            if len(widths)==3:counts["three"]+=1
            if len(widths)<3 or widths[-2]!=528 or n%1056<=528:continue
            k=n//1056*1056
            require(local+sum(widths[:-2])==k and widths[-1]==n%528,"wrong remainder")
            if not g["boundary_alloc"]:continue
            require([x["n"] for x in g["boundary_alloc"]]==[k] and
                    [x["n"] for x in g["boundary_reopen"]]==[k],"checkpoint not consumed")
            counts["split_"+policy]+=1
        result[stage]=dict(counts)
    return result

def inspect(d,ref):
    from trace_parts import events,index
    from tail_probe import trial
    from guard_probe import validate_guard
    g,routes=index(events(d))
    data=[json.loads(x) for x in (d/"boundary.jsonl").read_bytes().splitlines()]
    require([(x["stage"],x["turn"]) for x in data]==[(s,i) for s in ("B1","B4","B5") for i in (0,1)],"incomplete pairing")
    baseline,=[r for r in json.loads((ref/"tail/audit.json").read_bytes())["rows"] if r["n"]==4800]
    require(baseline["widths"]==[4224,528,154] and baseline["hit"]==9504,"wrong original probe")
    by_stage={}
    for row in data:
        s,t=row["stage"],row["turn"]
        require(row["policy"]==("active" if s!="B1" else None) and row["match"] and
            row["answer"].strip()=="X-HGU-1381" and row["sha"]==baseline["inputs"][2*t] and
            row["ids"]==baseline["outputs"][2*t] and row["usage"]["completion_tokens"]==len(row["ids"]),"changed trial")
        key=row["key"]
        route=routes[(key,t)]
        tid=route["tid"]
        z=g[tid]
        entry,=z["P_in"]
        hit=z["P_hit"][-1]["local"]
        n=entry["n"]
        local=z["D_hit"][-1]["local"]
        remote=z["D_alloc"][0]["external"]
        require(route["path"]==route["variant"]=="first" and route["growing"]==bool(t)
            and entry["trial"]==trial(key) and entry["priority"]==-t and n==row["usage"]["prompt_tokens"]
            and len(z["release"])==1 and not z["release"][0]["expired"],"route or handoff")
        require(not any(z[k] for k in ("boundary_alloc","boundary_miss","boundary_reopen","tier_seed","store_put","store_get")),"unexpected extra checkpoint")
        steps=sorted(z["P_batch"],key=lambda b:b["step"])
        widths=[b["counts"][b["tid"].index(tid)] for b in steps]
        require(hit+sum(widths)==local+remote==n and all(b["tid"]==[tid] for b in steps),"mismatched or shared prefill")
        if t:
            if s!="B1":validate_guard(route,z)
            require(hit==local==baseline["hit"] and key==by_stage[s][0]["key"],"prefix lost")
            require(widths==[sum(baseline["widths"][:2]),baseline["widths"][2]],"unexpected active split")
        else:require(hit==local==0,"unexpected prefix")
        by_stage.setdefault(s,[]).append(dict(key=key,turn=t,tid=tid,widths=widths,n=n,p=hit,d=local,delta=remote))
    require(len({v[0]["key"] for v in by_stage.values()})==3,"salt collision")
    seeds={}
    for row in json.loads((d/"first_idle.json").read_bytes()):
        if row["turn"]!=1:continue
        z=g[row["tid"]]
        k=row["n"]//1056*1056
        require(all([x["n"] for x in z[ev]]==[k] for ev in ("boundary_alloc","boundary_reopen","tier_seed")),"snapshot boundary lost")
        require([x["n"] for x in z["store_put"]]==([] if row["stage"]=="B1" else [k]),"wrong store boundary")
        seeds[row["stage"]]=k
    require(set(seeds)=={"B1","B2","B4","B5"},"missing save samples")
    return dict(previous=baseline["widths"],current=by_stage,checkpoints=seeds)

if __name__=="__main__":
    asyncio.run(collect(Path(sys.argv[1])))
