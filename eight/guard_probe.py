from pathlib import Path
import json
import sys

def labels(n):
    if n==2:return [("s",320)]
    if n==8:return [("a",1770),("b",1770)]
    raise ValueError("choose 2 or 8 sessions")

def label(kind,tag,n):
    return f"{kind}_{tag}_B5_c{n}"

def validate_guard(row,g):
    if len(g["ppd_budget"])!=1:raise ValueError("missing or duplicate guard")
    e=g["ppd_budget"][0]
    p,t=e["pressure"],e["tpot"]
    busy=bool(e["inflight"] or e["probes"])
    cap=1024 if not busy and p is not None and 0<=p<.85 and t is not None and 0<=t<.042 else 0
    est=e["estimate"]
    probed=bool(cap and (est is None or 0<est<=cap))
    if e["budget"]!=cap or e["probe"] is not probed:raise ValueError("wrong guarded decision")
    plans=g["wake_plan"]
    closed=[q["computed"] for q in g["probe_closed"]]
    if len(plans)!=int(probed):raise ValueError("unplanned probe")
    if row["path"]=="first":
        if not g["P_in"] or closed!=([0] if probed else []) or (plans and plans[0]["route"]!="first"):
            raise ValueError("incorrect guarded fallback")
    elif row["path"]=="ppd":
        delta=row["usage"]["prompt_tokens"]-row["local"]
        if (not probed or g["P_in"] or closed or not 0<delta<=cap or plans[0]["route"]!="local"
                or plans[0]["limit"]!=cap or plans[0]["delta"]!=delta):
            raise ValueError("oversized bypass")
    else:raise ValueError("unexpected third-turn route")
    return cap,busy

def keep_partial(directory):
    import uuid
    if not directory.exists() and not directory.is_symlink():return
    if directory.is_symlink() or not directory.is_dir() or (directory/"done").exists():raise ValueError("unsafe attempt path")
    if any(x.is_symlink() or not x.is_file() or x.name not in
           ("settings.json","cycle.json","hints.jsonl","requests.jsonl") for x in directory.iterdir()):
        raise ValueError("unknown partial data")
    directory.rename(directory.with_name(directory.name+".partial-"+uuid.uuid4().hex))

def unique_salt(salts,salt):
    if not isinstance(salt,str) or not salt or salt in salts:raise ValueError("missing or reused salt")
    salts.add(salt)

def compare(d,n):
    from trace_parts import events,index
    groups,_=index(events(d))
    checks=[]
    salts=set()
    for tag,size in labels(n):
        data=[]
        for role in ("control","guard"):
            name=label(role,tag,n)
            folder=d/name
            if not (folder/"done").is_file():raise ValueError(name)
            value=json.loads((folder/"cycle.json").read_bytes())
            cfg=value["settings"]
            unique_salt(salts,cfg["salt"])
            if (not cfg["first"] or cfg["stage"]!="B5" or cfg["archive"]!="async" or cfg.get("code_size",1770)!=size
                or cfg.get("guard",False)!=(role=="guard") or cfg["n"]!=n):
                raise ValueError(("wrong configuration",name))
            rows=sorted(value["rows"],key=lambda r:(r["i"],r["turn"]))
            if ([(r["i"],r["turn"])for r in rows]!=[(i,t) for i in range(n) for t in range(3)]
                or not all(r["ok"] and r["verified"] and r["key"]==cfg["salt"]+"-"+str(r["i"]) for r in rows)):
                raise ValueError("missing verified request")
            budget=[]
            busy=0
            for r in rows:
                g=groups[r["tid"]]
                if g["store_failed"] or g["load_invalid"] or g["transfer_error"]:raise ValueError("bad transfer")
                b=g["ppd_budget"]
                if role=="control" or r["turn"]!=2:
                    if b:raise ValueError("guard leaked into control")
                    continue
                cap,occupied=validate_guard(r,g)
                budget.append(cap)
                busy+=occupied
            if role=="guard" and len(budget)!=n:raise ValueError("missing guarded candidate")
            end=[r for r in rows if r["turn"]==2]
            data.append((name,cfg["salt"],rows,dict(name=name,local=sum(r["path"]=="ppd" for r in end),
                busy=busy,denied=budget.count(0),eligible=budget.count(1024),ttft=[r["ttft_s"]for r in end],
                wake_tpot=[r["tpot_ms"] for r in rows if r["turn"]==1],third_tpot=[r["tpot_ms"]for r in end])))
        a,b=data
        if a[1]==b[1] or any(x["input_hash"]!=y["input_hash"] or x["usage"]["prompt_tokens"]!=y["usage"]["prompt_tokens"]
                for x,y in zip(a[2],b[2])):raise ValueError("unpaired or reused cache salt")
        checks.append(dict(control=a[3],guard=b[3],size=size,pairs=len(a[2]),same=sum(x["ids"]==y["ids"]for x,y in zip(a[2],b[2]))))
    return checks

async def run(d,n):
    import os
    if os.getenv("BENCH_ARCHIVE")!="async" or os.getenv("BENCH_FIRST")!="1":raise ValueError("expected first async client")
    import fcntl
    with (d/"guard_probe.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return await locked(d,n)

async def locked(d,n):
    import cycle
    for tag,size in labels(n):
        for role in (("guard","control") if tag=="b" else ("control","guard")):
            name=label(role,tag,n)
            if not (d/name/"done").exists():
                keep_partial(d/name)
                await cycle.run(d,"B5",n,name,guard=role=="guard",size=size)
    pairs=compare(d,n)
    (d/f"ppd_compare_c{n}.json").write_text(json.dumps(pairs,indent=1,allow_nan=False))
    for p in pairs:print("guard pairs",p["pairs"],p["same"],p["control"]["local"],p["guard"]["local"],p["guard"]["busy"])

if __name__=="__main__":
    import asyncio
    asyncio.run(run(Path(sys.argv[1]),int(sys.argv[2])))
