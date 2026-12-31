import asyncio
from hashlib import blake2b,sha256
import json
from pathlib import Path
from statistics import median
import sys
from uuid import uuid4

SIZES=(4760,4800,4880,5010,5072,5110)

def question(role,n):
    from cross_probe import prompt
    text,target=prompt(68000 if role=="cold" else 35000,int(role!="cold"))
    raw=" Return just the raw value. Do not add quotes, backticks, Markdown or punctuation."
    text+=raw
    if role=="warm":
        text+="\nMore logs follow.\n"+" pass"*n+"\nWhich canary_header_value is in config/production_token.yaml? Reply only with the value."+raw
    return text,target

def trial(key):
    return blake2b(key.encode(),digest_size=12).hexdigest()

async def collect(folder,client,n):
    from cross_probe import observe
    from priority_probe import has_alloc
    stamp=uuid4().hex
    async def request(role):
        key=stamp+("-0" if role=="cold" else "-1")
        turn=int(role=="warm")
        text,target=question(role,n)
        h={"X-Session":key,"X-Turn":str(turn),"X-BW-Variant":"first","X-BW-Prefill":"interleave",
            "X-BW-Trial":"1","X-BW-Trajectory":"1","X-BW-Policy":"active","X-BW-Stage":"B4"}
        value=await observe(client,key,text,target,"B4",turn,role,"interleave",h)
        value["expected"]=target
        return value
    seed=await request("seed")
    with (folder/"8100.log").open("rb") as f:
        f.seek(0,2)
        job=asyncio.create_task(request("cold"))
        try:
            deadline=asyncio.get_running_loop().time()+20
            partial=b""
            while not job.done():
                if asyncio.get_running_loop().time()>deadline:raise TimeoutError("cold admission")
                *lines,partial=(partial+f.read()).split(b"\n")
                if has_alloc(lines,trial(stamp+"-0")):break
                await asyncio.sleep(.02)
            if job.done():raise ValueError("no overlap")
            await asyncio.sleep(.2)
            warm=await request("warm")
        finally:cold=await job
    return [seed,cold,warm]

def require(x,why):
    if not x:raise ValueError(why)

def assess(folder,d):
    from trace_parts import events,index
    from guard_probe import validate_guard
    data=[json.loads(x) for x in (d/"raw.jsonl").read_text().splitlines()]
    require(len(data)==len(SIZES),"trial count")
    flags=json.loads((folder/"manifest.json").read_bytes())["env"]
    extra=flags.get("BW_TAIL_YIELD")=="1"
    groups,routes=index(events(folder))
    used=set()
    rows=[]
    for n,items in zip(SIZES,data,strict=True):
        seed,cold,warm=items
        require(seed["key"]==warm["key"]!=cold["key"] and seed["key"][:-1]==cold["key"][:-1],"session split")
        for role,row in zip(("seed","cold","warm"),items,strict=True):
            key=row["key"],row["turn"]
            require(key not in used and row["turn"]==int(role=="warm"),"stale observation")
            used.add(key)
            route=routes[key]
            group=groups[route["tid"]]
            text,target=question(role,n)
            require(row["answer"].strip()==target and row["sha"]==sha256(text.encode()).hexdigest()
                and row["match"] and row["usage"]["completion_tokens"]==len(row["ids"]),"output or input mismatch")
            require(route["path"]=="first" and route["variant"]=="first" and route["growing"]==(role=="warm")
                and len(group["release"])==1 and not group["release"][0]["expired"],"handoff")
            entry,=group["P_in"]
            require(entry["trial"]==trial(key[0]) and entry["priority"]==(-1 if role=="warm" else 0),"wrong priority")
            row.update(tid=route["tid"],entered=entry["stamp"],start=group["P_alloc"][0]["stamp"],
                hit=group["P_hit"][-1]["local"],stop=group["P_out"][0]["stamp"])
        g=groups[warm["tid"]]
        validate_guard(dict(path="first"),g)
        require(cold["start"]<warm["entered"]<cold["stop"] and not cold["hit"] and not seed["hit"]
            and 0<warm["hit"]<=seed["usage"]["prompt_tokens"],"uncontrolled overlap")
        steps=sorted(g["P_batch"],key=lambda v:v["step"])
        widths=[e["counts"][e["tid"].index(warm["tid"])] for e in steps]
        size=warm["usage"]["prompt_tokens"]
        require(widths==[4224,528,size%528] and sum(widths)+warm["hit"]==size and 528<size%1056<1056,"wrong P checkpoint")
        yields=groups[cold["tid"]]["P_yield"]
        require(all(e["ahead"]==warm["tid"] for e in yields) and len({y["used"]for y in yields})==1
            and [e["consecutive"]for e in yields]==list(range(1,4 if extra else 3)),"missing yield")
        if extra:require(yields[-1]["remaining"]==widths[-1],"wrong protected tail")
        batches=[e["tid"] for e in steps]
        require(all(x==[warm["tid"]] for x in batches[:2]) and set(batches[-1])==
            ({warm["tid"]} if extra else {warm["tid"],cold["tid"]}),"wrong final batch")
        rows.append(dict(n=n,inputs=[x["sha"] for x in items],outputs=[x["ids"] for x in items],
            hit=warm["hit"],widths=widths,last=steps[-1]["counts"],yields=len(yields),
            joint=cold["tid"] in batches[-1],warm_ms=warm["ttft_ms"],cold_ms=cold["ttft_ms"],
            p_ms=(warm["stop"]-warm["start"])*1000,tail_ms=steps[-1]["gpu_ms"]))
    return dict(extra=extra,joint=sum(x["joint"] for x in rows),rows=rows,
        **{k:median(x[k] for x in rows) for k in ("warm_ms","cold_ms","p_ms","tail_ms")})

def compare(left,right):
    require(not left["extra"] and right["extra"] and left["joint"]==len(SIZES) and not right["joint"],"missing treatment")
    require(all(tuple(v["n"]for v in q["rows"])==SIZES for q in (left,right)),"incomplete trials")
    for x,y in zip(left["rows"],right["rows"],strict=True):
        require(all(x[k]==y[k] for k in ("n","inputs","outputs","hit","widths")),"unpaired observations")
    wins=sum(y["warm_ms"]<x["warm_ms"] for x,y in zip(left["rows"],right["rows"],strict=True))
    return dict(n=len(SIZES),faster=wins,eligible=wins>=4 and right["warm_ms"]<left["warm_ms"]
        and right["tail_ms"]<left["tail_ms"] and right["cold_ms"]<=1.1*left["cold_ms"],
        before={k:v for k,v in left.items() if k!="rows"},after={k:v for k,v in right.items() if k!="rows"})

def decision(control,candidate):
    from report import load
    a=load(control/"manifest.json")
    b=load(candidate/"manifest.json")
    require(dict(a["env"],BW_TAIL_YIELD="1")==b["env"] and a["config_sha256"]==b["config_sha256"]
            and a["versions"]==b["versions"],"inconsistent deployment settings")
    permitted={"vllm_patches/prefill_priority.py","vllm_patches/ep_guard.py","vllm_patches/frontier_watch.py",
        "vllm_patches/hetero_plus.py"}
    for path in a["sources"].keys()|b["sources"].keys():
        if path.startswith(("vllm_patches/","scripts/deploy/","control_plane/")) and path not in permitted:
            require(a["sources"].get(path)==b["sources"].get(path),("runtime code mismatch",path))
    require(b["env"].get("BW_EPLB")=="0" and b["env"].get("BW_FRONTIER_TRACK")!="1","additional optimizations")
    cases=[]
    for folder in (control,candidate):
        proof=assess(folder,folder/"tail")
        require(proof==load(folder/"tail/audit.json"),"trial digest")
        cases.append(proof)
    doc=compare(*cases)
    doc.update(control=control.name,candidate=candidate.name,version=sha256(Path(__file__).read_bytes()).hexdigest())
    return doc

def paired(control,candidate):
    doc=decision(control,candidate)
    dest=candidate/"tail/compare.json"
    if dest.exists():require(json.loads(dest.read_bytes())==doc,"changed pilot")
    else:
        with dest.open("x") as f:json.dump(doc,f,indent=1,allow_nan=False)
    print(doc,flush=True)
    require(doc["eligible"],"do not start long replay")

async def main(folder,label):
    import aiohttp
    d=folder/label
    d.mkdir()
    with (d/"raw.jsonl").open("x") as file:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180),connector=aiohttp.TCPConnector(force_close=True)) as c:
            for n in SIZES:
                items=await collect(folder,c,n)
                print(json.dumps(items,allow_nan=False),file=file,flush=True)
                print(n,[round(x["ttft_ms"])for x in items],flush=True)
                for value in items:
                    if value["answer"].strip()!=value["expected"]:raise ValueError(("unexpected answer",value["policy"],value["answer"][:96]))
    await asyncio.sleep(.6)
    result=assess(folder,d)
    with (d/"audit.json").open("x") as out:json.dump(result,out,indent=1,allow_nan=False)
    print({k:v for k,v in result.items() if k!="rows"},flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--pair":paired(Path(sys.argv[2]),Path(sys.argv[3]))
    else:asyncio.run(main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "tail"))
