import asyncio
from hashlib import sha256
import json
import sys
import time
import uuid
from pathlib import Path

def check(ok,*reason):
    if not ok:raise ValueError(reason)

def layout(n):
    check(type(n) is int and n in (1,4),"rank set")
    return [(i,s) for i in range(n) for s in (("B1","B5") if i%2==0 else ("B5","B1"))]

def record(path,row):
    with path.open("a") as out:print(json.dumps(row,allow_nan=False),file=out)

async def fill(client,idx):
    from cross_probe import prompt
    text,_=prompt(193000,20+idx)
    salt=uuid.uuid4().hex
    body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=1,ignore_eos=True,cache_salt=salt,
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
    start=time.monotonic()
    async with client.post("http://127.0.0.1:8100/v1/chat/completions",json=body) as resp:
        resp.raise_for_status()
        answer=await resp.json()
    usage=answer["usage"]
    check(usage["completion_tokens"]==1 and usage["prompt_tokens"]>=50000,"pressure request")
    return dict(stage="fill",salt=salt,sha=sha256(text.encode()).hexdigest(),begin=start,end=time.monotonic(),usage=usage)

async def call(client,key,stage,i,t,archive):
    from cross_probe import observe,prompt
    text,target=prompt(35000,i)
    if t:text+="\nConfirm again. Which canary_header_value is in config/production_token.yaml? Reply only with the value."
    policy=(("seed","evict",None) if stage=="B1" else ("save","restore",None))[t]
    run=stage if t<2 else "B1"
    opts={"X-Session":key,"X-Turn":str(t),"X-BW-Variant":"first","X-BW-Stage":run,"X-BW-Trajectory":"1","X-BW-Archive":archive}
    if policy:opts["X-BW-Policy"]=policy
    v=await observe(client,key,text,target,run,t,policy,archive,opts)
    v.update(owner=stage,rank=i,target=target)
    return v

async def run(d,cold,n):
    import aiohttp
    from cross_probe import settled
    from idle import await_retirement
    from workload import verified
    check(verified(d)["profile"]=="balance","expected native D")
    manifest=json.loads((d/"manifest.json").read_bytes())["env"]
    check(manifest["BW_FRONTIER_TRACK"]=="1" and manifest["BW_TTL"]=="15","invalid frontier profile")
    check((d/"8100.extra").read_text().splitlines()==["--kv-cache-memory-bytes","1610612736"],"P budget")
    order=layout(n)
    archive="async-check" if n==1 else "async"
    path=d/(("cold" if cold else "warm")+str(n)+".jsonl")
    path.touch(exist_ok=False)
    keys={p:uuid.uuid4().hex+"-"+str(p[0]) for p in order}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=210),connector=aiohttp.TCPConnector(force_close=True)) as client:
        async def visit(p,t):
            i,s=p
            v=await call(client,keys[p],s,i,t,archive)
            record(path,v)
            check(v["match"],"canary",i,s,t)
            print("rank",i,s,t,v["usage"]["prompt_tokens"],round(v["ttft_ms"],1),flush=True)
            return v
        saves=[]
        for p in order:
            a=await visit(p,0)
            if p[1]=="B5":saves.append(a)
        await settled(d,saves)
        await asyncio.sleep(16.)
        if cold:
            for k in range(4):
                v=await fill(client,k)
                record(path,v)
                print("pressure",k,v["usage"]["prompt_tokens"],round(v["end"]-v["begin"],2),flush=True)
        for p in order:await visit(p,1)
        await await_retirement(path,[a["origin"] for a in saves])
        for p in order:
            if p[1]=="B5":await visit(p,2)
    await asyncio.sleep(.5)
    summary=audit(d,cold,n)
    with path.with_suffix(".audit.json").open("x") as out:json.dump(summary,out,indent=1,allow_nan=False)
    print(summary,flush=True)

def audit(d,cold,n):
    from trace_parts import events,index
    file=d/(("cold" if cold else "warm")+str(n)+".jsonl")
    obs=[json.loads(x) for x in file.read_text().splitlines()]
    records=[x for x in obs if x["stage"]!="fill"]
    fill=[x for x in obs if x["stage"]=="fill"]
    order=layout(n)
    want=[(i,s,t) for t in range(3) for i,s in order if t<2 or s=="B5"]
    check([(x["rank"],x["owner"],x["turn"]) for x in records]==want,"call order")
    check(len(fill)==4*int(cold) and all(a["usage"]["prompt_tokens"]>=50000 for a in fill),"fill coverage")
    check(all(a["end"]<=b["begin"] for a,b in zip(obs,obs[1:])),"overlapping visits")
    end=records[2*n-1]["end"]
    start=records[2*n]["begin"]
    check(start-end>15 and all(end<a["begin"]<a["end"]<start for a in fill),"sleep/pressure ordering")
    keys={a["key"] for a in records}
    check(len(keys)==2*n and len(keys.union(a["salt"] for a in fill))==2*n+len(fill),"cache salts")
    g,r=index(events(d))
    pairs=[]
    by_call={}
    for a in records:
        i,s,t=a["rank"],a["owner"],a["turn"]
        key=a["key"]
        check(a["answer"].strip()==a["target"]=="X-HGU-"+str(1380+i) and a["ids"] and a["match"],"canary",key,t)
        ev=r[key,t]
        path=ev["path"]
        x=g[ev["tid"]]
        check(not any(x[k] for k in ("p_frontier_error","load_invalid","transfer_error","store_failed","tier_miss")),"failed operation")
        check(x["D_rank_batch"] and x["D_rank_batch"][0]["rank"]==i,"wrong DP owner")
        check(ev["variant"]=="first" and ev["session"]==key and a["mode"]==("async-check" if n==1 else "async"),"profile drift")
        check(len(x["store_get"])==int(path=="store") and len(x["P_in"])==int(path=="first"),"dispatch")
        if path=="first":
            check(x["P_hit"] and len(x["release"])==1 and not x["release"][0]["expired"],"P checkout")
        if not t:
            check(path=="first" and x["P_hit"][-1]["local"]==0,"reused seed")
            check(len(x["store_put"])==int(s=="B5"),"archive")
        by_call[i,s,t]=(a,ev,x)
    for i in range(n):
        z0,o0,g0=by_call[i,"B5",0]
        z1,o1,g1=by_call[i,"B5",1]
        z2,o2,g2=by_call[i,"B5",2]
        a0,b0,f0=by_call[i,"B1",0]
        a1,b1,f1=by_call[i,"B1",1]
        check(z0["key"]==z1["key"]==z2["key"] and a0["key"]==a1["key"]!=z1["key"],"unpaired key")
        check(z0["sha"]==a0["sha"] and z1["sha"]==z2["sha"]==a1["sha"] and z0["sha"]!=z1["sha"],"prompt mismatch")
        check(z1["usage"]["prompt_tokens"]==a1["usage"]["prompt_tokens"]==z2["usage"]["prompt_tokens"],"token mismatch")
        check(b1["path"]==o2["path"]=="first" and f1["tier_evict"][0]["removed"]>0,"control path")
        check(o0["tid"]==z0["origin"] and g0["tier_commit"][0]["success"] and g0["tier_commit"][0]["current"],"save failed")
        put,=g0["store_put"]
        gc,=g1["tier_gc"]
        keep,=[e for e in g0["keep"] if e["role"]=="P"]
        cost,=g1["tier_cost"]
        check(gc["origin"]==o0["tid"] and gc["remaining"]==0 and gc["bytes"]==put["bytes"]>0,"reclamation")
        delta=z1["usage"]["prompt_tokens"]-put["n"]
        check(cost["extra"]==cost["delta"]==delta and cost["n"]==put["n"] and 0<delta<=1024,"suffix")
        loss=g0["p_frontier_lost"]
        check(len(loss)<=1 and all(v["reason"]=="eviction" and v["boundary"]==keep["boundary"] and v["stamp"]<o1["begin"] for v in loss),"invalid eviction")
        check(cost["p_frontier"]==(0 if loss else keep["boundary"]) and cost["predicted_warm"]==bool(cost["p_frontier"]),"residency evidence")
        check(cost["p_tokens"]==z1["usage"]["prompt_tokens"]-cost["p_frontier"],"frontier length")
        read=g1["store_get"]
        if read:
            get,=read
            check(get["origin"]==o0["tid"] and get["bytes"]==put["bytes"] and get["n"]==put["n"] and get["verified"]==(n==1)
                and get["packets"] and cost["restore"] and g1["tier_evict"][0]["removed"]>0,"restored source")
        pcheck=(g1 if g1["P_hit"] else g2)["P_hit"][-1]["local"]
        p1=f1["P_hit"][-1]["local"]
        pairs.append(dict(rank=i,seed=o0["tid"],baseline=b1["tid"],wake=o1["tid"],post=o2["tid"],path=o1["path"],
            bw_delta=delta,saved=put["bytes"],loaded=read[0]["bytes"] if read else 0,predicted=cost["p_frontier"],
            evicted=bool(loss),control_hit=p1,p_hit=pcheck,confirmed_cold=bool(loss and pcheck==p1==0),
            confirmed_warm=bool(not loss and pcheck>=keep["boundary"]>0 and p1>0),equal=z1["ids"]==a1["ids"],
            b1_ms=a1["ttft_ms"],b5_ms=z1["ttft_ms"],wins=a1["ttft_ms"]>z1["ttft_ms"]))
    return dict(cold=cold,requested_ranks=n,fill_tokens=sum(x["usage"]["prompt_tokens"] for x in fill),pairs=pairs)

if __name__=="__main__":
    d,condition,count=sys.argv[1:]
    check(condition in ("cold","warm"),"expected cold or warm")
    asyncio.run(run(Path(d),condition=="cold",int(count)))
