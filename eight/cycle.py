import asyncio
import json
import sys
import os
import uuid
import time
import re
import hashlib
from collections import Counter
from pathlib import Path
import aiohttp
from verify_server import build_long_code_context
from run_live_agent_bench import make_code_block
from trace_parts import events,index
from audit import pct

def stimuli(i,changed=False,size=1770):
    target=f"X-HGU-{1501+i}"
    base=build_long_code_context(17000,target)
    wake="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
    seed=base
    if changed:
        target=f"X-HGU-{9501+i}"
        base="This session has compacted its working history.\n"+build_long_code_context(9500,target)
    return [(seed+"Which pd_ratio is configured? Reply only with the ratio.","4P4D"),
        (base+wake,target),(base+make_code_block(7000+i,size)+wake,target)]

def recipe(stage,turn,first=False):
    if stage in ("B0","dual"):return None,None
    base="first" if first else "delta"
    if not turn:return base,"seed" if stage=="B1" else "save"
    if turn==1:return base,"evict" if stage=="B1" else "restore"
    if stage in ("B3","B4","B5"):return ("first" if first else "suffix"),"active" if stage!="B3" else None
    return ("first" if first else "both"),None

def summarize(rows,wall):
    good=[r for r in rows if r["ttft_s"]<2.0 and r["tpot_ms"]<50]
    return dict(n=len(rows),answers=sum(r["ok"] for r in rows),verified=sum(r.get("verified",False) for r in rows),
        ok=len(good),wall=wall,good_tps=sum(len(r["ids"]) for r in good)/wall,
        total_tps=sum(len(r["ids"]) for r in rows)/wall,good_rps=len(good)/wall,
        ttft50=pct([r["ttft_s"] for r in rows],50),ttft95=pct([r["ttft_s"] for r in rows],95),
        ttft99=pct([r["ttft_s"] for r in rows],99),tpot99=pct([r["tpot_ms"] for r in rows],99),
        paths=dict(Counter(r.get("path","direct") for r in rows)),restored=sum(r.get("restored",0) for r in rows),
        stored=sum(r.get("stored",0) for r in rows),removed=sum(r.get("removed",0) for r in rows),
        protected=sum(r.get("protected",0) for r in rows),prefetch=sum(r.get("prefetch",0) for r in rows),
        pack=sum(r.get("pack",0) for r in rows),cost=sum(r.get("cost",0) for r in rows))

async def run(folder,stage,n,label,compact=False,*,guard=False,size=1770):
    if stage not in ("B0","dual","B1","B2","B3","B4","B5"):raise ValueError(stage)
    out=folder/label
    out.mkdir()
    salt=uuid.uuid4().hex
    first_mode=os.getenv("BENCH_FIRST")=="1"
    cfg=dict(stage=stage,n=n,salt=salt,ttl=15,hot=2,cold=21,notice=2,archive=os.getenv('BENCH_ARCHIVE','default'),first=first_mode)
    if guard or size!=1770:
        if compact or not first_mode or stage!="B5" or size not in (320,1770):raise ValueError("guard comparison setup")
        cfg.update(guard=guard,code_size=size)
    changes=set()
    if compact:
        if stage not in ("B3","B4","B5") or n!=64 or not first_mode:raise ValueError("compact wake setup")
        changes={i for i in range(n) if i%4==(i//8)%4}
        cfg["changed"]=sorted(changes)
    (out/"settings.json").write_text(json.dumps(cfg))
    tasks=[stimuli(i,i in changes,size) for i in range(n)]
    use_pd=stage not in ("B0","dual")
    bank=None
    if stage in ("B4","B5"):
        bank=Path((folder/"feedback").read_text().strip()).resolve()
        if bank.parent!=Path("/dev/shm") or not bank.name.startswith("bwhfb.") or bank.stat().st_mode&0o077:raise ValueError("invalid feedback directory")
    async with aiohttp.ClientSession(read_bufsize=4<<20,connector=aiohttp.TCPConnector(force_close=True),timeout=aiohttp.ClientTimeout(total=320)) as client:
        async def request(i,turn):
            key=f"{salt}-{i}"
            variant,policy=recipe(stage,turn,first_mode)
            headers={"X-Session":key,"X-Turn":str(turn),"X-BW-Stage":stage,"X-BW-Cycle":"1","X-BW-Archive":os.getenv("BENCH_ARCHIVE","default")}
            if turn==2 and guard:headers["X-BW-Guard-PPD"]="1"
            if turn==1 and i in changes:headers["X-BW-Reset"]="1"
            if variant:headers["X-BW-Variant"]=variant
            if policy:headers["X-BW-Policy"]=policy
            text,answer=tasks[i][turn]
            body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=32,stream=True,return_token_ids=True,logprobs=True,
                chat_template_kwargs=dict(enable_thinking=False),cache_salt=key,stream_options=dict(include_usage=True),
                messages=[dict(role="user",content=text)])
            port=8102 if use_pd else 8100+(i%2 if stage=="dual" else 0)
            start=time.monotonic()
            first=None
            response=[]
            arrivals=[]
            ids=[]
            logp=[]
            usage=None
            done=False
            async with client.post(f"http://127.0.0.1:{port}/v1/chat/completions",json=body,headers=headers) as res:
                if res.status!=200:raise RuntimeError((res.status,(await res.text())[:180]))
                snapshot=res.headers.get("X-BW-Snapshot")
                async for buf in res.content:
                    if not buf.startswith(b"data: "):continue
                    if buf.strip()==b"data: [DONE]":
                        done=True
                        break
                    data=json.loads(buf[6:])
                    if data.get("error"):raise RuntimeError(data["error"])
                    if data.get("usage"):usage=data["usage"]
                    for c in data.get("choices",[]):
                        t=(c.get("delta") or {}).get("content")
                        if t:
                            now=time.monotonic()
                            first=first or now
                            arrivals.append(now-start)
                            response.append(t)
                        ids.extend(c.get("token_ids") or [])
                        logp.extend(x["logprob"] for x in (c.get("logprobs") or {}).get("content",[]))
            end=time.monotonic()
            if not done or not first or not usage or not ids or len(ids)!=usage["completion_tokens"] or len(logp)!=len(ids):raise ValueError("incomplete stream")
            r=dict(i=i,turn=turn,key=key,stage=stage,snapshot=snapshot,policy=policy,variant=variant,
                cold=(i//4)%2==1,begin=start,end=end,usage=usage,ttft_s=first-start,tpot_ms=1000*(end-first)/max(1,len(ids)-1),
                visible=arrivals,first_gap_ms=1000*(arrivals[1]-arrivals[0]) if len(arrivals)>1 else None,
                peak_gap_ms=max((1000*(b-a) for a,b in zip(arrivals,arrivals[1:])),default=None),
                input_hash=hashlib.sha256(text.encode()).hexdigest(),ids=ids,logp=logp,text="".join(response),ok=answer in "".join(response))
            with (out/"requests.jsonl").open("a") as f:print(json.dumps(r),file=f)
            return r
        async def session(i):
            seed=await request(i,0)
            if seed["cold"]:
                await asyncio.sleep(19)
                if bank:
                    tid=seed["snapshot"]
                    if not tid or not re.fullmatch("a[0-9a-f]{32}",tid):raise ValueError("bad snapshot")
                    (bank/f"hint-{tid}").touch(mode=0o600,exist_ok=False)
                    with (out/"hints.jsonl").open("a") as f:print(json.dumps(dict(tid=tid,i=i,stamp=time.monotonic())),file=f)
            await asyncio.sleep(2)
            await request(i,1)
            await request(i,2)
        print("cycle",stage,n,flush=True)
        await asyncio.gather(*(session(i) for i in range(n)))
    if compact:
        from idle import await_retirement
        rows=[json.loads(x) for x in (out/"requests.jsonl").read_text().splitlines()]
        await await_retirement(out,[r["snapshot"] for r in rows if not r["turn"]])
    await asyncio.sleep(.6)
    verify(folder,label)

def verify(folder,label):
    out=folder/label
    cfg=json.loads((out/"settings.json").read_text())
    stage=cfg["stage"]
    rows=[json.loads(x) for x in (out/"requests.jsonl").read_text().splitlines()]
    expected={(i,t) for i in range(cfg["n"]) for t in range(3)}
    if len(rows)!=len(expected) or {(r["i"],r["turn"]) for r in rows}!=expected:raise ValueError("missing session")
    wall=max(r["end"] for r in rows)-min(r["begin"] for r in rows)
    if stage in ("B0","dual"):
        for r in rows:r["verified"]=True
    else:
        groups,routes=index(events(folder))
        for r in rows:
            turn=r["turn"]
            route=routes[r["key"],turn]
            tid=route["tid"]
            g=groups[tid]
            hit=g["D_hit"][-1]
            allocated=g["D_alloc"][0]
            transfer=g["hetero"]
            removed=sum(e["removed"] for e in g["tier_evict"])
            origin=routes[r["key"],0]["tid"]
            rank=r["i"]%4
            stored=g["store_put"]
            restored=g["store_get"]
            holder=any(e["held"] for e in g["tier_active"])
            r.update(tid=tid,path=route["path"],local=hit["local"],external=allocated["external"],
                removed=removed,protected=int(holder),bridge=len(transfer),p=len(g["P_alloc"]),
                stored=sum(e["bytes"] for e in stored),restored=sum(e["bytes"] for e in restored),
                prefetch=len(g["prefetch_hit"]),pack=sum(e.get("packets",0) for e in stored+restored),
                cost=len(g["tier_cost"]),rank=rank,events={k:g[k] for k in ("tier_evict","tier_active","tier_cost","prefetch_hit","store_put","store_get","tier_prefetch","hetero","keep","store_lane","store_failed","D_alloc","P_alloc","P_out","tier_gc")})
            n=r["usage"]["prompt_tokens"]
            front=r["path"]=="first"
            ok=((r["variant"],r["policy"])==recipe(stage,turn,cfg.get("first",False))
                and hit["n"]==n+int(front) and r["external"]+r["local"]<hit["n"]
                and all(e["dp_rank"]==rank for e in transfer)
                and all(e["rank"]==rank for e in stored+restored))
            if front:
                ok=ok and r["variant"]=="first" and r["local"]+r["external"]==n and len(g["release"])==1 and not g["release"][0]["expired"]
                ok=ok and all(ev["whole"] and ev["n"]==n for ev in transfer)
                if not turn:
                    ok=ok and len(g["tier_seed"])==1 and g["tier_seed"][0]["n"]==n//1056*1056 and not g["tier_no_snapshot"]
                    ok=ok and all(ev["n"]==n//1056*1056 for ev in stored)
            if r["path"] in ("pd","first"):
                ok=ok and r["p"]>0 and (bool(transfer)==bool(r["external"]))
                if r["external"]:
                    ok=ok and transfer[0]["external"]==r["external"] and len(g["release"])==1 and not g["release"][0]["expired"]
            elif r["path"]=="ppd":
                ok=ok and r["local"]>0 and not (r["external"] or transfer or r["p"] or restored)
            elif r["path"]=="store":
                source=groups[origin]["store_put"]
                ok=ok and removed>0 and r["external"]>0 and not (r["p"] or transfer or r["local"]) and len(source)==len(restored)==1
                ok=ok and restored[0]["origin"]==origin and restored[0]["bytes"]==source[0]["bytes"] and restored[0]["n"]==source[0]["n"]
            else:ok=False
            if turn==0:ok=ok and front==cfg.get("first",False) and bool(r["external"]) and bool(stored)==(stage!="B1")
            elif turn==1:
                if cfg.get("changed"):
                    retired=g["tier_gc"]
                    r["events"]["tier_miss"]=g["tier_miss"]
                    src=groups[origin]["store_put"]
                    ok=ok and len(retired)==len(src)==1 and retired[0]["origin"]==origin and not retired[0]["remaining"]
                    ok=ok and retired[0]["bytes"]==src[0]["bytes"] and retired[0]["count"]==src[0]["objects"]
                if r["i"] in cfg.get("changed",()):
                    ok=ok and len(g["tier_miss"])==1 and not restored and not g["prefetch_hit"] and r["p"]>0
                elif stage=="B1":ok=ok and removed>0 and r["p"]>0 and not restored
                elif stage in ("B2","B3"):ok=ok and r["path"]=="store"
                elif holder:ok=ok and (r["path"]=="ppd" or (front and g["probe_closed"] and g["wake_plan"][-1]["route"]=="first"))
                else:ok=ok and (r["path"]=="store" or any(not e["restore"] for e in g["tier_cost"]))
            elif cfg.get("guard"):
                from guard_probe import validate_guard
                validate_guard(r,g)
            elif stage in ("B3","B4","B5") and not front:
                limit=route.get("limit")
                enough=bool(r["local"] and 4*r["local"]>=3*hit["n"])
                decline=limit is not None and 0<=limit<1536 and not (enough and hit["n"]-r["local"]<=limit)
                r["admission_limit"]=limit
                r["pressure_fallback"]=bool(decline and r["path"]=="pd")
                ok=ok and (r["path"]=="ppd" or (r["pressure_fallback"] and r["local"]>0 and r["external"]>0 and route.get("feedback")))
            r["verified"]=bool(ok)
    metrics={}
    for name,group in (("all",rows),("save",[r for r in rows if r["turn"]==0]),
            ("resume",[r for r in rows if r["turn"]==1]),("next",[r for r in rows if r["turn"]==2]),
            ("hot",[r for r in rows if r["turn"]==1 and not r["cold"]]),("cold",[r for r in rows if r["turn"]==1 and r["cold"]])):
        if group:metrics[name]=summarize(group,wall)
    result=dict(settings=cfg,metrics=metrics,rows=rows)
    (out/("compact.json" if cfg.get("changed") else "cycle.json")).write_text(json.dumps(result,indent=2))
    print(stage,label,metrics["all"],flush=True)
    if not all(r["verified"] and r["ok"] for r in rows):raise RuntimeError("cycle audit failed")
    (out/"done").touch()

if __name__=="__main__":
    if sys.argv[2]=="verify":verify(Path(sys.argv[1]),sys.argv[3])
    else:asyncio.run(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5:]==["compact"]))
