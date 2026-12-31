import asyncio
import os
import sys
import time
import uuid
import json
from pathlib import Path
from collections import Counter
import aiohttp
from verify_server import build_long_code_context
from audit import pct
from trace_parts import events,index

async def run(root,n,gap,scope):
    target=root/scope
    target.mkdir()
    session=uuid.uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=320)) as client:
        async def one(policy,i,mode):
            key=f"{session}-{mode}-{i}"
            prefix=build_long_code_context(17000,"X-HGU-"+str(1309+i))
            text=prefix+("Which pd_ratio is configured? Reply only with the ratio." if policy=="save" else "Which canary_header_value is in config/production_token.yaml? Reply only with the value.")
            body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=32,stream=True,return_token_ids=True,logprobs=True,
                chat_template_kwargs=dict(enable_thinking=False),cache_salt=key,stream_options=dict(include_usage=True),
                messages=[dict(role="user",content=text)])
            headers={"X-BW-Variant":"delta","X-BW-Policy":policy,"X-Session":key,"X-Turn":str(int(policy!="save"))}
            start=time.monotonic()
            first=None
            answer=[]
            ids=[]
            logp=[]
            usage=None
            done=False
            async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=body,headers=headers) as res:
                if res.status!=200:raise RuntimeError((res.status,(await res.text())[:240]))
                async for buf in res.content:
                    if not buf.startswith(b"data: "):continue
                    if buf.strip()==b"data: [DONE]":
                        done=True
                        break
                    chunk=json.loads(buf[6:])
                    if chunk.get("error"):raise RuntimeError(chunk["error"])
                    if chunk.get("usage"):usage=chunk["usage"]
                    for c in chunk.get("choices",[]):
                        content=(c.get("delta") or {}).get("content")
                        if content:
                            first=first or time.monotonic()
                            answer.append(content)
                        ids.extend(c.get("token_ids") or [])
                        logp.extend(x["logprob"] for x in (c.get("logprobs") or {}).get("content",[]))
            stop=time.monotonic()
            if not done or not usage or first is None or not ids or usage["completion_tokens"]!=len(ids):raise ValueError("incomplete SSE")
            expected="4P4D" if policy=="save" else "X-HGU-"+str(1309+i)
            result=dict(key=key,mode=mode,i=i,policy=policy,ttft_s=first-start,total_s=stop-start,
                tpot_ms=1000*(stop-first)/max(1,len(ids)-1),usage=usage,text="".join(answer),ids=ids,logp=logp,correct=expected in "".join(answer))
            with (target/"requests.jsonl").open("a") as f:print(json.dumps(result),file=f)
            return result
        modes=os.getenv("BW_ORDER","resident restore evict").split()
        if sorted(modes)!=["evict","resident","restore"]:raise ValueError("expected a permutation")
        (target/"order.json").write_text(json.dumps(modes))
        for mode in modes:
            await asyncio.gather(*(one("save",i,mode) for i in range(n)))
            await asyncio.sleep(gap)
            await asyncio.gather(*(one(mode,i,mode) for i in range(n)))
    await asyncio.sleep(.3)
    verify(root,target,n,gap)

def verify(root,target,n,gap):
    rows=[json.loads(x) for x in (target/"requests.jsonl").read_text().splitlines()]
    groups,routes=index(events(root))
    summary={}
    hetero=(root/"bridge").exists()
    stored_ranks=1 if hetero else 4
    for r in rows:
        policy=r["policy"]
        route=routes[r["key"],int(policy!="save")]
        g=groups[route["tid"]]
        r.update(tid=route["tid"],path=route["path"],local=g["D_hit"][0]["local"],
                 external=g["D_alloc"][0]["external"],sends=len(g["IPC"]),p=len(g["P_alloc"]),
                 removed=sum(v["removed"] for v in g["tier_evict"]),
                 stored=len(g["store_put"]),restored=len(g["store_get"]),
                 store_bytes=sum(v["bytes"] for v in g["store_put"]+g["store_get"]))
        r["bridge"]=len(g["hetero"])
        if policy=="restore":
            origin=routes[r["key"],0]["tid"]
            a={(x["rank"],x["n"],x["bytes"]) for x in groups[origin]["store_put"]}
            b={(x["rank"],x["n"],x["bytes"]) for x in g["store_get"] if x["origin"]==origin}
            r["verified"]=len(a)==stored_ranks and a==b and r["bridge"]==0 and r["path"]=="store" and r["p"]==r["sends"]==r["local"]==0 and r["removed"]>0 and r["external"]>0
        elif policy=="save":
            r["verified"]=r["stored"]==stored_ranks and r["external"]>0 and (not hetero or r["bridge"]==1)
        elif policy=="evict":
            r["verified"]=r["p"]>0 and r["removed"]>0 and r["local"]==r["restored"]==0 and r["external"]>0
        else:r["verified"]=r["local"]>0 and r["restored"]==0
    for mode in ("save","resident","restore","evict"):
        part=[r for r in rows if r["policy"]==mode]
        summary[mode]=dict(n=len(part),ttft95=pct([r["ttft_s"] for r in part],95),
            tpot99=pct([r["tpot_ms"] for r in part],99),verified=sum(r["verified"] for r in part),correct=sum(r["correct"] for r in part),
            bytes=sum(r["store_bytes"] for r in part),paths=dict(Counter(r["path"] for r in part)),
            reclaimed=sum(r["removed"] for r in part))
    matching=[{x["policy"]:x for x in rows if x["i"]==i and x["policy"]!="save"} for i in range(n)]
    info=dict(concurrency=n,gap=gap,summary=summary,rows=rows,
        resident_restore=sum(x["resident"]["ids"]==x["restore"]["ids"] for x in matching),
        resident_restore_max_logp=max((abs(u-v) for x in matching if x["resident"]["ids"]==x["restore"]["ids"]
            for u,v in zip(x["resident"]["logp"],x["restore"]["logp"])),default=None),
        same_ids=sum(x["restore"]["ids"]==x["resident"]["ids"]==x["evict"]["ids"] for x in matching))
    (target/"summary.json").write_text(json.dumps(info,indent=2))
    print(json.dumps({k:v for k,v in info.items() if k!="rows"}))
    if hetero:
        for r in rows:
            t=groups[r["tid"]]
            if any(e["rank"]!=r["i"]%4 for e in t["store_get"]+t["store_put"]):raise RuntimeError("store rank mismatch")
    if len(rows)!=n*6 or not all(r["correct"] and r["verified"] for r in rows):
        raise RuntimeError("tier validation failed")

if __name__=="__main__":
    asyncio.run(run(Path(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]))
