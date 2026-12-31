import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
import aiohttp
from run_live_agent_bench import build_sessions
from trace_parts import events,index,parts
from eight.audit import pct

def prompts(n):
    sequences=build_sessions(n,1,8000,1600,0,42)
    pairs=[]
    for group in sequences:
        document=group[0]["prompt"].split("\n# Task turn 0:")[0]
        if len(document)<9000:raise ValueError("short document")
        prime=document+"\n# Task turn 0: Identify the last handler name. Reply in one line.\n"
        next_request=document+"\n# New tool result\nA replay test now fails on a missing key.\n# Task turn 1: Summarize the latest handler function name, and suggest two concise code changes to handle missing keys safely.\n"
        pairs.append((prime,next_request))
    return pairs

async def request(client,key,salt,turn,variant,text,idx):
    headers={"X-Session":key,"X-Turn":str(turn),"X-BW-Variant":variant,"X-BW-Policy":"active"}
    data=dict(model="Qwen4-35B-A3B",temperature=0,messages=[dict(role="user",content=text)],stream=True,
        stream_options=dict(include_usage=True),return_token_ids=True,max_tokens=64 if turn else 12,
        cache_salt=salt,chat_template_kwargs=dict(enable_thinking=False))
    start=time.monotonic()
    stamps=[]
    ids=[]
    counts=[]
    finish=[]
    done=0
    text_parts=[]
    hashes=[]
    async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=data,headers=headers) as resp:
        resp.raise_for_status()
        async for line in resp.content:
            if not line.startswith(b"data: "):continue
            if line.strip()==b"data: [DONE]":
                done+=1
                continue
            item=json.loads(line[6:])
            if done or item.get("error"):raise RuntimeError("incomplete or out-of-order stream")
            if item.get("usage"):counts.append(item["usage"])
            if item.get("prompt_token_ids"):hashes.append(hashlib.sha256(json.dumps(item["prompt_token_ids"]).encode()).hexdigest())
            for c in item["choices"]:
                if c.get("finish_reason"):finish.append(c["finish_reason"])
                ids.extend(c.get("token_ids") or [])
                chunk=(c.get("delta") or {}).get("content")
                if chunk:
                    stamps.append(time.monotonic())
                    text_parts.append(chunk)
    stop=time.monotonic()
    if not (done==1 and len(counts)==len(finish)==1 and stamps and len(set(hashes))==1 and len(ids)==counts[0]["completion_tokens"] and len(ids)>1):
        raise ValueError(("incomplete",done,len(counts),len(ids),len(finish),len(stamps),len(hashes)))
    return dict(sid=key,idx=idx,turn=turn,variant=variant,usage=counts[0],token_ids=ids,prompt=hashes[0],
        input_hash=hashlib.sha256(text.encode()).hexdigest(),reply_hash=hashlib.sha256("".join(text_parts).encode()).hexdigest(),
        start=start,stop=stop,ttft_s=stamps[0]-start,tpot_ms=(stop-stamps[0])*1000/(len(ids)-1),
        peak_gap_ms=max((1000*(b-a) for a,b in zip(stamps,stamps[1:])),default=0),finish=finish[0])

def summarize(grouped,routes,records,n):
    accepted={}
    for r in records:
        e=routes[r["sid"],r["turn"]]
        x=parts(e,grouped[e["tid"]])
        if x["d_tail"]+x["d_local"]+x["d_external"]!=r["usage"]["prompt_tokens"]:raise ValueError("token accounting")
        if r["turn"] and r["variant"]=="delta" and x["path"]=="ppd":
            if (x["p_local"] is not None or x["ranks"] or not x["d_local"] or x["d_external"] or not x["feedback"]
                or x["feedback"][:3]!=[x["d_local"],r["usage"]["prompt_tokens"],0]):raise ValueError("invalid local decision")
        if r["turn"] and r["variant"]=="admit" and x["path"]!="pd":raise ValueError("wrong control")
        r["route"]={k:x[k] for k in ("tid","path","p_before","p_queue","p_service","d_local","d_external","d_tail","feedback","ranks","d_residual","ipc")}
        accepted[r["idx"],r["turn"]]=r
    if len(records)!=len(accepted) or len(accepted)!=5*n:raise ValueError("not all rounds present")
    pairs=[]
    for i in range(n):
        for j,k in [(1,2),(4,3)]:
            p,b=accepted[i,j],accepted[i,k]
            if p["variant"]=="delta":p,b=b,p
            if not (p["variant"]=="admit" and b["variant"]=="delta" and p["prompt"]==b["prompt"] and p["input_hash"]==b["input_hash"]):
                raise ValueError("unpaired")
            pairs.append(dict(idx=i,order="pb" if p["turn"]<b["turn"] else "bp",
                same_text=p["reply_hash"]==b["reply_hash"],same_ids=p["token_ids"]==b["token_ids"],
                equivalent=p["route"]["d_local"]==b["route"]["d_local"] and p["route"]["d_tail"]==b["route"]["d_tail"],
                delta_ms=(b["ttft_s"]-p["ttft_s"])*1000))
    def summary(v):
        group=[r for r in records if r["turn"] and r["variant"]==v]
        return dict(n=len(group),local=sum(r["route"]["path"]=="ppd" for r in group),
            external=sum(r["route"]["d_external"] for r in group),min_local=min(r["route"]["d_local"] for r in group),
            mean_tail=sum(r["route"]["d_tail"] for r in group)/len(group),ttft50=pct([r["ttft_s"] for r in group],50),
            ttft95=pct([r["ttft_s"] for r in group],95),tpot99=pct([r["tpot_ms"] for r in group],99),
            p99_gap=pct([r["peak_gap_ms"] for r in group],99),
            ok=sum(r["ttft_s"]<2 and r["tpot_ms"]<50 for r in group))
    a,b=summary("admit"),summary("delta")
    return dict(c=n,control=a,probe=b,p95_drop=(1-b["ttft95"]/a["ttft95"])*100,paired=len(pairs),
        same=sum(x["same_text"] and x["same_ids"] for x in pairs),equivalent=sum(x["equivalent"] for x in pairs),
        delta_ms_p50=pct([x["delta_ms"] for x in pairs],50),pairs=pairs)

async def run(d,stem,counts):
    out=d/stem
    out.mkdir()
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),read_bufsize=1<<19) as client:
        for pos,n in enumerate(counts):
            salt=uuid.uuid4().hex
            rows=prompts(n)
            result=[]
            sequence=["admit","admit","delta","delta","admit"] if pos%2==0 else ["admit","delta","admit","admit","delta"]
            for turn,variant in enumerate(sequence):
                group=await asyncio.gather(*(request(client,f"{salt}-{i}",salt,turn,variant,s[bool(turn)],i) for i,s in enumerate(rows)))
                result.extend(group)
                print(n,turn,variant,len(group),round(min(x["ttft_s"] for x in group),3),round(max(x["ttft_s"] for x in group),3),flush=True)
                (out/f"rep{pos}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            grouped,routes=index(events(d))
            info=summarize(grouped,routes,result,n)
            (out/f"rep{pos}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            print("verified",pos,n,info["probe"],info["control"],round(info["p95_drop"],2),flush=True)
            results.append(info)
            (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    (out/"complete").touch()

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:]))))
