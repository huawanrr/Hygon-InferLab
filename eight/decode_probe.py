import asyncio
import json
import time
import statistics
import uuid
import sys
from pathlib import Path
import aiohttp
from audit import pct

def valid_tokens(ids,n=48):
    return len(ids)==n and all(type(x) is int and 0<=x<248320 for x in ids)

async def group(client,base,concurrency,dp):
    async def send(idx):
        msg=f"Write Python code defining a function to count the frequency of {idx+11} in a list. Include an explanation and four tests."
        rid=uuid.uuid4().hex
        body=dict(model="Qwen4-35B-A3B",stream=True,temperature=0,max_tokens=48,ignore_eos=True,return_token_ids=True,request_id=rid,
            stream_options=dict(include_usage=True),chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=msg)],cache_salt=rid)
        headers={"X-Data-Parallel-Rank":str(idx%dp)} if dp>1 else {}
        times=[]
        ids=[]
        usage=None
        done=False
        start=time.monotonic()
        async with client.post(base+"/v1/chat/completions",json=body,headers=headers) as reply:
            reply.raise_for_status()
            async for buf in reply.content:
                if not buf.startswith(b"data: "):continue
                if buf.strip()==b"data: [DONE]":
                    done=True
                    break
                p=json.loads(buf[6:])
                if p.get("error"):raise ValueError(p["error"])
                if p.get("usage"):usage=p["usage"]
                for c in p["choices"]:
                    tokens=c.get("token_ids") or []
                    ids.extend(tokens)
                    if tokens:times.append(time.monotonic()-start)
        elapsed=time.monotonic()-start
        if not done or not usage or len(ids)!=usage["completion_tokens"] or not valid_tokens(ids):raise ValueError(("bad response",idx,len(ids),min(ids,default=None),max(ids,default=None)))
        return dict(i=idx,ids=ids,usage=usage,elapsed=elapsed,times=times,tpot_ms=(times[-1]-times[0])*1000/47,ttft=times[0])
    begin=time.monotonic()
    rows=await asyncio.gather(*(send(i) for i in range(concurrency)))
    wall=time.monotonic()-begin
    return dict(n=concurrency,dp=dp,wall=wall,tpot50=pct([r["tpot_ms"] for r in rows],50),
        tpot99=pct([r["tpot_ms"] for r in rows],99),ttft95=pct([r["ttft"] for r in rows],95),aggregate_tps=concurrency*48/wall,rows=rows)

async def main(out,port,dp,groups):
    if out.exists():raise FileExistsError(out)
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as client:
        for n in groups:
            x=await group(client,"http://127.0.0.1:"+port,n,dp)
            results.append(x)
            out.write_text(json.dumps(results,indent=2))
            print({k:v for k,v in x.items() if k!="rows"},flush=True)

if __name__=="__main__":asyncio.run(main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),list(map(int,sys.argv[4:]))))
