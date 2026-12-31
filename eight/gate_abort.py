import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from decode_probe import valid_tokens
from gate_probe import diff
from sweep import metrics,KEYS

def trace(folder,start,stop):
    with (folder/"8101.log").open(errors="replace") as src:
        for line in src:
            if "BW_TRACE " not in line or '"kind":"draft_' not in line:continue
            row=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
            if start<=row["stamp"]<=stop:yield row

def verify(folder,path):
    data=json.loads(path.read_bytes())
    logs=list(trace(folder,data["start"],data["stop"]))
    status={}
    for rank in range(4):
        events=[r for r in logs if r["rank"]==rank]
        block=[r for r in events if r["kind"]=="draft_forward" and r["reason"]=="limit" and not r["enabled"]]
        resumed=[r for r in events if block and r["kind"]=="draft_forward" and r["enabled"] and
            r["step"]>block[-1]["step"] and r["stamp"]<data["main"]["finish"]]
        if not block or not resumed:raise ValueError(("no in-flight recovery",rank))
        idle=rank!=data["rank"]
        back=resumed[0]
        if back["dummy"]!=idle or back["q"]!=1 or not idle and not back["full"]:
            raise ValueError(("wrong recovery shape",rank,back))
        status[rank]=[block[0]["step"],back["step"]]
    if len({tuple(x) for x in status.values()})!=1:raise ValueError("rank skew")
    post=diff(data["middle"],data["end"])
    if not post[KEYS[2]] or not 6<=len(data["cancel"]["ids"])<64 or not valid_tokens(data["main"]["ids"],112):
        raise ValueError("no verified continuation after cancellation")
    return dict(steps=status,post=post,passed=True)

async def run(folder,label):
    dest=folder/label
    dest.mkdir()
    base="http://127.0.0.1:8101"
    rank=2
    ready=asyncio.Event()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=100)) as client:
        async def send(abort):
            rid=uuid.uuid4().hex
            n=64 if abort else 112
            body=dict(model="Qwen4-35B-A3B",messages=[dict(role="user",content=f"Write Python code for a stable merge of {35+int(abort)} sorted sequences. Explain every case.")],
                temperature=0,max_tokens=n,ignore_eos=True,stream=True,stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False),return_token_ids=True,cache_salt=rid,request_id=rid)
            ids=[]
            async with client.post(base+"/v1/chat/completions",headers={"X-Data-Parallel-Rank":str(rank)},json=body) as req:
                req.raise_for_status()
                async for line in req.content:
                    if not line.startswith(b"data: "):continue
                    if line.strip()==b"data: [DONE]":
                        if abort or not valid_tokens(ids,n):raise ValueError(("early close",len(ids)))
                        return dict(ids=ids,finish=time.monotonic())
                    obj=json.loads(line[6:])
                    if obj.get("error"):raise ValueError(obj["error"])
                    for choice in obj.get("choices",[]):
                        ids.extend(choice.get("token_ids") or [])
                    if not abort and len(ids)>=12:ready.set()
                    if abort and len(ids)>=6:
                        req.close()
                        return dict(ids=ids,finish=time.monotonic())
            raise ValueError("no DONE")
        start=time.monotonic()
        main=asyncio.create_task(send(False))
        try:
            await asyncio.wait_for(ready.wait(),30)
            cancel=await send(True)
            middle=await metrics(client,base)
            if main.done():raise ValueError("main finished early")
            row=await main
        finally:
            if not main.done():main.cancel()
            await asyncio.gather(main,return_exceptions=True)
        stop=time.monotonic()
        end=await metrics(client,base)
    path=dest/"clients.json"
    path.write_text(json.dumps(dict(rank=rank,start=start,stop=stop,main=row,cancel=cancel,middle=middle,end=end),allow_nan=False))
    answer=verify(folder,path)
    (dest/"audit.json").write_text(json.dumps(answer,indent=1,allow_nan=False))
    (dest/"done").touch()
    print(answer,flush=True)

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1]),sys.argv[2]))
