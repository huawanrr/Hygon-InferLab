import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from sweep import metrics,KEYS,validate_counts
from decode_probe import valid_tokens
from trace_parts import events

def diff(a,b):
    validate_counts(a)
    validate_counts(b)
    return validate_counts({k:b[k]-a[k] for k in KEYS})

def audit(folder,output,publish=True):
    run=json.loads((output/"clients.json").read_text())
    rows=run["rows"]
    limit=run["limit"]
    env=json.loads((folder/"manifest.json").read_text())["env"]
    if (type(limit) is not int or type(run["width"]) is not int or not 1<=limit<run["width"]<=7
            or limit!=int(env["BW_VERIFY_LIMIT"])):raise ValueError("pressure limit mismatch")
    if sorted((r["rank"],r["n"]) for r in rows)!=sorted((i,n) for i in range(4) for n in [144]+[24]*(run["width"]-1)):
        raise ValueError("incomplete pressure probe")
    data=[v for v in events(folder) if v["kind"] in ("draft_forward","draft_shape","draft_kv","draft_gate")
        and run["start"]<=v["stamp"]<=run["stop"]]
    ranks={}
    for rank in range(4):
        subset=[v for v in data if v["rank"]==rank]
        forward=[v for v in subset if v["kind"]=="draft_forward"]
        off=[v for v in forward if v["reason"]=="limit" and v["upper"]>limit and not v["enabled"]]
        on=[v for v in forward if off and v["step"]>off[-1]["step"] and v["enabled"] and 0<v["upper"]<=limit and not v["dummy"]]
        hook=[v for v in subset if v["kind"]=="draft_kv" and v["reason"]=="limit"]
        pad=[v for v in hook if 0<v["n"]<v["padded"] and v["n"]<=v["extent"]<=v["padded"]]
        blank=[v for v in subset if v["kind"]=="draft_shape" and v["dummy"] and v["q"] is None and v["n"]==v["reqs"]==1]
        if blank:raise ValueError("idle rank lost q=1")
        ranks[rank]=dict(over=[v["step"] for v in off],resume=[v["step"] for v in on],padded=pad[:3],kv=len(hook),
            ready=bool(off and on and hook and on[0]["stamp"]<next(r["finish"] for r in rows if r["rank"]==rank and r["n"]==144)))
    diff(run["before"],run["after_spike"])
    after=diff(run["after_spike"],run["end"])
    overall=diff(run["before"],run["end"])
    passed=(all(r["ready"] for r in ranks.values()) and any(r["padded"] for r in ranks.values()) and after[KEYS[2]]>0 and
        len({tuple(r["over"]) for r in ranks.values()})==1 and len({r["resume"][0] for r in ranks.values()})==1)
    result=dict(ranks=ranks,overall=overall,after=after,acceptance=after[KEYS[2]]/after[KEYS[1]] if after[KEYS[1]] else None,
        passed=passed)
    if not publish:return json.loads(json.dumps(result,allow_nan=False))
    print("pressure",passed,[(r["over"],r["resume"],len(r["padded"])) for r in ranks.values()],after,flush=True)
    if not passed:raise ValueError("no confirmed pressure recovery")
    with (output/"audit.json").open("x") as fp:json.dump(result,fp,indent=1,allow_nan=False)
    (output/"done").touch()

async def run(folder,label,width):
    dest=folder/label
    dest.mkdir()
    base="http://127.0.0.1:8101"
    env=json.loads((folder/"manifest.json").read_text())["env"]
    limit=int(env["BW_VERIFY_LIMIT"])
    if not 1<=limit<width<=7:raise ValueError("choose a width above the admission limit")
    started=[asyncio.Event() for _ in range(4)]
    salt=uuid.uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=200)) as client:
        async def send(i,n):
            rank=i%4
            body=dict(model="Qwen4-35B-A3B",messages=[dict(role="user",content=f"Write Python code for a stable merge of {17+i} sorted sequences. Explain every case.")],
                temperature=0,max_tokens=n,ignore_eos=True,stream=True,stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(enable_thinking=False),return_token_ids=True,cache_salt=f"{salt}{i}",request_id=salt+str(i))
            ids=[]
            ticks=[]
            done=False
            usage=None
            async with client.post(base+"/v1/chat/completions",headers={"X-Data-Parallel-Rank":str(rank)},json=body) as req:
                if req.status!=200:raise ValueError((req.status,(await req.text())[:192]))
                async for line in req.content:
                    if not line.startswith(b"data: "):continue
                    if line.strip()==b"data: [DONE]":
                        done=True
                        break
                    obj=json.loads(line[6:])
                    if obj.get("error"):raise ValueError(obj["error"])
                    if obj.get("usage"):usage=obj["usage"]
                    for choice in obj.get("choices",[]):
                        tokens=choice.get("token_ids") or []
                        if tokens:
                            ticks.append([time.monotonic(),len(tokens)])
                            ids.extend(tokens)
                        if i<4 and len(ids)>=12:started[i].set()
            if not done or len(ids)!=n or usage["completion_tokens"]!=n or not valid_tokens(ids,n):raise ValueError((i,n,len(ids)))
            return dict(rank=rank,i=i,n=n,ids=ids,ticks=ticks,finish=time.monotonic())
        before=await metrics(client,base)
        start=time.monotonic()
        steady=[asyncio.create_task(send(i,144)) for i in range(4)]
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)),90)
            burst=await asyncio.gather(*(send(i,24) for i in range(4,4*width)))
            middle=await metrics(client,base)
            if any(task.done() for task in steady):raise ValueError("base requests already retired")
            rows=await asyncio.gather(*steady)
        finally:
            for task in steady:
                if not task.done():task.cancel()
            await asyncio.gather(*steady,return_exceptions=True)
        stop=time.monotonic()
        end=await metrics(client,base)
        record=dict(start=start,stop=stop,rows=rows+burst,before=before,after_spike=middle,end=end,limit=limit,width=width)
        (dest/"clients.json").write_text(json.dumps(record,allow_nan=False))
    audit(folder,dest)

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
