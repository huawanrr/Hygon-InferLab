import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from idle import await_retirement,bank_for
from trace_parts import events,index
from verify_server import build_long_code_context

async def run(folder,label):
    out=folder/(label+".json")
    if out.exists():raise FileExistsError(out)
    bank=bank_for(out)
    sid=uuid.uuid4().hex+"-2"
    start=time.monotonic()
    url="http://127.0.0.1:8102/v1/chat/completions"
    title="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
    text=build_long_code_context(17000,"X-HGU-8830")+title
    body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=16,cache_salt=sid,logprobs=True,return_token_ids=True,
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
    headers={"X-Session":sid,"X-BW-Variant":"first","X-BW-Stage":"B5","X-BW-Trajectory":"1","X-Turn":"0","X-BW-Policy":"save"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75)) as client:
        async with client.post(url,json=body,headers=headers) as r:
            r.raise_for_status()
            origin=r.headers["X-BW-Snapshot"]
            data=await r.json()
            assert "X-HGU-8830" in data["choices"][0]["message"]["content"]
        marker=bank/("saved-"+origin+"-2")
        for _ in range(120):
            if marker.exists() and any(x["kind"]=="tier_commit" and x["tid"]==origin and x["success"] for x in events(folder)):break
            await asyncio.sleep(.25)
        else:raise TimeoutError("archive never committed")
        size=int(marker.read_text())
        headers.update({"X-Turn":"1","X-BW-Policy":"restore"})
        body.update(top_p=-1.0,messages=[dict(role="user",content=text+" red"*2150+title)])
        async with client.post(url,json=body,headers=headers) as r:
            status=r.status
            error=await r.text()
            if status!=502 or "top_p" not in error:raise ValueError((status,error[:150]))
        await await_retirement(out,[origin])
        async with client.get("http://127.0.0.1:8102/health") as r:r.raise_for_status()
    group,_=index(events(folder))
    rows=[v for v in events(folder) if v["kind"]=="tier_cancel" and v["origin"]==origin]
    assert len(rows)==1 and not rows[0]["pending"]
    result=group[rows[0]["tid"]]
    retired=result["tier_gc"]
    assert len(retired)==1 and retired[0]["bytes"]==size and retired[0]["origin"]==origin and retired[0]["remaining"]==0
    assert not result["tier_evict"] and not result["store_get"] and not result["tier_cancel_failed"]
    proof=dict(sid=sid,origin=origin,cancel=rows[0],retired=retired[0],expected_error=status,elapsed=time.monotonic()-start)
    out.write_text(json.dumps(proof,indent=2,allow_nan=False))
    print("verified release",status,size)

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1]),sys.argv[2]))
