import argparse
import asyncio
import json
import uuid

from aiohttp import ClientSession,ClientTimeout
from serving.engine import directory
from serving.config import read_config
from serving.smoke import body,run_case,affinity,GW,CHAT,sequence,traces
from .reuse_probe import sized,follow
from .stack_probe import counters


async def anchor(c,pair,rank,started):
    salt=uuid.uuid4().hex
    data=body("Write the consecutive integers from 1 to 200, separated by commas. No commentary.",
           max_tokens=96,ignore_eos=True,stream=True,stream_options={"include_usage":True},cache_salt=salt)
    h={"X-Session":affinity(pair,salt,salt,rank)}
    events=[]
    done=False
    async with c.post(GW+CHAT,json=data,headers=h) as r:
        if r.status!=200:raise RuntimeError(("anchor",r.status,(await r.text())[:150]))
        tid=r.headers["X-BW-Request"]
        async for line in r.content:
            if not line.startswith(b"data:"):continue
            data=line[5:].strip()
            if data==b"[DONE]":
                done=True
                break
            event=json.loads(data)
            if any(row.get("delta",{}).get("content") for row in event.get("choices",[])):started.set()
            events.append(event)
    rows,usage=sequence(events,1)
    assert done and usage["completion_tokens"]==96 and rows[0]["finish"]=="length"
    return dict(case="anchor",tid=tid,rank=rank,usage=usage,rows=rows)


def check(rows,events,delta,profile):
    assert len(rows)==3
    first,hold,busy=rows
    assert busy["decision"]=="busy" and busy["lane"]=="warm" and busy["route"]=="pd-native-output"
    assert first["rank"]==busy["rank"] and busy["rows"][0]["text"].strip()=="48"
    h=events[hold["tid"]]
    t=events[busy["tid"]]
    for row in rows:
        a=events[row["tid"]]
        assert a["agent_import"][0]["rank"]==row["rank"] and len(a["release"])==1 and not a["release"][0]["expired"]
        assert not a["transfer_error"] and not a["agent_recompute"]
    assert not t["agent_decision"] and not t["store_get"] and t["hetero"][0]["external"]<busy["usage"]["prompt_tokens"]-1
    assert h["D_in"][0]["stamp"]<t["P_in"][0]["stamp"]<t["D_in"][0]["stamp"]<h["D_out"][0]["stamp"]
    if profile=="interactive":
        if t["witnessed_reuse"]:assert t["hetero"][0]["external"]==busy["usage"]["prompt_tokens"]-3169
        assert delta["num_accepted_tokens"]>0 and delta["num_draft_tokens"]>0
        assert t["draft_import"][0]["local"][0]>0 and h["draft_import"]
    return dict(profile=profile,anchor_rank=hold["rank"],join_rank=busy["rank"],anchor=hold["tid"],
        join_id=busy["tid"],overlap_remaining_ms=round((h["D_out"][0]["stamp"]-t["D_in"][0]["stamp"])*1000,3),
        anchor_output=hold["usage"]["completion_tokens"],route=busy["route"],reason=busy["decision"],
        external=t["hetero"][0]["external"],spec_decode=delta)


async def exercise(d,name,rank,same):
    pair,=read_config(d/"pools.json")
    rows=[]
    salt=uuid.uuid4().hex
    join=rank if same else (rank+1)%4
    async with ClientSession(timeout=ClientTimeout(total=120)) as c:
        base=await sized(c,pair)
        first=await run_case(c,pair,"align",salt,join,payload=base)
        assert first["rows"][0]["text"].strip()=="42"
        start=await counters(c,pair)
        started=asyncio.Event()
        task=asyncio.create_task(anchor(c,pair,rank,started))
        try:
            await asyncio.wait_for(started.wait(),20.)
            assert not task.done()
            busy=await run_case(c,pair,"busy",salt,join,payload=follow(base,first))
            held=await task
        finally:
            if not task.done():task.cancel()
            await asyncio.gather(task,return_exceptions=True)
        after=await counters(c,pair)
        delta={k:v-start.get(k,0) for k,v in after.items()}
        rows=[first,held,busy]
    with (d/(name+".jsonl")).open("x") as out:
        for row in rows:print(json.dumps(row),file=out)
    for _ in range(40):
        g=traces(d)
        if all(g[r["tid"]]["release"] for r in rows):break
        await asyncio.sleep(.15)
    result=check(rows,g,delta,pair.profile)
    with (d/(name+".audit.json")).open("x") as out:json.dump(result,out,indent=2)
    print("verified",result,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--out",default="overlap")
    parser.add_argument("--rank",type=int,choices=range(4),default=0)
    parser.add_argument("--same",action="store_true")
    args=parser.parse_args()
    if not args.out.replace("_","").isalnum():raise ValueError("Invalid output name")
    asyncio.run(exercise(directory(args.tag),args.out,args.rank,args.same))
