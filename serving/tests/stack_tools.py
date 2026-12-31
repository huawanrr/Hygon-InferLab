import argparse
import asyncio
import json
import uuid

from aiohttp import ClientSession,ClientTimeout
from .reuse_probe import PAGE
from .stack_probe import counters
from serving.engine import directory
from serving.config import read_config
from serving.gateway import RENDER
from serving.smoke import run_case,traces,TOOL,body


async def tool_prompt(c,pair):
    length=3*PAGE
    for _ in range(4):
        data=body("",tools=[TOOL],tool_choice="auto",stream=True,max_tokens=96,
            messages=[dict(role="system",content="Use the available tools. Ignore the padding below.\n"+" log"*length),
                dict(role="user",content="Call lookup_ticket for ticket 73 now. After the tool replies, output only its status.")])
        async with c.post(pair.d+RENDER,json=data,headers=pair.headers()) as r:
            r.raise_for_status()
            n=len((await r.json())["token_ids"])
        if n==3*PAGE+128:return data
        length+=3*PAGE+128-n
        if not 1<=length<4900:break
    raise ValueError("Unexpected tool template")


def check(rows,g,delta,profile):
    call,cont,ref=rows
    x=call["rows"][0]
    fn=x["calls"]["0"]
    assert call["archive"]=="requested" and x["finish"]=="tool_calls"
    assert fn["name"]=="lookup_ticket" and json.loads(fn["arguments"])=={"ticket":73}
    assert cont["route"]=="guarded-ppd" and cont["lane"]=="warm"
    assert cont["rows"]==ref["rows"] and cont["rows"][0]["text"].strip()=="COBALT27"
    a,b=g[call["tid"]],g[cont["tid"]]
    assert a["store_put"][0]["verified"] and a["tier_commit"][0]["success"]
    assert a["release"] and not a["release"][0]["expired"]
    assert any(e["side"]=="D" and e["joint"]==3*PAGE for e in a["protect"])
    assert b["protected_return"] and b["agent_decision"][0]["route"]=="ppd" and not b["P_in"]
    assert not b["store_get"]
    if profile=="interactive":
        assert a["draft_witness"][0]["ok"] and a["draft_import"] and a["draft_join"]
        assert delta["num_accepted_tokens"]>0
    return dict(profile=profile,call=call["tid"],resume=cont["tid"],rank=call["rank"],
                archive_bytes=a["store_put"][0]["bytes"],active_prefix=int(cont["selected"]),
                delta=cont["usage"]["prompt_tokens"]-int(cont["selected"]),tool=fn["name"],
                result=cont["rows"][0]["text"],matches_direct=True,spec_decode=delta)


async def exercise(d,name,rank):
    pair,=read_config(d/"pools.json")
    rows=[]
    salt=uuid.uuid4().hex
    async with ClientSession(timeout=ClientTimeout(total=120)) as c:
        with (d/(name+".jsonl")).open("x",encoding="utf8") as dest:
            async def send(case,body,route=None,direct=False):
                row=await run_case(c,pair,case,salt if not direct else uuid.uuid4().hex,rank,direct,
                                  payload=body,expect=route)
                print(json.dumps(row,ensure_ascii=False),file=dest,flush=True)
                rows.append(json.loads(json.dumps(row)))
                print(case,row["rank"],row["route"],row["lane"],row["decision"],row["usage"]["prompt_tokens"],
                      row["rows"][0]["finish"],repr(row["rows"][0]["text"])[:42],flush=True)
                return rows[-1]
            data=await tool_prompt(c,pair)
            start=await counters(c,pair)
            first=await send("tool_call",data)
            fn=first["rows"][0]["calls"]["0"]
            assert fn["name"]=="lookup_ticket" and json.loads(fn["arguments"])=={"ticket":73}
            call=dict(type="function",id=fn["id"],function={k:fn[k] for k in ("name","arguments")})
            cont=dict(data,stream=False,max_tokens=25,return_token_ids=True,messages=[*data["messages"],
                dict(role="assistant",content="",tool_calls=[call]),
                dict(role="tool",tool_call_id=fn["id"],content='{"status":"COBALT27"}')])
            await send("tool_reply",cont,"guarded-ppd")
            after=await counters(c,pair)
            delta={k:v-start.get(k,0) for k,v in after.items()}
            await send("tool_direct",cont,direct=True)
    report=check(rows,traces(d),delta,pair.profile)
    with (d/(name+".audit.json")).open("x") as dest:json.dump(report,dest,indent=2)
    print("verified",report,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--out",default="agent_tools")
    parser.add_argument("--rank",type=int,choices=range(4),default=3)
    args=parser.parse_args()
    if not args.out.replace("_","").isalnum():raise ValueError("Invalid output name")
    asyncio.run(exercise(directory(args.tag),args.out,args.rank))
