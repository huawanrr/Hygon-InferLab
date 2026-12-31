import argparse
import asyncio
import json
import re
import uuid

from aiohttp import ClientSession,ClientTimeout
from serving.config import read_config
from serving.engine import directory
from serving.smoke import run_case,traces,request
from .reuse_probe import sized,example,follow,PAGE


async def counters(client,pair):
    async with client.get(pair.d+"/metrics",headers=pair.headers()) as response:
        response.raise_for_status()
        lines=(await response.text()).splitlines()
    values={}
    for line in lines:
        m=re.match(r"vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens)_total(?:\{[^}]+\})? ([\d.eE+-]+)",line)
        if m:values[m[1]]=values.get(m[1],0)+int(float(m[2]))
    return values


def check(rows,events,delta,profile):
    by={r["case"]:r for r in rows}
    proof=[]
    for row in rows:
        case=row["case"]
        if row["route"]=="direct":continue
        t=events[row["tid"]]
        assert row["stack"]==profile and row["rows"][0]["ids"]
        assert not any(t[k] for k in ("agent_recompute","agent_reject","transfer_error","load_invalid","D_recompute","D_fallback"))
        assert len(t["D_in"])==len(t["D_out"])==1
        if row["route"]=="pd-native-output":
            assert len(t["release"])==1 and not t["release"][0]["expired"]
            assert len(t["agent_import"])==1 and t["agent_import"][0]["rank"]==row["rank"]
            assert len(t["P_in"])==1 and t["P_in"][0]["n"]==row["usage"]["prompt_tokens"]-1
            assert t["hetero"] and t["hetero"][0]["bytes"]>0
        else:
            assert len(t["agent_decision"])==1 and not t["P_in"] and not t["hetero"]
            decision=t["agent_decision"][0]
            assert decision["local"]==int(row["selected"]) and 0<decision["n"]-decision["local"]<=1024
            assert decision["rank"]==row["rank"]
            assert by[case+"_direct"]["rows"]==row["rows"]
            if profile=="interactive":
                assert t["draft_import"][0]["tokens"]==[int(row["selected"])]
                if "spec_decode" in row:
                    assert row["spec_decode"]["num_draft_tokens"]>0 and row["spec_decode"]["num_accepted_tokens"]>0
        if case=="active":
            assert any(x["side"]=="D" and x["n"]>=2*PAGE for x in t["protect"])
        elif case=="return":
            assert any(x["side"]=="D" and x["matched"]>0 for x in t["protected_return"])
            assert int(row["selected"])==3*PAGE and not t["store_get"]
        elif case=="park":
            assert row["archive"]=="requested"
            assert t["tier_commit"][0]["success"] and t["tier_commit"][0]["current"]
            assert t["agent_park"][0]["removed"]>0
            assert t["store_put"][0]["bytes"]>0
        elif case=="wake":
            source=by["park"]["tid"]
            get,=t["store_get"]
            assert get["origin"]==source and get["verified"] and get["bytes"]==events[source]["store_put"][0]["bytes"]
            assert t["agent_restore"][0]["ok"] and t["agent_restore"][0]["origin"]==source
        elif case=="large":assert row["decision"]=="large_delta"
        elif case=="guard_off":assert row["decision"]=="disabled"
        proof.append(dict(case=case,tid=row["tid"],rank=row["rank"],route=row["route"],reason=row["decision"],
            n=row["usage"]["prompt_tokens"],local=row["selected"],events={k:t[k] for k in (
            "protect","protected_return","agent_decision","agent_park","agent_restore","store_get","store_put","tier_commit",
            "agent_join","witnessed_reuse","draft_witness","draft_prefix","draft_import","draft_join","hetero","release") if t[k]}))
    if profile=="interactive":
        assert delta.get("num_drafts",0)>0 and delta.get("num_accepted_tokens",0)>0
        assert any("draft_join" in item["events"] for item in proof)
    return dict(profile=profile,spec_decode=delta,requests=proof)


async def exercise(d,out,rank):
    pair,=read_config(d/"pools.json")
    rows=[]
    async with ClientSession(timeout=ClientTimeout(total=135)) as c:
        with (d/(out+".jsonl")).open("x",encoding="utf8") as dest:
            async def send(name,data,salt,idx,mode="auto",route="pd-native-output",target="42",ppd="auto",direct=False):
                start=await counters(c,pair) if pair.profile=="interactive" and not direct else {}
                r=await run_case(c,pair,name,salt,idx,direct,payload=data,
                    controls={"X-BW-Cache":mode,"X-BW-PPD":ppd},expect=route)
                if start:
                    end=await counters(c,pair)
                    r["spec_decode"]={k:v-start.get(k,0) for k,v in end.items()}
                print(json.dumps(r,ensure_ascii=False),file=dest,flush=True)
                a=r["rows"][0]["text"].strip()
                print(name,idx,r["route"],r["lane"],r["decision"],r["selected"],r["usage"]["prompt_tokens"],repr(a),flush=True)
                assert a==target
                rows.append(r)
                return r
            before=await counters(c,pair)
            a,b=uuid.uuid4().hex,uuid.uuid4().hex
            n=(rank+1)%4
            data=await sized(c,pair)
            first=await send("active",data,a,rank,"active")
            nxt=follow(data,first)
            await send("return",nxt,a,rank,"active","guarded-ppd","48")
            middle=example(3*PAGE+75)
            parked=await send("park",middle,b,n,"park")
            resumed=follow(middle,parked)
            await send("wake",resumed,b,n,"wake","mooncake-restore","48")
            await send("guard_off",follow(data,first,45),a,rank,"active",target="48",ppd="off")
            await send("large",follow(middle,parked,2400),b,n,"active",target="48")
            after=await counters(c,pair)
            delta={k:v-before.get(k,0) for k,v in after.items()}
            await send("return_direct",nxt,uuid.uuid4().hex,rank,target="48",direct=True)
            await send("wake_direct",resumed,uuid.uuid4().hex,n,target="48",direct=True)
    for _ in range(40):
        events=traces(d)
        if all(events[r["tid"]]["release"] for r in rows if r["route"]=="pd-native-output"):break
        await asyncio.sleep(.2)
    report=check(rows,events,delta,pair.profile)
    with (d/(out+".audit.json")).open("x") as dest:json.dump(report,dest,indent=2)
    print("verified",len(rows),delta,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--out",default="stack")
    parser.add_argument("--rank",default=0,choices=range(4),type=int)
    args=parser.parse_args()
    if not args.out.replace("_","").isalnum():raise ValueError("Invalid output name")
    asyncio.run(exercise(directory(args.tag),args.out,args.rank))
