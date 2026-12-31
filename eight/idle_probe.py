import asyncio
import json
import re
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from trace_parts import events,index,parts
from idle import bank_for,confirm_allocations,await_retirement
from verify_server import build_long_code_context
from run_live_agent_bench import make_code_block

async def main(folder,label,first=False):
    path=folder/(label+".jsonl")
    if path.exists():raise FileExistsError(path)
    bank=bank_for(path)
    salt=uuid.uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=320),connector=aiohttp.TCPConnector(force_close=True)) as client:
        async def one(i,stage):
            sid=f"{salt}-{i}"
            target="X-HGU-"+str(1410+i)
            head=build_long_code_context(17000,target)
            note="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
            text=head+note
            for turn in range(4):
                if turn==1:text+="\n"+make_code_block(i+800,8700)+note
                if turn==2:text+="\n"+make_code_block(i+801,390 if first and stage=="B2" else 2600 if first and stage=="B4" else 6800)+note
                if turn==3:text+="\n"+make_code_block(i+802,390)+note
                variant="first" if first else ["both","delta","delta","suffix"][turn]
                policy=[None,"seed" if stage=="B1" else "save","evict" if stage=="B1" else "restore",None][turn]
                headers={"X-BW-Trajectory":"1","X-BW-Archive":"async-check","X-BW-Stage":stage,"X-BW-Variant":variant,"X-Session":sid,"X-Turn":str(turn)}
                if first and not policy and stage in ("B4","B5"):policy="active"
                if policy:headers["X-BW-Policy"]=policy
                data=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=32,return_token_ids=True,logprobs=True,cache_salt=sid,
                    chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
                begin=time.monotonic()
                async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=data,headers=headers) as res:
                    if res.status!=200:raise RuntimeError((res.status,(await res.text())[:240]))
                    origin=res.headers.get("X-BW-Snapshot")
                    obj=await res.json()
                c=obj["choices"][0]
                row=dict(sid=sid,stage=stage,i=i,turn=turn,origin=origin,n=obj["usage"]["prompt_tokens"],
                    answer=c["message"]["content"],ids=c["token_ids"],seconds=time.monotonic()-begin)
                with path.open("a") as f:print(json.dumps(row),file=f)
                print(stage,turn,row["n"],row["answer"][:18],round(row["seconds"],3),flush=True)
                if turn==1:
                    if stage in ("B4","B5"):
                        if not origin or not re.fullmatch(r"a[0-9a-f]{32}",origin):raise ValueError("unknown origin")
                    if stage=="B5":
                        await asyncio.sleep(18)
                        (bank/("hint-"+origin)).touch(mode=0o600,exist_ok=False)
                    await asyncio.sleep(2)
                if turn==2 and stage=="B2":await asyncio.sleep(9)
        await asyncio.gather(*(one(i,stage) for i,stage in enumerate(["B1","B2","B4","B5"])))
    await await_retirement(path,[r["origin"] for r in map(json.loads,path.read_text().splitlines()) if r.get("origin")])
    g,r=index(events(folder))
    audits=[]
    for item in map(json.loads,path.read_text().splitlines()):
        sid=item["sid"]
        ev=r[sid,item["turn"]]
        z=g[ev["tid"]]
        d=dict(**item,tid=ev["tid"],path=ev["path"],local=z["D_hit"][-1]["local"],external=z["D_alloc"][0]["external"],
            stored=z["store_put"],loaded=z["store_get"],collected=z["tier_gc"],decision=z["tier_cost"],active=z["tier_active"],
            moves=z["hetero"],release=z["release"],plans=z["wake_plan"],closed=z["probe_closed"],graph=z["first_graph"],copy=z["save_snapshot"],preserve=z["tier_preserve"],evicted=z["tier_evict"])
        confirm_allocations(z["D_alloc"],d["n"]+int(ev["path"]=="first"))
        if first and d["turn"] in (0,1):
            assert ev["path"]=="first" and d["local"]+d["external"]==d["n"]
            if d["turn"]==1:
                assert z["tier_seed"][0]["n"]==d["n"]//1056*1056 and not z["tier_no_snapshot"]
                if d["stored"]:assert d["stored"][0]["n"]==z["tier_seed"][0]["n"]
        audits.append(d)
    path.with_suffix(".json").write_text(json.dumps(audits,indent=2))
    assert len(audits)==16 and sum(len(x["stored"]) for x in audits)==3
    if any(not x["ids"] or x["answer"].strip()!="X-HGU-"+str(1410+x["i"]) for x in audits):raise ValueError("exact canary")
    assert all(x["local"]>0 for x in audits if x["turn"]==1)
    assert all(len(x["release"])==1 and not x["release"][0]["expired"] for x in audits if x["moves"])
    if first:
        control=next(x for x in audits if x["i"]==0 and x["turn"]==2)
        assert control["path"]=="first" and len(control["evicted"])==1 and control["evicted"][0]["removed"]>0
        assert control["n"]-control["evicted"][0]["n"]>1024 and not control["preserve"]
    for i in (1,2,3):
        before=next(x for x in audits if x["i"]==i and x["turn"]==1)
        after=next(x for x in audits if x["i"]==i and x["turn"]==2)
        assert len(after["collected"])==1 and after["collected"][0]["origin"]==before["tid"]
        if i==1:
            assert after["path"]=="store" and not after["moves"]
            assert after["loaded"][0]["bytes"]==before["stored"][0]["bytes"]
            if first:assert 0<after["n"]-after["external"]<=1024
            else:assert after["n"]-after["external"]>1056
        if i==2:assert after["active"][0]["held"] and after["local"]>0
        if i==3:assert after["decision"] and after["decision"][0]["extra"]>0
        if first and i in (2,3):
            assert after["path"]=="first" and after["plans"][-1]["route"]=="first"
            assert not after["evicted"] and after["plans"][-1]["delta"]>1024
            if i==2:assert len(after["closed"])==1 and after["closed"][0]["computed"]==0
            else:assert not after["closed"] and after["plans"][-1].get("direct") and after["preserve"]
            assert after["local"]+after["external"]==after["n"] and not after["loaded"]
    print("verified",len(audits),flush=True)

if __name__=="__main__":asyncio.run(main(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]==["first"]))
