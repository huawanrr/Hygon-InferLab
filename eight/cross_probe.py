import asyncio
import hashlib
import os
import json
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from trace_parts import events,index,parts
from verify_server import build_long_code_context

async def settled(folder,obs,timeout=45):
    pending={x["origin"] for x in obs if x.get("origin")}
    if not pending:return 0.
    if len(pending)!=len(obs):raise ValueError("missing or duplicate origin")
    begin=time.monotonic()
    with (folder/"8101.log").open(errors="replace") as f:
        while pending:
            offset=f.tell()
            line=f.readline()
            if not line.endswith("\n"):
                f.seek(offset)
                if time.monotonic()-begin>timeout:raise TimeoutError("save still unpublished")
                await asyncio.sleep(.025)
                continue
            if '"tier_commit"' not in line or 'BW_TRACE ' not in line:continue
            ev=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
            if ev["kind"]=="tier_commit" and ev["tid"] in pending:
                if not ev["success"] or not ev["current"]:raise ValueError("invalid archive")
                pending.remove(ev["tid"])
    return time.monotonic()-begin

async def capture(client,begin):
    endpoint="start_profile" if begin else "stop_profile"
    async with client.post("http://127.0.0.1:8101/"+endpoint,timeout=aiohttp.ClientTimeout(total=420)) as response:
        reply=await response.read()
        print(endpoint,response.status,reply[:72],flush=True)
        if response.status!=200:raise RuntimeError(endpoint)

def prompt(chars,i):
    target=f"X-HGU-{1380+i}"
    base=build_long_code_context(chars,target)
    return base+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",target

async def send(client,key,text,target,stage,turn,policy,archive="async"):
    variant="first" if os.getenv("BENCH_FIRST")=="1" else "delta"
    options={"X-Session":key,"X-Turn":str(turn),"X-BW-Variant":variant,"X-BW-Stage":stage,"X-BW-Policy":policy,
        "X-BW-Archive":archive,"X-BW-Cycle":"1"}
    return await observe(client,key,text,target,stage,turn,policy,archive,options)

async def observe(client,key,text,target,stage,turn,policy,archive,options):
    data=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=24,cache_salt=key,return_token_ids=True,stream=True,
        stream_options=dict(include_usage=True),chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
    first=None
    ids=[]
    answer=[]
    done=False
    usage=None
    start=time.monotonic()
    async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=data,headers=options) as response:
        if response.status!=200:raise RuntimeError((response.status,(await response.text())[:138]))
        origin=response.headers.get("X-BW-Snapshot")
        async for line in response.content:
            if not line.startswith(b"data: "):continue
            if line.strip()==b"data: [DONE]":
                done=True
                break
            x=json.loads(line[6:])
            if x.get("error"):raise ValueError(x["error"])
            if x.get("usage"):usage=x["usage"]
            for item in x.get("choices",[]):
                ids.extend(item.get("token_ids") or [])
                chunk=(item.get("delta") or {}).get("content")
                if chunk:
                    first=first or time.monotonic()
                    answer.append(chunk)
    end=time.monotonic()
    if not (done and first and ids and usage and usage["completion_tokens"]==len(ids)):raise ValueError("partial response")
    return dict(key=key,stage=stage,turn=turn,policy=policy,mode=archive,begin=start,first=first,end=end,origin=origin,
        ttft_ms=(first-start)*1000,tpot=(end-first)*1000/max(1,len(ids)-1),ids=ids,answer="".join(answer),
        match=target in "".join(answer),usage=usage,sha=hashlib.sha256(text.encode()).hexdigest())

def inspect(d,folder):
    g,r=index(events(d))
    sessions={}
    all_rows=[]
    for raw in (folder/"observations.jsonl").read_text().splitlines():
        row=json.loads(raw)
        key,turn=row["key"],row["turn"]
        ev=r[key,turn]
        sub=g[ev["tid"]]
        detail=parts(ev,sub)
        expected=row["policy"]
        assert row["match"],(key,row["answer"])
        if not turn:sessions[key]=(row,ev["tid"])
        else:
            prev,origin=sessions[key]
            assert prev["sha"]==row["sha"] and prev["usage"]["prompt_tokens"]==row["usage"]["prompt_tokens"]
            assert any(x["removed"]>0 for x in sub["tier_evict"]),(key,sub["tier_evict"])
            if expected=="restore":
                assert ev["path"]=="store" and len(sub["store_get"])==1 and not sub["P_in"]
                get=sub["store_get"][0]
                source=g[origin]["store_put"][0]
                assert get["origin"]==origin and get["bytes"]==source["bytes"] and get["n"]==source["n"]
                assert get.get("verified")==row["mode"].endswith("-check")
                assert bool(get.get("packets"))==(prev["stage"]=="B5")
                assert len(sub["tier_gc"])==1 and sub["tier_gc"][0]["remaining"]==0
            elif expected=="evict":
                assert ev["path"] in ("pd","first") and sub["hetero"] and not sub["store_get"]
                assert ev["path"]==("first" if ev["variant"]=="first" else "pd")
        if ev["path"]=="first":
            assert detail["d_tail"]==1 and detail["d_external"]==row["usage"]["prompt_tokens"]
            assert len(sub["release"])==1 and not sub["release"][0]["expired"]
        assert detail["d_local"]==0 and detail["d_external"]>0
        if turn==0:assert detail["p_local"]==0
        row.update(tid=ev["tid"],p_local=detail["p_local"],external=detail["d_external"],tail=detail["d_tail"],
            path=ev["path"],gate=detail["gate_wait"]*1000,p_service=detail["p_service"]*1000,p_queue=detail["p_queue"]*1000,
            move=detail["ipc"]*1000,store_get=sub["store_get"],store_put=sub["store_put"],store_lane=sub["store_lane"],
            tier_gc=sub["tier_gc"],release=sub["release"])
        all_rows.append(row)
    assert len(all_rows)==2*len(sessions)
    for key in sessions:assert sum(row["key"]==key and row["turn"]==1 for row in all_rows)==1
    (folder/"audited.json").write_text(json.dumps(all_rows,indent=1))
    print("audited",len(all_rows),flush=True)

async def run(d,folder,mode,rep):
    if mode=="audit":return inspect(d,folder)
    folder.mkdir()
    profiler=mode.startswith("profile_")
    if profiler:
        profiles={"profile_simple":("B2","sync"),"profile_packed":("B5","async")}
        stages=[profiles[mode]]
        grid=[(50000,4)]
    else:
        if mode!="grid":raise ValueError(mode)
        stages=[("B1","async"),("B5","async")]
        grid=[(chars,c) for chars in (5900,17000,35000,68000,121000,193000) for c in (1,4)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),read_bufsize=4<<20,
            connector=aiohttp.TCPConnector(force_close=True)) as client:
        for rnd in range(rep):
            for chars,c in (grid if not rnd%2 else list(reversed(grid))):
                for stage,archive in (stages if not rnd%2 else list(reversed(stages))):
                    stamp=uuid.uuid4().hex
                    batch=[(f"{stamp}-{i}",*prompt(chars,i)) for i in range(c)]
                    for t in (0,1):
                        action=(("seed","evict") if stage=="B1" else ("save","restore"))[t]
                        label="B2" if t and stage=="B5" else stage
                        if profiler and t:
                            from decode_probe import group
                            await capture(client,True)
                            runner=asyncio.create_task(group(client,"http://127.0.0.1:8101",4,4))
                            await asyncio.sleep(.08)
                        try:
                            obs=await asyncio.gather(*(send(client,*b,label,t,action,archive) for b in batch))
                        finally:
                            if profiler and t:
                                try:overlap=await runner
                                finally:await capture(client,False)
                                (folder/"background.json").write_text(json.dumps(overlap))
                        with (folder/"observations.jsonl").open("a") as file:
                            for r in obs:print(json.dumps(dict(**r,c=c,chars=chars,round=rnd,kind=stage)),file=file)
                        print(mode,rnd,c,stage,t,obs[0]["usage"]["prompt_tokens"],[int(r["ttft_ms"]) for r in obs],flush=True)
                        if not all(r["match"] for r in obs):raise ValueError([r["answer"] for r in obs])
                        if not t:
                            await asyncio.sleep(.4)
                            if action=="save" and os.getenv("BENCH_FIRST")=="1":
                                print("wait for ready",round(await settled(d,obs),4),flush=True)
    from idle import await_retirement
    await await_retirement(folder,[x["origin"] for x in map(json.loads,(folder/"observations.jsonl").read_text().splitlines()) if x.get("origin")])
    inspect(d,folder)
    (folder/"done").touch()

if __name__=="__main__":
    d=Path(sys.argv[1])
    asyncio.run(run(d,d/sys.argv[2],sys.argv[3],int(sys.argv[4]) if len(sys.argv)>4 else 1))
