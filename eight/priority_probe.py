import asyncio
from hashlib import blake2b
from collections import Counter
import json
from pathlib import Path
import sys
from uuid import uuid4
import aiohttp
from cross_probe import observe,prompt
from trace_parts import index,events,parts

def has_alloc(lines,trial):
    for line in lines:
        if b"BW_TRACE " not in line:continue
        event=json.JSONDecoder().raw_decode(line.split(b"BW_TRACE ",1)[1].decode())[0]
        if event.get("kind")=="P_alloc" and event.get("trial")==trial:return True
    return False

def paired(trials):
    modes=Counter((v[1]["rep"],v[1]["mode"]) for v in trials)
    if modes!=Counter((i,m) for i in range(2) for m in ("default","interleave")):raise ValueError("need two paired trials")
    if not all(v[1]["yielding"] for v in trials if v[1]["mode"]=="interleave"):raise ValueError("missing interleave")

async def roundtrip(folder,client,variant,mode,rep):
    stamp=uuid4().hex
    async def request(i,turn):
        key=stamp+"-"+str(i)
        text,target=prompt(184000 if i==0 else 21900,i)
        if turn:
            text=text.split("Which canary_header_value")[0]+"\nMore logs follow.\n"+" pass"*2456+"\nWhich canary_header_value is in config/production_token.yaml? Reply only with the value."
        headers={"X-Session":key,"X-Turn":str(turn),"X-BW-Variant":variant,"X-BW-Prefill":mode,"X-BW-Trial":"1"}
        v=await observe(client,key,text,target,"priority",turn,"cold" if not i else "growth" if turn else "seed",mode,headers)
        v.update(slot=i,rep=rep)
        if not v["match"]:raise ValueError(("bad answer",i,v["answer"]))
        return v
    seed=await request(1,0)
    with (folder/"8100.log").open("rb") as logs:
        logs.seek(0,2)
        cold=asyncio.create_task(request(0,0))
        try:
            deadline=asyncio.get_running_loop().time()+18
            partial=b""
            while not cold.done():
                if asyncio.get_running_loop().time()>deadline:raise TimeoutError("missing cold request")
                data=partial+logs.read()
                *lines,partial=data.split(b"\n")
                if has_alloc(lines,blake2b((stamp+"-0").encode(),digest_size=12).hexdigest()):break
                await asyncio.sleep(.02)
            if cold.done():raise RuntimeError("no cold prefill")
            await asyncio.sleep(.20)
            warm=await request(1,1)
        finally:
            long=await cold
    return [seed,long,warm]

def check(folder,d):
    groups,routes=index(events(folder))
    validated=[]
    hashes={}
    for line in (d/"raw.jsonl").read_text().splitlines():
        tries=json.loads(line)
        seed,cold,warm=tries
        for r in tries:
            token=routes[r["key"],r["turn"]]
            g=groups[token["tid"]]
            v=parts(token,g)
            if not (len(g["release"])==1 and not g["release"][0]["expired"] and r["match"]):
                raise ValueError("handoff")
            r.update(tid=token["tid"],local=v["p_local"],queue=v["p_queue"],service=v["p_service"],growing=v["growing"],
                yielding=g["P_yield"],start_p=g["P_alloc"][0]["stamp"],stop_p=g["P_out"][0]["stamp"],entered=g["P_in"][0]["stamp"])
            info=g["P_in"][0]
            if (info["trial"]!=blake2b(r["key"].encode(),digest_size=12).hexdigest() or
                    info["priority"]!=(-1 if r is warm else 0)):raise ValueError("wrong priority or key")
            t=(r["slot"],r["turn"])
            if hashes.setdefault(t,r["sha"])!=r["sha"]:raise ValueError("mixed prompts")
        if not (warm["growing"] and 0<warm["local"]<=seed["usage"]["prompt_tokens"] and not seed["local"]
                and not cold["growing"] and not cold["local"]):raise ValueError("uncontrolled prefix")
        if not cold["start_p"]<warm["entered"]<cold["stop_p"]:raise ValueError("no overlap")
        if cold["mode"]=="default" and cold["yielding"]:raise ValueError("unexpected yield")
        for ev in cold["yielding"]:
            if ev["ahead"]!=warm["tid"] or ev["consecutive"] not in (1,2):raise ValueError("unexpected priority")
        validated.append(tries)
    paired(validated)
    with (d/"audited.json").open("x") as f:json.dump(validated,f,indent=1,allow_nan=False)
    for _,cold,warm in validated:print(cold["mode"],len(cold["yielding"]),round(warm["queue"],3),round(warm["ttft_ms"]),round(cold["ttft_ms"]),flush=True)

async def main(folder,variant):
    d=folder/("priority_"+variant)
    d.mkdir()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240),connector=aiohttp.TCPConnector(force_close=True),read_bufsize=4<<20) as client:
        for rep,order in enumerate([("default","interleave"),("interleave","default")]):
            for mode in order:
                data=await roundtrip(folder,client,variant,mode,rep)
                with (d/"raw.jsonl").open("a") as out:print(json.dumps(data,allow_nan=False),file=out)
                print(rep,mode,[round(v["ttft_ms"]) for v in data],flush=True)
    await asyncio.sleep(.6)
    check(folder,d)
    (d/"done").touch()

if __name__=="__main__":asyncio.run(main(Path(sys.argv[1]),sys.argv[2]))
