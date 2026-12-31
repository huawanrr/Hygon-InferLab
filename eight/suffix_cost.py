import asyncio
import json
from pathlib import Path
import sys
import time
from uuid import uuid4
import aiohttp
from cross_probe import send,prompt
from idle import await_retirement
from trace_parts import events,index,parts

class Visit:
    def __init__(self,session):
        self.session=session

    def post(self,url,*,json,headers):
        return self.session.post(url,json=json,headers={**headers,"X-BW-Trajectory":"1"})

def text(i,growth):
    base,target=prompt(108000,i)
    before=base.split("Which canary_header_value")[0]
    if growth:
        before+="\nTrace follows. Ignore status lines.\n"+" pass"*growth+"\nEnd of trace.\n"
    return before+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",target

async def trial(client,folder,rep,c,tail,way):
    salt=uuid4().hex
    slots=[(rep+i)%4 for i in range(c)]
    async def go(t):
        if not t:mode,action=("B5","save") if way=="store" else ("B1","seed")
        elif way=="store":mode,action="B2","restore"
        else:mode,action="B1","evict"
        data=await asyncio.gather(*(send(client,salt+"-"+str(i),*text(i,tail if t else 0),mode,t,action) for i in slots))
        with (folder/"raw.jsonl").open("a") as out:
            for rank,s in zip(slots,data):
                s.update(rank=rank,rep=rep,c=c,delta=tail,way=way)
                print(json.dumps(s,allow_nan=False),file=out)
        print(c,tail,way,t,[round(r["ttft_ms"]) for r in data],flush=True)
        if not all(r["match"] for r in data):raise ValueError("wrong canary")
    if way!="cold":
        await go(0)
        await asyncio.sleep(1.5)
    await go(1)

def group(rows):
    pairs={}
    for r in rows:
        k=(r["c"],r["rep"],r["delta"],r["rank"])
        if r["way"] in pairs.setdefault(k,{}):raise ValueError("duplicate sample")
        pairs[k][r["way"]]=r
    for key,q in pairs.items():
        if set(q)!={"cold","warm","store"}:raise ValueError(("unpaired cost",key))
        if len({(r["sha"],r["usage"]["prompt_tokens"]) for r in q.values()})!=1:raise ValueError("prompt mismatch")
        if not all(r["match"] for r in q.values()):raise ValueError("wrong answer")
        if q["cold"]["p_local"] or not q["warm"]["p_local"]:raise ValueError("unexpected P cache")
        if q["cold"]["external"]!=q["warm"]["external"] or q["store"]["external"]>q["warm"]["external"]:raise ValueError("extent")
        if q["store"]["tail"]-q["warm"]["tail"]!=q["warm"]["external"]-q["store"]["external"]:raise ValueError("tail")
    return pairs

def inspect(d,folder):
    groups,routes=index(events(d))
    data=list(map(json.loads,(folder/"raw.jsonl").read_text().splitlines()))
    seeds={}
    results=[]
    for row in data:
        key=row["key"]
        r=routes[key,row["turn"]]
        g=groups[r["tid"]]
        x=parts(r,g)
        if not row["match"] or x["d_local"] or x["d_external"]<=0:raise ValueError(("invalid attempt",key,x["d_local"]))
        if g["D_in"][0]["dp_rank"]!=row["rank"]:raise ValueError("wrong rank")
        if x["d_tail"]+x["d_external"]!=row["usage"]["prompt_tokens"]:raise ValueError("prompt accounting")
        if not row["turn"]:
            if x["p_local"] or not x["hetero"]:raise ValueError("seed not cold")
            seeds[key]=(row,r["tid"])
            continue
        cost=0
        nbytes=0
        if row["way"]!="cold":
            prev,origin=seeds[key]
            if len(g["tier_evict"])!=1 or not g["tier_evict"][0]["removed"]:raise ValueError("no test eviction")
            if row["way"]=="store":
                save=groups[origin]["store_put"][0]
                get=g["store_get"][0]
                retire=g["tier_gc"][0]
                if not (prev["origin"]==origin==get["origin"]==retire["origin"] and get["bytes"]==save["bytes"]==retire["bytes"] and
                    not get["verified"] and get["packets"] and not retire["remaining"] and get["n"]==x["d_external"]):
                    raise ValueError("archive mismatch")
                cost=get["seconds"]*1000
                nbytes=get["bytes"]
        if row["way"]=="store":
            if x["path"]!="store" or g["P_in"] or not cost or not nbytes:raise ValueError("no restore")
        elif not (x["path"]=="pd" and x["hetero"] and len(g["release"])==1 and not g["release"][0]["expired"]):raise ValueError("no handoff")
        results.append(dict(**row,tid=r["tid"],path=x["path"],p_local=x["p_local"],external=x["d_external"],tail=x["d_tail"],
            p_queue=x["p_queue"]*1000,gate=x["gate_wait"]*1000,p_service=x["p_service"]*1000,d_residual=x["d_residual"]*1000,
            ipc=x["ipc"]*1000,load_ms=cost,load_bytes=nbytes,d_batches_ms=sum(v["gpu_ms"]for v in g["D_rank_batch"])))
    n=len(group(results))
    if not len(results)==3*n or not len(data)==5*n:raise ValueError("incomplete probes")
    (folder/"audited.json").write_text(json.dumps(results,indent=1,allow_nan=False))
    print("probes",n,len(data),len(results),flush=True)

async def run(d,folder,sizes):
    folder.mkdir()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=280),read_bufsize=4<<20,
            connector=aiohttp.TCPConnector(force_close=True)) as client:
        for rep in range(2):
            seq=[(c,t)for c in sizes for t in (0,3072,6144)]
            order=("warm","store","cold")
            for c,t in (seq if not rep else reversed(seq)):
                for way in (order if not rep else reversed(order)):
                    await trial(Visit(client),folder,rep,c,t,way)
    data=list(map(json.loads,(folder/"raw.jsonl").read_text().splitlines()))
    await await_retirement(folder,[r["origin"] for r in data if r["origin"]])
    inspect(d,folder)
    (folder/"done").touch()

if __name__=="__main__":
    d=Path(sys.argv[1])
    f=d/sys.argv[2]
    if sys.argv[3]=="audit":inspect(d,f)
    else:asyncio.run(run(d,f,[int(n)for n in sys.argv[3:]]))
