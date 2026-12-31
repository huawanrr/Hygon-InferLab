import asyncio
import math
import json
import sys
from collections import defaultdict
from pathlib import Path
import aiohttp
from decode_probe import group
from audit import pct

SIZES=(1,2,4,8,16,32,64)
KEYS=("spec_decode_num_drafts","spec_decode_num_draft_tokens","spec_decode_num_accepted_tokens")

def validate_counts(stats):
    if (set(stats)!=set(KEYS) or any(type(v) not in (float,int) or not math.isfinite(v)
            or v<0 or int(v)!=v for v in stats.values()) or stats[KEYS[2]]>stats[KEYS[1]]):
        raise ValueError("invalid verification counters")
    return stats

def series(lines):
    if not lines.strip():raise ValueError("empty Prometheus response")
    x=defaultdict(dict)
    for line in lines.splitlines():
        if not line.startswith("vllm:spec_decode"):continue
        key,number=line.rsplit(None,1)
        name=key.split("{",1)[0][5:].removesuffix("_total")
        if name not in KEYS:continue
        label=key[len(key.split("{",1)[0]):]
        if label in x[name]:raise ValueError("duplicate Prometheus series")
        x[name][label]=float(number)
    if not x:return {}
    labels=set(x[KEYS[0]])
    if not labels or any(set(x[k])!=labels for k in KEYS):raise ValueError("partial metric series")
    return {q:validate_counts({k:x[k][q] for k in KEYS}) for q in sorted(labels)}

def counters(lines,required=True):
    rows=series(lines)
    if required and not rows:raise ValueError("missing MTP series")
    return validate_counts({k:sum(r[k] for r in rows.values()) for k in KEYS})

async def metrics(client,base):
    async with client.get(base+"/metrics") as req:
        req.raise_for_status()
        return counters(await req.text(),required=False)

def summarize(items):
    out={}
    for c in SIZES:
        reps=[x for x in items if x["n"]==c and x["rep"]>=0]
        if not reps:continue
        m={k:sum(x["delta"][k] for x in reps) for k in KEYS}
        rows=[r for rep in reps for r in rep["rows"]]
        n=m[KEYS[1]]
        out[c]=dict(trials=len(reps),requests=len(rows),metrics=m,
            acceptance=m[KEYS[2]]/n if n else None,scheduled_per_output=n/(48*len(rows)),
            tps=pct([x["aggregate_tps"] for x in reps],50),tpot50=pct([r["tpot_ms"] for r in rows],50),
            tpot99=pct([r["tpot_ms"] for r in rows],99),ttft95=pct([r["ttft"] for r in rows],95))
    return out

def workload_sizes(values):
    sizes=tuple(values)
    if not sizes or not all(type(c) is int and c in SIZES for c in sizes) or tuple(sorted(set(sizes)))!=sizes:
        raise ValueError("expected unique, ascending benchmark concurrency levels")
    return sizes

async def run(folder,label,count,port=8101,dp=4,sizes=SIZES):
    sizes=workload_sizes(sizes)
    if not isinstance(count,int) or count<1:raise ValueError("positive repetition count required")
    manifest=folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes())["env"].get("BW_HET_PROFILE")=="mtp":
        from preflight import authorize
        authorize(folder,max(sizes))
    path=folder/label
    path.mkdir()
    base="http://127.0.0.1:"+str(port)
    items=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),
        connector=aiohttp.TCPConnector(force_close=True),read_bufsize=4<<20) as client:
        for i in range(-1,count):
            for n in sizes if i%2==0 else reversed(sizes):
                before=await metrics(client,base)
                r=await group(client,base,n,dp)
                after=await metrics(client,base)
                delta={k:after[k]-before[k] for k in before}
                if any(v<0 for v in delta.values()) or delta[KEYS[2]]>delta[KEYS[1]]:raise ValueError(delta)
                r.update(rep=i,before=before,after=after,delta=delta)
                with (path/"observations.jsonl").open("a") as log:print(json.dumps(r),file=log)
                items.append(r)
                print(i,n,round(r["aggregate_tps"],2),r["tpot50"],r["tpot99"],list(delta.values()),flush=True)
    stats=summarize(items)
    if set(stats)!=set(sizes) or any(v["trials"]!=count for v in stats.values()):raise ValueError("incomplete sweep")
    (path/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    (path/"done").touch()

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:])))
