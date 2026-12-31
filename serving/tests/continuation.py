import argparse
import asyncio
from hashlib import sha256
import json
import uuid

from aiohttp import ClientSession,ClientTimeout
from serving.config import read_config
from serving.engine import directory
from serving.smoke import audit,run_case,traces
from .ranks import COLORS,initial,reply


def evaluate(rows,g):
    assert len(rows)==8
    cases={r["case"]:r for r in rows}
    assert len(cases)==len(rows)
    proof=audit(rows,g)
    assert len(proof)==8
    by={p["case"]:p for p in proof}
    result=[]
    for i,color in enumerate(COLORS):
        seed,continuation=cases[f"initial{i}"],cases[f"continued{i}"]
        assert seed["rank"]==continuation["rank"]==i
        assert seed["lane"]=="cold" and continuation["lane"]=="warm"
        assert seed["salt_hash"]==continuation["salt_hash"]
        assert all(r["rows"][0]["text"].strip()==color for r in (seed,continuation))
        assert continuation["stream"] and 0<continuation["ttft"]<=continuation["elapsed"]
        cold=by[seed["case"]]
        warm=by[continuation["case"]]
        assert cold["p_local"]==cold["d_local"]==0
        assert warm["p_local"]>0 and warm["d_local"]>=2112 and warm["bytes"]<cold["bytes"]
        tid=warm["tid"]
        t=g[tid]
        assert not t["agent_invalid_page"] and not t["agent_recompute"]
        start,=t["P_in"]
        stop,=t["P_out"]
        arrive,=t["D_in"]
        transfer,=t["hetero"]
        join,=t["agent_join"]
        ack,=t["release"]
        end,=t["D_out"]
        assert start["stamp"]<=stop["stamp"]<=arrive["stamp"]<=join["stamp"]<=end["stamp"]
        assert ack["stamp"]>=stop["stamp"] and not ack["expired"]
        batches=[dict(step=b["step"],counts=b["counts"],gpu_ms=round(b["gpu_ms"],3)) for b in t["P_batch"]]
        assert batches and sum(warm["p_steps"])+warm["p_local"]==warm["prompt"]-1
        result.append(dict(rank=i,tid=tid,answer=color,salt_hash=seed["salt_hash"],prompt=warm["prompt"],
                        p_local=warm["p_local"],d_local=warm["d_local"],external=transfer["external"],
                        bytes=transfer["bytes"],p_batches=batches,ttft_ms=round(continuation["ttft"]*1000,3),
                        elapsed_ms=round(continuation["elapsed"]*1000,3),
                        p_ms=round((stop["stamp"]-start["stamp"])*1000,3),
                        handoff_ms=round((join["stamp"]-stop["stamp"])*1000,3),
                        copy_ms=round(transfer["copy_ms"],3)))
    assert len({r["salt_hash"] for r in result})==4
    return result


async def run(d,name):
    pair,=read_config(d/"pools.json")
    salts=[uuid.uuid4().hex for _ in COLORS]
    samples=[]
    async with ClientSession(timeout=ClientTimeout(total=100)) as client:
        with (d/(name+".jsonl")).open("x",encoding="utf8") as log:
            async def send(case,i,data):
                sample=await run_case(client,pair,case+str(i),salts[i],i,payload=data)
                sample["salt_hash"]=sha256(salts[i].encode()).hexdigest()
                print(json.dumps(sample,ensure_ascii=False),file=log,flush=True)
                print(case,i,sample["lane"],sample["usage"]["prompt_tokens"],sample["ttft"],
                      sample["elapsed"],repr(sample["rows"][0]["text"]),flush=True)
                samples.append(sample)
                return sample
            turns=[]
            for i,color in enumerate(COLORS):
                data=initial(color)
                r=await send("initial",i,data)
                if r["rows"][0]["text"].strip()!=color:raise ValueError(i)
                turns.append(dict(reply(data,r),stream=True))
            await asyncio.gather(*(send("continued",i,data) for i,data in enumerate(turns)))
    for _ in range(50):
        g=traces(d)
        if all(g[s["tid"]]["release"] and g[s["tid"]]["D_out"] for s in samples):break
        await asyncio.sleep(.1)
    results=evaluate(samples,g)
    with (d/(name+".audit.json")).open("x") as out:json.dump(results,out,indent=1)
    print("verified",[(r["rank"],r["ttft_ms"],r["p_ms"],r["d_local"]) for r in results],flush=True)


def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("name",choices=("first","second"))
    args=parser.parse_args()
    asyncio.run(run(directory(args.tag),args.name))


if __name__=="__main__":main()

