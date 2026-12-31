import argparse
import asyncio
import json
import uuid

from aiohttp import ClientSession,ClientTimeout
from serving.config import read_config
from serving.engine import directory
from serving.gateway import RENDER
from serving.smoke import audit,body,run_case,request,traces

PAGE=1056
ORDER=["aligned","repeat","history","isolated","short","extend","multi"]


def example(size):
    return body(" data"*size+"\nWhat is six times seven? Reply with just the digits.",
                max_tokens=10,return_token_ids=True)


async def sized(client,pair):
    size=3*PAGE-32
    for _ in range(4):
        data=example(size)
        async with client.post(pair.d+RENDER,json=data,headers=pair.headers()) as response:
            if response.status!=200:raise RuntimeError(("render",response.status))
            n=len((await response.json())["token_ids"])
        if n==3*PAGE+1:return data
        size+=3*PAGE+1-n
        if not 0<size<5000:break
    raise RuntimeError("Cannot form an exact D page")


def follow(data,row,amount=0):
    answer=row["rows"][0]["text"]
    return dict(data,messages=[*data["messages"],dict(role="assistant",content=answer),
        dict(role="user",content=" log"*amount+"\nWhat is six times eight? Reply with just the digits.")])


def check(results,events):
    assert [r["case"] for r in results]==ORDER
    proofs=audit(results,events)
    assert len(proofs)==6
    by={r["case"]:r for r in results}
    for name,r in by.items():
        if name=="multi":
            assert r["route"]=="native" and not events.get(r["tid"])
            continue
        item,=r["rows"]
        expected="48" if name in ("history","isolated","extend") else "42"
        assert r["route"]=="pd-native-output" and item["text"].strip()==expected and item["ids"]
    one,two,history,isolated,short,extend=proofs
    assert one["prompt"]==two["prompt"]==3*PAGE+1
    assert one["d_local"]==one["p_local"]==0
    assert two["d_local"]>=PAGE*2 and two["bytes"]<one["bytes"]
    assert by["repeat"]["rows"]==by["aligned"]["rows"]
    assert history["prompt"]==isolated["prompt"]>3*PAGE+1
    assert history["rank"]==isolated["rank"]==one["rank"]==two["rank"]==1
    assert history["d_local"]>=2*PAGE and isolated["d_local"]==isolated["p_local"]==0
    assert by["history"]["rows"]==by["isolated"]["rows"] and history["bytes"]<isolated["bytes"]
    assert by["history"]["lane"]=="warm" and by["isolated"]["lane"]=="cold"
    assert short["prompt"]<545 and extend["prompt"]>PAGE and short["rank"]==extend["rank"]==2
    assert by["extend"]["lane"]=="warm" and by["extend"]["estimate"]=="0"
    assert extend["d_local"]==0
    return proofs


async def exercise(d):
    pair,=read_config(d/"pools.json")
    salts=[uuid.uuid4().hex for _ in range(4)]
    results=[]
    async with ClientSession(timeout=ClientTimeout(total=90)) as c:
        with (d/"reuse.jsonl").open("x",encoding="utf8") as out:
            async def send(case,payload,rank,idx):
                r=await run_case(c,pair,case,salts[idx],rank,payload=payload)
                print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
                results.append(r)
                print("case",case,rank,r["lane"],r["usage"]["prompt_tokens"],repr(r["rows"][0]["text"]),flush=True)
                return r
            data=await sized(c,pair)
            a=await send("aligned",data,1,0)
            await send("repeat",data,1,0)
            history=follow(data,a)
            await send("history",history,1,0)
            await send("isolated",history,1,1)
            start=request("plain")
            first=await send("short",start,2,2)
            await send("extend",follow(start,first,1100),2,2)
            await send("multi",request("multi"),3,3)
    for _ in range(50):
        events=traces(d)
        if all(events[r["tid"]]["release"] for r in results[:-1]):break
        await asyncio.sleep(.1)
    report=check(results,events)
    with (d/"reuse.audit.json").open("x") as out:json.dump(report,out,indent=1)
    print("verified",[(r["case"],r["d_local"],r["bytes"]) for r in report],flush=True)


def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    args=cli.parse_args()
    asyncio.run(exercise(directory(args.tag)))


if __name__=="__main__":main()

