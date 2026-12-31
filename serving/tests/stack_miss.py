import argparse
import asyncio
import json
from pathlib import Path
import uuid

from aiohttp import ClientSession,ClientTimeout
from serving.engine import directory
from serving.config import read_config
from serving.smoke import run_case,traces
from .reuse_probe import example,follow,PAGE


async def main(d,name,rank):
    pair,=read_config(d/"pools.json")
    bridge=Path((d/"bridge").read_text())
    rows=[]
    salt=uuid.uuid4().hex
    data=example(3*PAGE+75)
    async with ClientSession(timeout=ClientTimeout(total=125)) as c:
        with (d/(name+".jsonl")).open("x",encoding="utf8") as out:
            async def send(case,data,mode):
                r=await run_case(c,pair,case,salt,rank,payload=data,controls={"X-BW-Cache":mode})
                print(case,r["route"],r["lane"],r["decision"],r["selected"],r["usage"]["prompt_tokens"],r["rows"][0]["text"],flush=True)
                print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
                rows.append(r)
                assert r["rows"][0]["text"].strip()==("42" if case=="park" else "48")
                return r
            first=await send("park",data,"park")
            marker=bridge/"feedback"/("saved-"+first["tid"]+"-"+str(rank))
            hold=marker.with_suffix(".hidden")
            assert marker.is_file() and not hold.exists()
            marker.rename(hold)
            try:miss=await send("missing_marker",follow(data,first),"wake")
            finally:hold.rename(marker)
            assert miss["decision"]=="archive_unavailable" and miss["selected"]=="0"
            wide=await send("over_limit",follow(data,first,1000),"wake")
            assert wide["decision"]=="archive_suffix"
    for _ in range(40):
        g=traces(d)
        if all(g[r["tid"]]["release"] for r in rows):break
        await asyncio.sleep(.2)
    for row in rows:
        t=g[row["tid"]]
        assert len(t["P_in"])==len(t["D_in"])==len(t["P_out"])==len(t["D_out"])==1
        assert len(t["agent_import"])==1 and not t["release"][0]["expired"]
        assert not t["store_get"] and not t["agent_recompute"] and not t["transfer_error"]
        if row!=first:assert t["agent_decision"][0]["route"]=="pd"
    assert marker.exists()
    with (d/(name+".audit.json")).open("x") as out:
        json.dump([dict(tid=r["tid"],case=r["case"],decision=r["decision"],archive_preserved=True,
                  selected=r["selected"],output=r["rows"][0]["text"],releases=len(g[r["tid"]]["release"])) for r in rows],out,indent=2)
    print("verified",len(rows),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--out",default="miss")
    parser.add_argument("--rank",type=int,default=2,choices=range(4))
    args=parser.parse_args()
    if not args.out.replace("_","").isalnum():raise ValueError("Bad output name")
    asyncio.run(main(directory(args.tag),args.out,args.rank))
