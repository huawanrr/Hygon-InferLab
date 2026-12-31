import argparse
import asyncio
import json
import uuid

from aiohttp import ClientSession,ClientTimeout

from serving.config import read_config
from serving.engine import directory
from serving.smoke import audit,body,request,run_case,traces

COLORS=("RED","BLUE","GREEN","GOLD")


def initial(color):
    prompt=request("cold")["messages"][0]["content"].replace("GREEN",color)
    return body(prompt,max_tokens=10,return_token_ids=True)


def reply(first,response):
    answer=response["rows"][0]["text"]
    return dict(first,messages=[*first["messages"],dict(role="assistant",content=answer),
        dict(role="user",content="Which status is on ticket_107? Output its color only.")])


def verify(rows,g):
    assert len(rows)==12
    by={v["case"]:v for v in rows}
    assert len(by)==len(rows)
    assert {r["rank"] for r in rows}==set(range(4))
    proofs=audit(rows,g)
    assert len(proofs)==8
    measured={p["case"]:p for p in proofs}
    result=[]
    for i,color in enumerate(COLORS):
        old,new,ref=[by[f"{k}{i}"] for k in ("initial","continued","direct")]
        before,after=measured[old["case"]],measured[new["case"]]
        assert old["lane"]=="cold" and new["lane"]=="warm"
        assert old["rank"]==new["rank"]==ref["rank"]==i
        assert old["route"]==new["route"]=="pd-native-output" and ref["route"]=="direct"
        assert all(r["rows"][0]["text"].strip()==color and r["rows"][0]["ids"] for r in (old,new,ref))
        assert new["usage"]["prompt_tokens"]==ref["usage"]["prompt_tokens"]
        assert new["rows"]==ref["rows"]
        assert before["d_local"]==0 and after["d_local"]>=2112
        assert after["bytes"]<before["bytes"] and after["graph"]
        hit,=g[after["tid"]]["hybrid_hit"]
        move,=g[after["tid"]]["hetero"]
        assert hit["local"]==after["d_local"] and hit["external"]==move["external"]
        assert not g[after["tid"]]["agent_invalid_page"]
        result.append(dict(rank=i,answer=color,tokens=ref["rows"][0]["ids"],direct_equal=True,
                           warm=after,external=move["external"]))
    return result


async def run(d):
    pair,=read_config(d/"pools.json")
    env=[(uuid.uuid4().hex,initial(color)) for color in COLORS]
    values=[]
    async with ClientSession(timeout=ClientTimeout(total=90)) as c:
        with (d/"ranks.jsonl").open("x",encoding="utf8") as f:
            async def send(stage,i,data):
                direct=stage=="direct"
                salt=uuid.uuid4().hex if direct else env[i][0]
                r=await run_case(c,pair,f"{stage}{i}",salt,i,direct=direct,payload=data)
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                print(stage,i,r["usage"]["prompt_tokens"],r["rows"][0]["text"],flush=True)
                values.append(r)
                return r
            next_turn=[]
            for i,(_,first) in enumerate(env):
                r=await send("initial",i,first)
                next_turn.append(reply(first,r))
            await asyncio.gather(*(send("continued",i,data) for i,data in enumerate(next_turn)))
            for i,data in enumerate(next_turn):await send("direct",i,data)
    result=verify(values,traces(d))
    with (d/"ranks.audit.json").open("x") as out:json.dump(result,out,indent=1)
    print("verified",[(r["rank"],r["warm"]["d_local"],r["external"]) for r in result],flush=True)


def main():
    if not __debug__:raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    asyncio.run(run(directory(cli.parse_args().tag)))


if __name__=="__main__":main()

