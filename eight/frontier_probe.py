import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path

def assess(d):
    from trace_parts import events,index
    groups,routes=index(events(d))
    records=[json.loads(line) for line in (d/"frontiers.jsonl").read_text().splitlines()]
    pairs=[]
    mtp=json.loads((d/"manifest.json").read_bytes())["env"].get("BW_HET_PROFILE")=="mtp"
    if len(records)!=4 or len({r["sid"] for r in records})!=2:raise ValueError("bad probe count")
    for key in sorted({r["sid"] for r in records}):
        sequence=[r for r in records if r["sid"]==key]
        if [x["turn"] for x in sequence]!=[0,1]:raise ValueError("missing response")
        a,b=sequence
        if a["target"]!=b["target"] or any(t["target"] not in t["answer"] or not t["ids"] for t in sequence):
            raise ValueError("wrong canary")
        before,after=routes[key,0],routes[key,1]
        g,h=groups[before["tid"]],groups[after["tid"]]
        if any(t[k] for t in (g,h) for k in ("transfer_error","load_invalid","store_failed")):
            raise ValueError("failed transfer")
        if before["path"]!="first" or before["tid"]!=a["origin"]:raise ValueError("missing origin")
        saved,=g["store_put"]
        kept,=[e for e in g["keep"] if e["role"]=="P"]
        retired,=h["tier_gc"]
        prediction,=h["tier_cost"]
        if retired["origin"]!=before["tid"] or retired["remaining"] or retired["bytes"]!=saved["bytes"] or not saved["bytes"]:
            raise ValueError("incorrect reclamation")
        p=kept["boundary"]
        n=saved["n"]
        replay=p-528 if mtp else p
        if not (n>0 and n==a["n"]//1056*1056 and p==a["n"]//528*528 and prediction["n"]==n and
            prediction["p_frontier"]==replay and prediction["predicted_warm"] and prediction["p_tokens"]==b["n"]-replay
            and prediction["extra"]==b["n"]-n==prediction["delta"]):
            raise ValueError(("wrong estimate",p,n,prediction))
        if after["path"]!="first" or prediction["delta"]<=1024 or prediction["restore"] or h["store_get"] or h["tier_evict"]:
            raise ValueError("oversized restore")
        if not h["P_hit"] or h["P_hit"][-1]["local"]!=replay:raise ValueError("actual P prefix differs from estimate")
        pairs.append(dict(seed=before["tid"],wake=after["tid"],p_boundary=p,d_boundary=n,actual=h["P_hit"][-1]["local"],
            p_work=prediction["p_tokens"],d_work=prediction["extra"],released=saved["bytes"]))
    if {v["p_boundary"]-v["d_boundary"] for v in pairs}!={0,528}:raise ValueError("missing granularity")
    return pairs

async def run(d):
    import aiohttp
    from idle import await_retirement
    from verify_server import build_long_code_context
    from run_live_agent_bench import make_code_block
    path=d/"frontiers.jsonl"
    path.touch(exist_ok=False,mode=0o600)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as client:
        for i,k in enumerate((0,8700)):
            target=f"X-HGU-{1910+i}"
            sid=uuid.uuid4().hex+"-"+str(i)
            note="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
            text=build_long_code_context(17000,target)+note
            if k:text+="\n"+make_code_block(800+i,k)+note
            for turn in range(2):
                if turn:text+="\n"+make_code_block(820+i,6800)+note
                headers={"X-BW-Trajectory":"1","X-BW-Archive":"async-check","X-BW-Stage":"B5","X-BW-Variant":"first",
                    "X-Session":sid,"X-Turn":str(turn),"X-BW-Policy":"restore" if turn else "save"}
                body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=32,return_token_ids=True,cache_salt=sid,
                    chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
                async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=body,headers=headers) as r:
                    r.raise_for_status()
                    reply=await r.json()
                    choice=reply["choices"][0]
                    row=dict(sid=sid,turn=turn,target=target,origin=r.headers.get("X-BW-Snapshot"),
                        n=reply["usage"]["prompt_tokens"],prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
                        answer=choice["message"]["content"],ids=choice["token_ids"])
                with path.open("a") as stream:print(json.dumps(row),file=stream)
                if not turn:
                    origin=row["origin"]
                    if not origin:raise ValueError("missing receipt")
                    await asyncio.sleep(2)
            await await_retirement(path,[origin])
    result=assess(d)
    path.with_suffix(".audit.json").write_text(json.dumps(result,indent=1))
    print("frontier pairs",result)

if __name__=="__main__":asyncio.run(run(Path(sys.argv[1])))
