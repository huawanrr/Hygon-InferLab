import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
import aiohttp
from decode_probe import valid_tokens
from trace_parts import events,index

def require(ok,reason):
    if not ok:raise ValueError(reason)

def payload(key,anchor):
    from vllm_patches.first_route import supported
    prompt=("Start your answer with def merge_sort(values): and implement a full stable recursive merge sort in Python. "
        "Use explicit loops for merging, without calling sorted or list.sort. Then give a detailed induction proof, "
        "trace every merge for [4, 2, 3, 1, 2], and write six independent unit tests with explanations."
        if anchor else "What is 19 + 23? Return only the number.")
    body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=128 if anchor else 16,ignore_eos=False,
        cache_salt=key,return_token_ids=True,stream=True,stream_options=dict(include_usage=True),
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=prompt)])
    require(supported(body),"unsupported request for first-token route")
    return body

async def one(client,rank,anchor,signal):
    key=uuid.uuid4().hex+"-"+str(rank)
    body=payload(key,anchor)
    headers={"X-Session":key,"X-Turn":"0","X-BW-Variant":"first"}
    ids=[]
    answer=[]
    usage=None
    done=False
    begin=time.monotonic()
    async with client.post("http://127.0.0.1:8102/v1/chat/completions",json=body,headers=headers) as res:
        res.raise_for_status()
        async for line in res.content:
            if not line.startswith(b"data: "):continue
            if line.strip()==b"data: [DONE]":
                done=True
                break
            msg=json.loads(line[6:])
            if msg.get("error"):raise ValueError(msg["error"])
            if msg.get("usage"):usage=msg["usage"]
            for c in msg.get("choices",[]):
                ids.extend(c.get("token_ids") or [])
                answer.append((c.get("delta") or {}).get("content") or "")
                if anchor and len(ids)>=8:signal.set()
    text="".join(answer)
    require(done and usage and usage["completion_tokens"]==len(ids) and valid_tokens(ids,128 if anchor else len(ids)),"bad response")
    require("def " in text and "merge" in text.lower() if anchor else text.strip()=="42","content")
    return dict(key=key,rank=rank,begin=begin,end=time.monotonic(),anchor=anchor,ids=ids,usage=usage,answer=text,request=body)

def select(tid,rank,g,lo,hi):
    src=g[tid]
    require(len(src["D_in"])==1 and src["D_out"] and src["D_rank_batch"][0]["rank"]==rank,"anchor binding")
    return [e["step"] for e in src["draft_commit"]
        if e.get("attribution")=="complete" and e["tid"]==[tid] and e["rank"]==rank and e["reason"]=="join" and
        e["n"]==e["drafts"]==1 and lo<=e["stamp"]<=hi and src["D_in"][0]["stamp"]<=e["stamp"]<=src["D_out"][-1]["stamp"]]

def migration_between(events,stamp,stop):
    return any(e["kind"]=="ep_guard_commit" and stamp<e["stamp"]<stop for e in events)

def classify(d,label,final):
    from candidate_gate import moved
    src=d/label
    config=json.loads((src/"settings.json").read_bytes())
    snap=json.loads((d/config["snapshot"]).read_bytes())
    require(moved(snap,256),"need aligned migrated expert snapshot")
    rows=[json.loads(s) for s in (src/"requests.jsonl").read_bytes().splitlines()]
    require([a["rank"] for a,b in rows]==list(range(4)) and len({r["key"] for pair in rows for r in pair})==8,"rank coverage")
    groups,routes=index(events(d))
    for e in snap["records"]:require(groups[e["tid"]]["expert_map"]==[e],"stale map")
    stamp=max(e["stamp"] for e in snap["records"])
    if final:
        close=json.loads((d/final).read_bytes())
        require(moved(close,256),"bad final snapshot")
        for e in close["records"]:require(groups[e["tid"]]["expert_map"]==[e],"stale final map")
        stop=min(e["stamp"] for e in close["records"])
        require(sorted((e["rank"],v["sha"])for e in close["records"] for v in e["details"])==
            sorted((e["rank"],v["sha"])for e in snap["records"] for v in e["details"]),"map changed during join test")
        require(not migration_between(events(d),stamp,stop),"second migration during probe")
    else:stop=float("inf")
    out=[]
    for a,b in rows:
        i=a["rank"]
        require(a["anchor"] and not b["anchor"] and b["rank"]==(i+1)%4 and valid_tokens(a["ids"],128)
            and "def " in a["answer"] and "merge" in a["answer"].lower() and b["answer"].strip()=="42","wrong overlap")
        ra,rb=(routes[r["key"],0] for r in (a,b))
        for v,rec in ((a,ra),(b,rb)):
            require(v["request"]==payload(v["key"],v["anchor"]) and
                v["usage"]["completion_tokens"]==len(v["ids"]),"wrong join request")
            g=groups[rec["tid"]]
            require(stamp<rec["begin"]<rec["stop"]<stop and rec["path"]=="first" and len(g["draft_import"])==1
                and g["D_rank_batch"][0]["rank"]==v["rank"] and g["draft_join"] and not g["load_invalid"]
                and g["release"] and not g["release"][0]["expired"],"bad handoff")
        require(ra["begin"]<rb["begin"]<ra["stop"],"no overlap")
        steps=select(ra["tid"],i,groups,rb["begin"],rb["stop"])
        out.append(dict(rank=i,tid=ra["tid"],other=rb["tid"],steps=steps))
    return dict(source=config["snapshot"],final=final,pairs=out,ranks=[v["rank"] for v in out if v["steps"]])

async def run(d,label,snapshot):
    from candidate_gate import moved
    from workload import verified
    policy=verified(d)
    require(policy["profile"]=="mtp" and 2<=policy["peak"]<=4,"isolated MTP only")
    require(snapshot.name==str(snapshot) and moved(json.loads((d/snapshot).read_bytes()),256),"no moved experts")
    require(label.isidentifier(),"bad name")
    folder=d/label
    folder.mkdir()
    (folder/"settings.json").write_text(json.dumps(dict(snapshot=str(snapshot))))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90),connector=aiohttp.TCPConnector(force_close=True)) as client:
        for rank in range(4):
            signal=asyncio.Event()
            primary=asyncio.create_task(one(client,rank,True,signal))
            try:
                await asyncio.wait_for(signal.wait(),timeout=30)
                b=await one(client,(rank+1)%4,False,None)
            finally:a=await primary
            with (folder/"requests.jsonl").open("a") as f:print(json.dumps([a,b]),file=f)
            print("overlap",rank,len(a["ids"]),b["answer"].strip(),flush=True)
    await asyncio.sleep(.5)
    print(classify(d,label,None),flush=True)

if __name__=="__main__":
    d,label,args=Path(sys.argv[1]),sys.argv[2],sys.argv[3:]
    if len(args)==2 and args[0]=="verify":
        result=classify(d,label,args[1])
        with (d/label/"audit.json").open("x") as f:json.dump(result,f,indent=1)
        print(result,flush=True)
    elif len(args)==1:asyncio.run(run(d,label,Path(args[0])))
    else:raise ValueError("expected leading snapshot or verify closing snapshot")
