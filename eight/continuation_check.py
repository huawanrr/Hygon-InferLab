import os
import sys
import uuid
import json
import urllib.request
from hashlib import sha256
from pathlib import Path
from collections import Counter
from compare_tokens import compare
from run_live_agent_bench import build_sessions
from trace_parts import events,index

def query(port,item,salt,variant):
    t=item["turn"]
    text=item["prompt"]
    headers={"Content-Type":"application/json","X-BW-Variant":variant,"X-Turn":str(t),"X-Session":salt+"-0"}
    if port==8102 and os.getenv("BW_POLICY"):headers["X-BW-Policy"]=os.environ["BW_POLICY"]
    payload=dict(model="Qwen4-35B-A3B",messages=[dict(role="user",content=text)],max_tokens=32,
        temperature=0,chat_template_kwargs=dict(enable_thinking=False),stream=True,stream_options=dict(include_usage=True),
        return_token_ids=True,logprobs=True,top_logprobs=5,cache_salt=salt,request_id="bwdiag"+str(t)+uuid.uuid4().hex)
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(payload).encode(),headers)
    done=0
    texts=[]
    finish=[]
    counters=[]
    seen=set()
    ids=[]
    items=[]
    with urllib.request.urlopen(req,timeout=225) as r:
        for buf in r:
            if not buf.startswith(b"data: "):continue
            if buf.strip()==b"data: [DONE]":
                done+=1
                continue
            event=json.loads(buf[6:])
            if event.get("error") or done:raise ValueError("invalid SSE")
            seen.add(event["id"])
            if event.get("usage"):counters.append(event["usage"])
            for c in event["choices"]:
                if c.get("finish_reason"):finish.append(c["finish_reason"])
                texts.append((c.get("delta") or {}).get("content") or "")
                ids.extend(c.get("token_ids") or [])
                items.extend((c.get("logprobs") or {}).get("content") or [])
    if done!=1 or not ids or len(seen)!=1 or len(finish)!=1 or len(counters)!=1 or not len(ids)==len(items)==counters[0]["completion_tokens"]:
        raise ValueError(("missing stream data",done,len(seen),len(finish),len(counters),len(ids),len(items)))
    return dict(ids=ids,text="".join(texts),logp=[i["logprob"] for i in items],tokens=[i["token"] for i in items],
        top5=items[0]["top_logprobs"],finish=finish[0],usage=counters[0])

def main(folder,variant,label):
    path=folder/(label+".json")
    if path.exists():raise FileExistsError(path)
    rows=[]
    settings={"model":"Qwen4-35B-A3B","temperature":0,"max_tokens":32,"seed":42,"variant":variant}
    salts={x:uuid.uuid4().hex for x in ("d","repeat","pd")}
    turns=build_sessions(1,8,8000,1600,.125,42)[0]
    for item in turns:
        a,b,c=(query(port,item,salts[which],variant) for which,port in (("d",8101),("repeat",8101),("pd",8102)))
        record=dict(turn=item["turn"],reset=item["is_break"],input_hash=sha256(item["prompt"].encode()).hexdigest(),
            direct=a,repeat=b,pd=c,direct_repeat=compare(a,b),direct_pd=compare(a,c),
            accounting=all(a["usage"][k]==b["usage"][k]==c["usage"][k] for k in ("prompt_tokens","completion_tokens","total_tokens")))
        rows.append(record)
        print(item["turn"],item["is_break"],record["direct_pd"],record["direct_repeat"],flush=True)
        path.write_text(json.dumps(dict(settings=settings,rows=rows),indent=2))
    grouped,routes=index(events(folder))
    for r in rows:
        e=routes[salts["pd"]+"-0",r["turn"]]
        g=grouped[e["tid"]]
        r["transfer"]=dict(tid=e["tid"],path=e["path"],local=g["D_hit"][-1]["local"],external=g["D_alloc"][0]["external"],
            p_local=g["P_hit"][-1]["local"] if g["P_hit"] else None,ranks=sorted({t["rank"] for t in g["IPC"]}))
    info=dict(n=len(rows),paths=dict(Counter(r["transfer"]["path"] for r in rows)),same=sum(r["direct_pd"]["match"] for r in rows),
        strict=sum(r["direct_pd"]["passed"] for r in rows),repeat=sum(r["direct_repeat"]["passed"] for r in rows),
        usage=sum(r["accounting"] for r in rows),max_difference=max((r["direct_pd"]["max_abs_logp"] for r in rows if r["direct_pd"]["match"]),default=None))
    path.write_text(json.dumps(dict(settings=settings,rows=rows,summary=info),indent=2,allow_nan=False))
    print(info,flush=True)

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
