import json
import time
import uuid
import sys
from pathlib import Path
from urllib.request import urlopen,Request
from trace_parts import events,index,parts
from compare_tokens import query,compare

def prompt(count):
    if count<1:raise ValueError("short pad")
    return "Log follows. Ignore the repeated words.\n"+" row"*count+"\nEnd of log. What is 19 + 23? Reply only with the number."

def call(rank,text,salt,turn):
    rid="bwdiag"+uuid.uuid4().hex
    key=f"edge-{salt}-{rank}"
    headers={"Content-Type":"application/json","X-BW-Variant":"first","X-Session":key,"X-Turn":str(turn)}
    data=dict(model="Qwen4-35B-A3B",temperature=0,return_token_ids=True,max_tokens=24,logprobs=True,top_logprobs=5,
            cache_salt=salt,request_id=rid,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text)])
    with urlopen(Request("http://127.0.0.1:8102/v1/chat/completions",json.dumps(data).encode(),headers),timeout=240) as res:
        x=json.load(res)
        if res.headers["X-BW-Route"]!="first":raise ValueError("unexpected fallback")
    item=x["choices"][0]
    scores=item["logprobs"]["content"]
    if len(x["prompt_token_ids"])!=x["usage"]["prompt_tokens"]:raise ValueError("changed prompt")
    return dict(key=key,turn=turn,rank=rank,text=item["message"]["content"],usage=x["usage"],ids=item["token_ids"],
        tokens=[a["token"] for a in scores],logp=[a["logprob"] for a in scores],top5=scores[0]["top_logprobs"])

def validate(tests,d):
    groups,routes=index(events(d))
    moves=0
    hits=0
    hybrid=0
    for t in tests:
        row=t["actual"]
        z=routes[row["key"],row["turn"]]
        g=groups[z["tid"]]
        v=parts({**z,"first":z["stop"]},g)
        p=t["n"]
        if len(g["release"])!=1 or g["release"][0]["expired"]:raise ValueError("source released late")
        if not (g["P_in"][0]["n"]==g["P_in"][0]["cut"]==p and v["d_tail"]==1 and
                v["d_external"]+v["d_local"]==p and g["D_in"][0]["n"]==p+1):
            raise ValueError(("wrong full handoff",p,v))
        hits+=v["d_local"]>0
        if v["d_external"]:
            move=v["hetero"]
            if not (move and move["dp_rank"]==row["rank"] and move["verified"] and move["n"]==p and
                move["external"]==v["d_external"] and not g["load_invalid"]):
                raise ValueError(("unverified bridge",v))
            moves+=1
        local=g["hybrid_hit"]
        hybrid+=sum(e["local"]>e["prior"] for e in local)
        t["trace"]=dict(tid=z["tid"],local=v["d_local"],external=v["d_external"],tail=v["d_tail"],lookup=local)
    if moves<8 or not hits:raise ValueError(("insufficient coverage",moves,hits))
    return dict(moves=moves,local_hits=hits,divergent_hits=hybrid,matched=sum(x["agreement"]["match"] for x in tests),
        strict=sum(x["agreement"]["passed"] for x in tests),trials=len(tests))

def run(folder):
    seed=query(8100,prompt(100),uuid.uuid4().hex,"first","bwdiag"+uuid.uuid4().hex)
    offset=seed["usage"]["prompt_tokens"]-100
    salts=[uuid.uuid4().hex for _ in range(4)]
    rows=[]
    f=folder/"edge.json"
    if f.exists():raise FileExistsError(f)
    sizes=(527,528,529,1055,1056,1057,1058,1059,1583,1584,1585,2112,2220,2221,2222,2223)
    if json.loads((folder/"manifest.json").read_text())["env"].get("BW_HET_PROFILE")=="mtp":
        sizes+=(3167,3168,3169,3170)
    for i,n in enumerate(sizes):
        rank=i%4
        text=prompt(n-offset)
        base=query(8100,text,uuid.uuid4().hex,"first","bwdiag"+uuid.uuid4().hex)
        result=call(rank,text,salts[rank],i//4)
        agreement=compare(base,result)
        if base["usage"]["prompt_tokens"]!=n or result["usage"]["prompt_tokens"]!=n:raise ValueError(("tokenization",n,base["usage"],result["usage"]))
        if base["ids"][0]!=result["ids"][0] or result["text"].strip(" .\n*")!="42":raise ValueError(("incorrect result",n,result))
        rows.append(dict(n=n,base=base,actual=result,agreement=agreement))
        f.write_text(json.dumps(dict(rows=rows),allow_nan=False))
        print(n,rank,agreement,flush=True)
    time.sleep(.6)
    report=validate(rows,folder)
    f.write_text(json.dumps(dict(rows=rows,summary=report),indent=1,allow_nan=False))
    print(report,flush=True)

if __name__=="__main__":run(Path(sys.argv[1]))
