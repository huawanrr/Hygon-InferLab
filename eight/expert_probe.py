import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import sys
from urllib.request import urlopen,Request
from uuid import uuid4
from trace_parts import events,index

def send(rank):
    tid="a"+uuid4().hex
    headers={"Content-Type":"application/json","X-Data-Parallel-Rank":str(rank)}
    obj=dict(model="Qwen4-35B-A3B",max_tokens=6,temperature=0,cache_salt=tid,request_id="bwmap"+tid,
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content="What is 13+5? Reply only with the number.")],
        kv_transfer_params=dict(do_remote_decode=False,do_remote_prefill=False,bw_eplb_map=tid))
    request=Request("http://127.0.0.1:8101/v1/chat/completions",json.dumps(obj).encode(),headers)
    with urlopen(request,timeout=90) as response:result=json.load(response)
    if "18" not in result["choices"][0]["message"]["content"]:raise ValueError("invalid diagnostic")
    return tid

def aligned(reads):
    stamps=[]
    for r in reads:
        main=[d["step"] for d in r["details"] if d["layers"]==40]
        if len(main)!=1:raise ValueError("missing main model")
        stamps.append(main[0])
    return len(stamps)==4 and len(set(stamps))==1

def main(folder,key):
    out=folder/("expert_"+key+".json")
    if out.exists():raise FileExistsError(out)
    with ThreadPoolExecutor(max_workers=4) as pool:ids=list(pool.map(send,range(4)))
    time.sleep(.6)
    groups,_=index(events(folder))
    reads=[]
    for rank,tid in enumerate(ids):
        g=groups[tid]
        if g["map_failed"]:raise ValueError(g["map_failed"])
        if len(g["expert_map"])!=1:raise ValueError(("map event",rank,tid))
        record=g["expert_map"][0]
        if record["rank"]!=rank or not record["details"]:raise ValueError(("wrong rank",record))
        reads.append(record)
    agreement=len({tuple(sorted(d["sha"]for d in r["details"])) for r in reads})==1
    pending=any(d["pending"] for r in reads for d in r["details"])
    result=dict(agree=agreement,pending=pending,records=reads,aligned=aligned(reads))
    if not agreement and not pending and result["aligned"]:
        with out.with_suffix(".rejected").open("x") as file:json.dump(result,file,indent=1,allow_nan=False)
        raise ValueError("inconsistent expert mapping")
    with out.open("x") as file:json.dump(result,file,indent=1,allow_nan=False)
    print(key,agreement,pending,reads[0]["details"])

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
