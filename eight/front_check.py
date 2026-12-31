import json
import re
import sys
from pathlib import Path
from collections import Counter
from trace_parts import events,index
from audit import pct

def validate(d,folder,label):
    f=d/folder/(label+".parts.json")
    records=json.loads(f.read_text())["records"]
    groups,_=index(events(d))
    moves=Counter()
    attempts=0
    hits=0
    match=0
    saved=0
    lag=[]
    fallback=[]
    for r in records:
        g=groups[r["tid"]]
        n=r.get("prompt_tokens",r.get("n"))
        rank=r["session"]%4 if "session" in r else int(re.search(r"(\d+)$",r["key"])[1])%4
        if not (len(g["P_in"])==len(g["P_out"])==1 and g["P_in"][0]["cut"]==n):
            raise ValueError(("missing P",r["tid"]))
        published=g["P_out"][0].get("published",True)
        if len(g["release"])!=int(published) or any(t["expired"] for t in g["release"]):
            raise ValueError(("bad release",r["tid"]))
        if r["path"]=="fallback":
            if len(g["D_fallback"])!=1 or g["D_fallback"][0]["published"]!=published:raise ValueError("wrong fallback lease")
            if r["d_external"] or r["hetero"] or r["d_tail"]+r["d_local"]!=n:raise ValueError("unexpected fallback")
            fallback.append(r["tid"])
            continue
        if not published or r["path"]!="first" or r["d_tail"]!=1 or r["d_local"]+r["d_external"]!=n:raise ValueError(("accounting",r["tid"]))
        if r["d_external"]:
            x=r["hetero"]
            if not (x and x["dp_rank"]==rank and x["whole"] and x["n"]==n and x["external"]==r["d_external"]
                    and x["bytes"]>0 and len(g["hetero"])==1 and r["ipc_before_first"]<=.00005):
                raise ValueError(("wrong move",r["tid"]))
            moves[rank]+=1
        elif r["d_local"]!=n:raise ValueError("uncached tail")
        hits+=r["d_local"]>0
        for z in g["hybrid_hit"]:
            attempts+=1
            match+=z["local"]>z["prior"]
            saved+=z["local"]-z["prior"]
        if r.get("first_gap_ms") is not None:lag.append(r["first_gap_ms"])
    if set(moves)!={0,1,2,3}:raise ValueError(("incomplete rank coverage",moves))
    value=dict(n=len(records),paths=dict(Counter(r["path"] for r in records)),moves=dict(moves),hits=hits,
        hybrid_lookups=attempts,additional_hits=match,saved_tokens=saved,first_gap95_ms=pct(lag,95) if lag else None,fallback=fallback)
    f.with_name(label+".front.json").write_text(json.dumps(value,indent=1,allow_nan=False))
    print(label,{k:v for k,v in value.items() if k!="fallback"})

if __name__=="__main__":validate(Path(sys.argv[1]),*sys.argv[2:])
