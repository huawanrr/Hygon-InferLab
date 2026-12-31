import json
import sys
from pathlib import Path
from collections import Counter
from trace_parts import events,index
from audit import pct

def check(d,label):
    grouped,routes=index(events(d))
    records=[]
    by_turn={}
    p=d/label
    data=json.loads(p.read_text())
    if "rows" in data:
        records=[dict(tid=x["transfer"]["tid"],turn=x["turn"],is_break=x["reset"],prompt=x["pd"]["usage"]["prompt_tokens"]) for x in data["rows"]]
    else:
        records=[dict(tid=x["tid"],turn=x["turn"],is_break=x.get("is_break",x.get("compact",False)),prompt=x.get("n",x.get("prompt_tokens"))) for x in data["records"]]
    if not records or len(set(r["tid"] for r in records))!=len(records):raise ValueError("incomplete run")
    out=[]
    for r in records:
        g=grouped[r["tid"]]
        n=r["prompt"]
        local=g["D_hit"][-1]["local"]
        external=g["D_alloc"][0]["external"]
        observed=g["hybrid_hit"]
        if local+external!=n-1 or g["P_hit"][-1]["n"]!=n-1:raise ValueError(("not one tail",r))
        if observed:
            state=observed[-1]
            if state["local"]!=local or state["expected"]!=external:raise ValueError("lookup mismatch")
            prior=state["prior"]
        else:prior=local
        if external:
            if len(g["hybrid_alloc"])!=1:raise ValueError("missing remote state")
            event=g["hybrid_alloc"][0]
            if local!=event["local"] or external!=event["external"]:raise ValueError("allocation mismatch")
            if sorted(e["rank"] for e in g["IPC"])!=[0,1,2,3]:raise ValueError("expected a single transfer per rank")
        if r["turn"] and not r["is_break"]:kind="follow"
        else:kind="rewrite" if r["turn"] else "new"
        out.append(dict(**r,kind=kind,local=local,external=external,agreed=prior,extra=local-prior,
            p_local=g["P_hit"][-1]["local"],digest=len(g["digest"]),ranks=len(g["IPC"])))
    groups={}
    for k in ["all","follow","rewrite","new"]:
        v=[x for x in out if x["kind"]==k or k=="all"]
        if not v:continue
        prompt=sum(r["prompt"] for r in v)
        totals={field:sum(r[field] for r in v) for field in ("local","external","agreed","extra","p_local")}
        groups[k]=dict(n=len(v),prompt=prompt,**totals,diverged=sum(x["extra"]>0 for x in v),
            checks=sum(x["digest"]==4 for x in v),fraction=totals["local"]/prompt,
            external50=pct([x["external"] for x in v],50),local50=pct([x["local"] for x in v],50))
    target=p.with_name(p.name.removesuffix(".json").removesuffix(".parts")+".tail.json")
    target.write_text(json.dumps(dict(groups=groups,rows=out),indent=2))
    print(label,groups.get("follow"),flush=True)

if __name__=="__main__":
    for name in sys.argv[2:]:check(Path(sys.argv[1]),name)
