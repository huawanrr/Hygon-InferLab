import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median
from audit import records
from guard_probe import validate_guard
from long_report import pauses
from report import root,load
from tier_audit import run
from trace_parts import events,index
from wake_audit import assess
from route_check import require,check

STAGES=("B1","B4","B5")
OLD="hfinal"

def filehash(f):
    return sha256(f.read_bytes()).hexdigest()

def key(row):
    return row["sid"],row["turn"]

def fixed(d,stage,result,reference):
    p=d/("long_"+stage+".jsonl")
    rows=records(p)
    history=load(p.with_suffix(".history.json"))
    detail={(v["session"],v["turn"]):v for v in history["rows"]}
    require(len(history["rows"])==282 and rows.keys()==detail.keys()==reference.keys(),"history coverage")
    audit=history["audit"]
    require(audit["verified"]==282 and audit["sessions"]==8 and audit["history"]=="fixed"
        and audit["writes"]==audit["verified_waits"]==274,"history verification")
    require(result["paired"]==load(p.with_suffix(".audit.json")) and result["stage"]==stage,"stale paired metrics")
    for k,t in rows.items():
        item=detail[k]
        require(t["history_from"]=="reference" and t["variant"]=="first" and t["interleave"] and
            t["prompt_hash"]==item["prompt_hash"]==reference[k]["prompt_hash"] and
            0<item["request_ids"]<=t["usage"]["prompt_tokens"] and item["history_reply_hash"]==reference[k]["reply_hash"],
            ("unpaired",k))
        if k[1]:
            gap=t["start"]-rows[k[0],k[1]-1]["stop"]
            require(abs(gap-item["gap"])<.0001 and gap+.001>=item["wait"],("tool wait",k))
    salts=set(r["salt"] for r in rows.values())
    require(len(salts)==1 and all(salts),"non-unique run")
    return salts.pop(),pauses(rows)

def guard_audit(rows,grouped,routes):
    controls=[]
    for row in rows:
        tid=row["tid"]
        g=grouped[tid]
        expected=row["phase"]=="ordinary" and routes[tid]["growing"]
        if not expected:
            require(not g["ppd_budget"] and (row["phase"]!="ordinary" or row["path"]!="ppd"),("guard leakage",tid))
            continue
        cap,busy=validate_guard(dict(path=row["path"],usage=dict(prompt_tokens=row["tokens"]),local=row["local"]),g)
        decision=g["ppd_budget"][0]
        controls.append(dict(sid=row["sid"],turn=row["turn"],tid=tid,cap=cap,busy=busy,estimate=decision["estimate"],
            probed=decision["probe"],path=row["path"],local=row["local"],delta=row["tokens"]-row["local"]))
    require(controls and any(x["busy"] for x in controls),"missing busy observations")
    return dict(n=len(controls),busy=sum(v["busy"] for v in controls),budget=sum(bool(v["cap"]) for v in controls),
        probed=sum(v["probed"] for v in controls),ppd=sum(v["path"]=="ppd" for v in controls),
        rerouted=sum(v["path"]=="first" for v in controls),
        oversized=sum(v["path"]=="ppd" and v["delta"]>1024 for v in controls),rows=controls)

def cost_audit(rows,g,new):
    table={key(v):v for v in rows}
    costs=[]
    for v in rows:
        c=v["decision"]
        if not c:continue
        tid=v["tid"]
        original=table[v["sid"],v["visit"]["seed"]]
        retained,=[a for a in g[original["tid"]]["keep"] if a["role"]=="P"]
        p=retained["boundary"]
        n=c["n"]
        actual=g[tid]["P_hit"][-1]["local"] if g[tid]["P_hit"] else None
        require(c["tid"]==tid and n==g[original["tid"]]["store_put"][0]["n"]
            and c["delta"]==v["tokens"]-n and c["limit"]==1024,"incorrect source or length")
        predicted=c.get("p_frontier",n if c["predicted_warm"] else 0)
        if new:
            require(predicted in (0,p) and c["p_tokens"]==v["tokens"]-predicted and
                c["predicted_warm"]==bool(predicted) and c["extra"]==c["delta"],"incorrect P/D boundaries")
        if c["delta"]>1024:require(not v["loaded"] and not c["restore"],"unsafe large wake")
        costs.append(dict(tid=tid,sid=v["sid"],turn=v["turn"],origin=original["tid"],p=p,d=n,delta=c["delta"],
            predicted=predicted,actual=actual,warm=c["predicted_warm"],recommend=c["prediction"],
            restored=v["loaded"],direct=v["path"]=="first"))
    checked=[x for x in costs if x["actual"] is not None]
    different=[x for x in checked if x["p"]-x["d"]==528]
    return dict(n=len(costs),observed=len(checked),actual_warm=sum(t["actual"]>0 for t in checked),
        predicted_warm=sum(v["warm"] for v in costs),misclassified=sum(bool(x["actual"])!=x["warm"] for x in checked),
        exact=sum(x["actual"]==x["predicted"] for x in checked),granularity=len(different),
        mismatch528=sum(x["actual"]!=x["predicted"] for x in different),recommended=sum(x["recommend"] for x in costs),
        loaded=sum(x["restored"] for x in costs),rows=costs)

def evaluate(d,stage,pairs=None):
    ref=records(Path(__file__).with_name("reference.jsonl"))
    label="long_"+stage
    require((d/(label+".done")).is_file(),"unfinished replay")
    result=run(d,label,offline=True)
    salt,stalls=fixed(d,stage,result,ref)
    rows=result["rows"]
    if pairs is None:pairs=index(events(d))
    grouped,routes=pairs
    summary=assess(d,label,grouped,routes)["summary"]
    stats=result["paired"]
    require(stalls["measured"]==stats["n"]==282 and stats["settings"]["gap_scale"]==1 and
        stats["long50k"]==88 and stats["vs_base"]["paired"]==282,
        "incomparable workload")
    counts=result["summary"]["all"]
    require(counts["saved"]==counts["released"]==summary["writes"]==(0 if stage=="B1" else 40) and
            counts["loaded"]==summary["reads"],"missing release")
    by_tid={v["tid"]:v for v in routes.values()}
    require(all(r["tid"] in by_tid for r in rows),"missing router")
    clients=records(d/(label+".jsonl"))
    dual=records(root/"dual/long8.jsonl")
    lengths=[]
    paired=0
    for item in rows:
        k=key(item)
        x=clients[k]
        tid=item["tid"]
        u=x["usage"]
        n=u["completion_tokens"]
        require(0<n<=x["event"]["output_tokens"] and by_tid[tid]["tokens"]==n and
            u["total_tokens"]==u["prompt_tokens"]+n,("usage mismatch",k))
        paired+=n==dual[k]["usage"]["completion_tokens"]
        if n!=x["event"]["output_tokens"]:
            end,=grouped[tid]["D_out"]
            lengths.append(dict(sid=k[0],turn=k[1],tid=tid,n=n,cap=x["event"]["output_tokens"],ok=item["ok"],
                total=u["total_tokens"],computed=end["computed"],reason=x.get("finish_reason")))
        item["output"]=n
    require(paired==stats["vs_base"]["length_matches"],"count of matching output lengths")
    entry=dict(source=d.name,stage=stage,salt=salt,reported=stats,trace=summary,pauses=stalls,paths=counts["paths"],shorter=lengths,
        met_150=stats["ok"]>=150,metadata=filehash(d/"manifest.json"),finish_counts={})
    for x in clients.values():
        reason=x.get("finish_reason") or "unrecorded"
        entry["finish_counts"][reason]=entry["finish_counts"].get(reason,0)+1
    if any(k not in ("stop","length","unrecorded") for k in entry["finish_counts"]):raise ValueError("invalid stop")
    if stage!="B1" and d.name!=OLD:entry["guard"]=guard_audit(rows,grouped,by_tid)
    if stage=="B5":entry["cost"]=cost_audit(rows,grouped,d.name!=OLD)
    return entry,{key(r):r for r in rows}

def pair(a,b,keys):
    left,right=([v[k] for k in sorted(keys)] for v in (a,b))
    require(keys and all(key(x)==key(y) and x["tokens"]==y["tokens"] for x,y in zip(left,right)),"pair identity")
    def stats(rows):
        return dict(ttft50=median(r["ttft"] for r in rows),ok=sum(r["ok"] for r in rows),
            ppd=sum(r["path"]=="ppd" for r in rows),max_tail=max(r["tail"] for r in rows))
    return dict(n=len(keys),before=stats(left),after=stats(right),
        earlier=sum(y["ttft"]<x["ttft"] for x,y in zip(left,right)),
        gained=sum(not x["ok"] and y["ok"] for x,y in zip(left,right)),
        lost=sum(x["ok"] and not y["ok"] for x,y in zip(left,right)))

def completed(d):
    if d.name=="hr5tail":
        require((d/"long_B5.interrupted.json").is_file() and not (d/"long_B5.done").exists(),"missing B5 stop evidence")
        return ("B4",)
    return STAGES

def analyze(name,stages=None):
    d=root/name
    if stages is None:stages=tuple(s for s in STAGES if s=="B1" or s in completed(d))
    require(name!=OLD and tuple(stages) in [STAGES[:k] for k in range(1,4)],"wrong comparison")
    gates={}
    for phase in ("small","short","long"):
        stored=load(d/("r5_"+phase+".json"))
        if phase=="long":require(stored==check(d,phase),"startup gates no longer reproducible")
        require(all(stored[k]==gates[k] for k in gates if k!="phase"),"inconsistent gate sequence")
        gates=stored
    salts=set()
    observed={}
    detail={}
    raw_ids={}
    control=gates.get("yielding",{}).get("control",name)
    shared=control!=name
    plan=[(OLD,stages)]
    if shared:
        from workload import checked_run
        require(checked_run(control).parent==d.parent and control!=OLD and not (d/"long_B1.jsonl").exists()
            and "B1" in stages and gates["yielding"]["candidate"]==name,"invalid external B1 reference")
        plan.append((control,("B1",)))
    plan.append((name,stages[1:] if shared else stages))
    for run_name,active_stages in plan:
        folder=root/run_name
        traces=index(events(folder))
        for stage in active_stages:
            entry,rows=evaluate(folder,stage,traces)
            require(entry["salt"] not in salts,"cache salt collision")
            salts.add(entry["salt"])
            history=load(folder/("long_"+stage+".history.json"))
            ids={(r["session"],r["turn"]):[r["request_ids"],r["reason"],r["history_reply_hash"],r["wait"]] for r in history["rows"]}
            if raw_ids:require(raw_ids==ids,"different inputs or waits")
            raw_ids=ids
            key=run_name+"/"+stage
            observed[key]=entry
            detail[key]=rows
        del traces
    changes={}
    for stage in stages:
        a=detail[OLD+"/"+stage]
        b=detail[(control if stage=="B1" else name)+"/"+stage]
        keys=set(a)
        require(keys==set(b),"key mismatch")
        now=detail[control+"/B1"]
        changes[stage]=dict(all=pair(a,b,keys))
        changes[stage]["external_B1" if shared else "same_build"]=pair(now,b,keys)
        if stage!="B1":
            sub={k for k,r in a.items() if r["phase"]=="ordinary" and r["path"]=="ppd"}
            require(sub and all(a[k]["tail"]>1024 for k in sub),"legacy bypass mismatch")
            changes[stage].update(old_ppd=pair(a,b,sub),other=pair(a,b,keys-sub),keys=[list(k) for k in sorted(sub)])
            changes[stage]["old_ppd_vs_external_B1" if shared else "old_ppd_vs_current_B1"]=pair(now,b,sub)
    common={k for k in detail[OLD+"/B1"] if len({rows[k]["output"] for rows in detail.values()})==1}
    equal={label:dict(n=len(common),ok=sum(rows[k]["ok"] for k in common),
        ttft50=median(rows[k]["ttft"] for k in common),tokens=sum(rows[k]["output"] for k in common),
        good_tokens=sum(rows[k]["output"] for k in common if rows[k]["ok"])) for label,rows in detail.items()}
    return dict(name=name,qualification=gates,metrics=observed,paired=changes,equal_length=equal,
        omitted=[list(k) for k in sorted(detail[OLD+"/B1"].keys()-common)])

def summary(doc):
    for name,r in doc["metrics"].items():
        a=r["reported"]
        print(name,a["ok"],a["good_tps"],a["tpot99"],r["pauses"]["over500"],r["trace"]["reads"],r["trace"]["backpressure"])
        for label in ("guard","cost"):
            if label in r:print(label,{k:v for k,v in r[label].items() if k!="rows"})

def main():
    doc=analyze(sys.argv[1])
    summary(doc)
    output=root/doc["name"]/"routes.audit.json"
    if output.exists():require(load(output)==doc,"stale route analysis")
    else:
        with output.open("x") as f:json.dump(doc,f,allow_nan=False,indent=1)

if __name__=="__main__":main()
