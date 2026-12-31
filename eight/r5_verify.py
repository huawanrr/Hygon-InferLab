import json
import sys
from pathlib import Path

base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/k) for k in ("eight",".","scripts/bench","benchmarks/trace_replayer")]
from graph_audit import audit
from lifetime import audit as lifecycle
from report import load,root
from route_check import require
from route_report import analyze
from window_report import combined,check_sweep,SIZES

def quality(d):
    data=audit(d)
    results={"complete":data["complete"],"answers":sum(sum(q["answers"]) for q in data["rows"])}
    for k in ("graph","direct"):
        group=[x[k] for x in data["rows"]]
        results[k]=dict(same=sum(t["same"] for t in group),strict=sum(t["strict"] for t in group),
            drift=[t["prefix_logp_max"] for t in group],first_diff=[t["first_diff"] for t in group])
    trials=load(d/"first_answers/summary.json")
    results["repeat"]={k:dict(same=sum(q["pairs"][k]["same"] for q in trials),
        strict=sum(q["pairs"][k]["strict"] for q in trials)) for k in ("direct__repeat","pd__pd_repeat")}
    return results

def candidates(sample,pos):
    if pos>=len(sample["ids"]):
        require(pos==len(sample["ids"]),"fork outside output")
        return dict(ended=True)
    choices=sample["candidates"][pos] if "candidates" in sample else sample["top5"]
    require(choices and pos>=0 and ("candidates" in sample or pos==0),"missing top tokens")
    selected=sample["logp"][pos]
    ordered=sorted(choices,key=lambda c:-c["logprob"])
    require(len(ordered)>=2 and any(abs(selected-v["logprob"])<1e-5 for v in ordered),"selected token absent")
    return dict(id=sample["ids"][pos],selected=selected,lead=ordered[0]["logprob"]-ordered[1]["logprob"],
        tokens=[c["token"] for c in ordered[:5]],logprobs=[c["logprob"] for c in ordered[:5]])

def differences(d):
    from answer_check import first_difference
    out=[]
    for k,v in enumerate(load(d/"graph_pair/summary.json")):
        left=load(d/"graph_pair"/f"{k}_graph.json")
        for field,target in (("graph","eager"),("direct","direct")):
            right=load(d/"graph_pair"/f"{k}_{target}.json")
            result=first_difference(left,right)
            require(result==v[field] and left["input_hash"]==right["input_hash"],"changed quality comparison")
            if result["same"]:continue
            pos=result["first_diff"]
            require(pos is not None and left["ids"][:pos]==right["ids"][:pos] and
                left["ids"][pos:pos+1]!=right["ids"][pos:pos+1],"bad fork")
            out.append(dict(question=k,against=target,position=pos+1,
                graph=candidates(left,pos),other=candidates(right,pos)))
    return out

def platform(d):
    a=load(d/"roct.json")
    p=a["hip_probe"]
    require(a["runtime"]==a["actual"]["8100"]==a["actual"]["8101"]==p["hsa"] and
        p["devices"]==8 and p["rc"]==0 and not p["torch"] and not p["vllm"],"not an isolated HIP test")
    require(a["hip_warning"]>=1 and a["rocminfo_warning"]>=1 and a["status"]["check_version_line435"] and
        a["kernel"]==a["hal"].split()[0] and len(a["files"])==3 and
        all(v["matches_hal_manifest"] for v in a["files"].values()),"HAL reproduction mismatch")
    history={}
    for name in ("dual","duallive"):
        case=load(root/name/"isolated_8101.json")[3]
        x,y=case["first"],case["repeat"]
        require((x["text"]==y["text"] and x["ids"]==y["ids"])==case["equal"],"stale repeat")
        history[name]=[dict(text=v["text"],first=candidates(v,0)) for v in (x,y)]
    return dict(repeat=history,hal=a["hal"],kernel=a["kernel"],hip=a["hip"],driver_warning=a["warning"])

def cpu(d):
    v=load(d/"checks.json")
    from hashlib import sha256
    manifest=d/"manifest.json"
    require(v["manifest"]==sha256(manifest.read_bytes()).hexdigest() and v["passed"]>0 and not v.get("failed"),"CPU revision")
    r=v["gate"]
    require(r["backend"]=="gloo" and r["device"]=="cpu" and r["proposal"]=="counter" and
        [a["rank"] for a in r["ranks"]]==list(range(4)) and all(a["resumes"]==4 and
        a["calls"]==[1,2,4,5,6,8,9,10,12,16] for a in r["ranks"]),"mock DP gate")
    return dict(passed=v["passed"],warnings=v["warnings"],resumes=[s["resumes"] for s in r["ranks"]])

def retired(d):
    from source_check import compare
    stored=compare(root/"snapshots"/("source_"+d.name))
    require(stored["stopped"],"service not retired")
    life=load(d/"lifetime_final.json")
    require(life["clear"] and life["ready"] and all(life[k]==v for k,v in lifecycle(d).items()),"core release")
    return {k:stored[k] for k in ("identity","count","profile","stages")}

def placement(d,stages):
    out={}
    for label in stages:
        rows=load(d/("numa_"+label+".json"))
        rows=sorted(rows,key=lambda x:x["rank"])
        require([(r["rank"],r["node"])for r in rows]==list(enumerate([2,2,5,5])) and
            all(r["bound"] and r["observed"] and r["ratio"]==1 for r in rows),"incorrect NUMA placement")
        out[label]=[sum(s["resident_mib"] for s in x["segments"])for x in rows]
    return out

def matching(runs):
    from audit import records,good
    from route_report import completed
    tables={}
    inputs=None
    salts=set()
    for run in runs:
        for stage in completed(run):
            key=run.name+"/"+stage
            table=records(run/("long_"+stage+".jsonl"))
            pairs={k:(x["prompt_hash"],x["usage"]["prompt_tokens"],x["max_tokens"] if "max_tokens" in x else x["event"]["output_tokens"]) for k,x in table.items()}
            if inputs is None:inputs=pairs
            require(len(table)==282 and pairs==inputs,"unpaired long input")
            salt={v["salt"] for v in table.values()}
            require(len(salt)==1 and not salt.intersection(salts),"cache salt reused")
            salts.update(salt)
            tables[key]=table
    common={k for k in inputs if len({v[k]["usage"]["completion_tokens"] for v in tables.values()})==1}
    require(common,"no length-matched subset")
    return dict(count=len(common),excluded=[list(k) for k in sorted(inputs.keys()-common)],
        requests={label:sum(good(rows[k]) for k in common) for label,rows in tables.items()},
        good_tokens={label:sum(rows[k]["usage"]["completion_tokens"] for k in common if good(rows[k])) for label,rows in tables.items()})

def verify_interrupted(d):
    from hashlib import sha256
    from trace_parts import events,index
    v=load(d/"long_B5.interrupted.json")
    check_files={p.name:sha256(p.read_bytes()).hexdigest() for p in d.glob("long_B5.jsonl*") if p.is_file()}
    rows=(d/"long_B5.jsonl").read_bytes().splitlines()
    require(v["exclude"] and v["status"]=="stopped_by_request" and v["stage"]=="B5" and
        v["complete_rows"]==len(rows)<282 and check_files==v["files"] and not (d/"long_B5.done").exists()
        and all(json.loads(z)["stage"]=="B5" for z in rows),"invalid partial run")
    g,_=index(events(d))
    for rec in v["cleanup"]:
        t=rec["cancel"]["tid"]
        require(g[t]["tier_cancel"]==[rec["cancel"]] and g[t]["tier_gc"]==[rec["retired"]]
            and rec["origin"]==rec["cancel"]["origin"]==rec["retired"]["origin"] and not rec["retired"]["remaining"]
            and rec["retired"]["bytes"]==g[rec["origin"]]["store_put"][0]["bytes"],"partial cleanup")
    return v

def frontiers(previous,repaired):
    from frontier_probe import assess
    from trace_parts import events,index
    corrected=assess(repaired)
    require(corrected==load(repaired/"frontiers.audit.json"),"corrected frontier record")
    groups,routes=index(events(previous))
    def rows(d):
        entries=[json.loads(line) for line in (d/"frontiers.jsonl").read_text().splitlines()]
        require(len(entries)==4 and [x["turn"] for x in entries]==[0,1,0,1],"frontier trials")
        return entries
    old,new=rows(previous),rows(repaired)
    require(all((a["prompt_hash"],a["n"],a["target"])==(b["prompt_hash"],b["n"],b["target"])
        and a["target"] in a["answer"] and b["target"] in b["answer"] for a,b in zip(old,new)),"misaligned inputs")
    old_estimates=[]
    for trial in old[1::2]:
        h=groups[routes[trial["sid"],1]["tid"]]
        prediction,=h["tier_cost"]
        actual=h["P_hit"][-1]["local"]
        expected=prediction["p_frontier"]
        current,=[p for p in corrected if p["p_boundary"]==expected]
        require(actual==expected-528==current["actual"] and not prediction["restore"] and not h["store_get"]
                and prediction["p_tokens"]+528==trial["n"]-actual==current["p_work"],"old MTP lookahead")
        old_estimates.append(dict(estimated=expected,actual=actual,old_work=prediction["p_tokens"],new_work=current["p_work"]))
    return dict(previous=old_estimates,corrected=corrected,tests=cpu(repaired),sources=retired(repaired),
                numa=placement(repaired,["check","final"]))

def verify():
    from schedule_audit import check
    from prefetch_audit import previous
    from tail_probe import decision
    from route_report import STAGES
    from checkpoint_probe import archival,inspect
    d=root/"hr5guard"
    extended=root/"hr5tail"
    core=[d,extended]
    proof=decision(d,extended)
    require(proof==load(extended/"tail/compare.json") and proof["eligible"],"pilot did not pass")
    schedules={}
    historical={}
    for p in core:
        routes=analyze(p.name)
        require(routes==load(p/"routes.audit.json"),"route report changed")
        detailed=check(p)
        historical[p.name]=archival(p,detailed)
        schedules[p.name]={k:v["summary"] for k,v in detailed.items()}
    common=matching([root/"hfinal",*core])
    raw=check_sweep(d,SIZES,False)
    windows=combined()
    require(windows==load(root/"hr5native/windows.audit.json"),"window report changed")
    v=[*core,root/"hr5native",root/"hr5low"]
    out=dict(quality={p.name:quality(p) for p in v},roct=platform(d),core=raw,tests={p.name:cpu(p) for p in v},
        lifecycle={p.name:retired(p) for p in v},placement={p.name:placement(p,[*STAGES,"final"] if p==d else ["B4","final"] if p==extended else ["final"]) for p in v},
        tail=proof,scheduling=schedules,paired=common)
    out["prefetch"]={p.name:previous(p) for p in core}
    out["interrupted"]=verify_interrupted(extended)
    out["mtp_frontier"]=frontiers(root/"hr5low",root/"hr5reserve")
    out["boundary"]=dict(historical=historical,paired=inspect(root/"hr5native",d))
    out["forks"]={p.name:differences(p) for p in [root/"hclean",root/"hfp32",*v]}
    return out

if __name__=="__main__":
    data=verify()
    dest=root/"r5_summary.json"
    if sys.argv[1:]==["--write"]:
        with dest.open("x") as f:json.dump(data,f,indent=1,allow_nan=False)
    elif sys.argv[1:]:raise ValueError("unknown arguments")
    require(load(dest)==data,"summary mismatch")
    print("R5 verified",data["tests"],data["quality"]["hr5guard"])
