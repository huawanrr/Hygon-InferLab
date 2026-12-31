from collections import Counter,defaultdict
import json
import math
from statistics import median
from pathlib import Path
from decode_probe import valid_tokens
from sweep import KEYS,SIZES,summarize,validate_counts,workload_sizes
from audit import pct
from report import root,load
from trace_parts import events,index
from workload import verified
from candidate_gate import moved
from route_check import require
from source_check import compare

def check_sweep(d,sizes,mtp,label="sweep"):
    sizes=workload_sizes(sizes)
    folder=d/label
    require((folder/"done").is_file(),"missing benchmark")
    raw=[json.loads(s) for s in (folder/"observations.jsonl").read_bytes().splitlines()]
    expected=[(i,n) for i in range(-1,3) for n in (sizes if i%2==0 else reversed(sizes))]
    require([(r["rep"],r["n"]) for r in raw]==expected,"incomplete sweep")
    for r in raw:
        n=r["n"]
        require(r["dp"]==4 and [v["i"] for v in r["rows"]]==list(range(n)) and
            r["wall"]>0 and math.isclose(n*48/r["wall"],r["aggregate_tps"]),"throughput mismatch")
        for v in r["rows"]:
            times=v["times"]
            require(valid_tokens(v["ids"]) and v["usage"]["completion_tokens"]==48 and
                0<times[0]==v["ttft"]<=times[-1]<=v["elapsed"]<=r["wall"] and
                all(a<=b for a,b in zip(times,times[1:])) and
                math.isclose((times[-1]-times[0])*1000/47,v["tpot_ms"]),"output timing")
        for k in ("before","after","delta"):validate_counts(r[k])
        require({k:r["after"][k]-r["before"][k] for k in KEYS}==r["delta"],"counter mismatch")
        if not mtp:require(not any(r["before"].values()) and not any(r["after"].values()),"unexpected draft work")
    stats={str(k):v for k,v in summarize(raw).items()}
    require(stats==load(folder/"summary.json"),"different benchmark summary")
    for k,v in stats.items():
        n=int(k)
        reps=[r for r in raw if r["rep"]>=0 and r["n"]==n]
        tps=[x["aggregate_tps"] for x in reps]
        tpot=[y["tpot_ms"] for x in reps for y in x["rows"]]
        require(v["trials"]==3 and v["requests"]==3*n and math.isclose(median(tps),v["tps"],abs_tol=.0001)
            and math.isclose(pct(tpot,99),v["tpot99"]),"timing mismatch")
        if mtp and n<=4:require(v["metrics"][KEYS[2]]>0,"no accepted drafts")
        v.update(samples=tps)
    return stats

def evidence(d,policy):
    from ep_profile import validate
    from device_trace import devices
    mtp=policy["profile"]=="mtp"
    by_rank=defaultdict(list)
    frozen=Counter()
    gates=Counter()
    counts=Counter()
    snapshots={}
    for e in events(d):
        k=e["kind"]
        counts[k]+=1
        if k=="draft_gate":gates[e["reason"]]+=1
        elif k=="ep_guard_commit":by_rank[e["rank"]].append(e)
        elif k=="ep_slot_snapshot":
            require(e["separate"] and e["slots"]==256 and e["local"]==64,"unsafe dispatch source")
            frozen[e["rank"]]+=1
        elif k=="expert_map":
            require(e["tid"] not in snapshots,"reused map id")
            snapshots[e["tid"]]=e
    require(not counts["p_frontier_error"] and not counts["map_failed"] and
        not counts["transfer_error"] and not counts["load_invalid"],"service errors")
    steps={k:v for k,v in counts.items() if k.startswith("draft_")}
    require(bool(steps)==mtp,"incorrect MTP instrumentation")
    require(set(by_rank)==set(range(4)) and not counts["ep_guard_fallback"],"missing or incomplete guard event")
    require(set(frozen)==set(range(4)),"missing verified EP4 slots")
    groups={}
    for rank in range(4):
        seen=by_rank[rank]
        require(all(e["layers"] in ((1,40) if mtp else (40,)) and e["watchers"]==1 and
            e["deferred"]==e["layers"]-1 and e["refreshes"]==1 and e["refresh_ns"]>0
            and e["cpu_rows"]==e["layers"] and e["cpu_ns"]>0
            and len(e["gpu_rows"])<=1 and all(n>0 for n in e["gpu_rows"]) for e in seen),"unexpected EPLB check")
        require(any(e["layers"]==40 for e in seen),"no single 40-layer commit")
        groups[str(rank)]=dict(frozen=frozen[rank],layers=sum(e["layers"] for e in seen),refreshes=len(seen),
            main=sum(e["layers"]==40 for e in seen),deferred=sum(e["deferred"] for e in seen),
            gpu_rows=[e["gpu_rows"] for e in seen],refresh_ms=[e["refresh_ns"]/1e6 for e in seen],
            cpu_rows=sum(e["cpu_rows"] for e in seen),precheck_ms=[e["cpu_ns"]/1e6 for e in seen])
    require(len({a["main"] for a in groups.values()})==1,"incomplete DP migration")
    observed=[]
    for path in sorted(d.glob("expert_*.json")):
        shot=load(path)
        for row in shot["records"]:require(snapshots.pop(row["tid"],None)==row,"expert map mismatch")
        if moved(shot,256):
            a,=[r for r in shot["records"][0]["details"] if r["layers"]==40]
            observed.append(dict(source=path.name,step=a["step"],layers=a["redistributed"],relocated=a["relocated"]))
    require(not snapshots and observed and not any(d.glob("expert_*.rejected")),"missing expert map")
    profile=d/"ep_profile_4"
    require((profile/"done").is_file(),"no device evidence")
    validate(load(profile/"warmup.json"),load(profile/"probe.json"),4)
    runs=devices(profile/"device.json")
    hits={str(r["rank"]):r["hits"].get("EP4_assign",0) for r in runs}
    require(len(runs)==4 and set(hits)==set("0123") and all(hits.values()),"no EP4 dispatch on one or more ranks")
    return dict(checks=groups,migrations=observed,device=hits,draft=steps,gates=dict(gates))

def profile(d):
    from lifetime import audit
    from preflight import verify_idle
    policy=verified(d)
    version=compare(root/"snapshots"/("source_"+d.name))
    require(version["stopped"] and version["profile"]==policy["profile"],"different deployment")
    verify_idle(load(d/"first_idle.json"))
    life=load(d/"lifetime_final.json")
    require(life["clear"] and life["ready"] and all(life[k]==v for k,v in audit(d).items()),"lifecycle mismatch")
    primer=load(d/"sweep_primer.json")
    require([r["n"] for r in primer]==(policy["sizes"][:-1] or policy["sizes"])
        and all(r["dp"]==4 and len(r["rows"])==r["n"] and all(valid_tokens(x["ids"]) for x in r["rows"]) for r in primer),
        "missing ascending decode checks")
    stats=check_sweep(d,policy["sizes"],policy["profile"]=="mtp")
    return dict(name=d.name,manifest=version["identity"],policy=policy,stats=stats,proof=evidence(d,policy))

def combined(high="hr5native",low="hr5low"):
    from join_probe import classify
    from residency_probe import audit
    from graph_audit import audit as graph
    a=profile(root/high)
    b=profile(root/low)
    require(a["policy"]["sizes"]==list(SIZES) and a["policy"]["profile"]=="balance" and
        b["policy"]["sizes"]==[1,2,4] and b["policy"]["profile"]=="mtp","wrong deployment pair")
    for v in (a,b):
        where=root/v["name"]
        v["quality"]=graph(where)
    controls={name:check_sweep(root/name,SIZES,name!="hbal64") for name in ("hbal64","mtp","hclean")}
    comp={}
    for c in SIZES:
        key=str(c)
        baseline=a["stats"][key]
        chosen=b if c<=4 else a
        s=chosen["stats"][key]
        comp[key]=dict(service=chosen["name"],tps=s["tps"],p99=s["tpot99"],vs_native=s["tps"]/baseline["tps"],
            vs_old={k:s["tps"]/v[key]["tps"] for k,v in controls.items()})
    pressure={}
    for n in (1,4):
        rows={}
        for cold in (False,True):
            label=("cold" if cold else "warm")+str(n)
            x=audit(root/high,cold,n)
            require(x==load(root/high/(label+".audit.json")),"wake decisions changed")
            pressure[label]=x
            rows[cold]=[json.loads(line) for line in (root/high/(label+".jsonl")).read_bytes().splitlines()]
        require([[r["sha"] for r in seq if r["stage"]!="fill"] for seq in rows.values()][0]==
            [r["sha"] for r in rows[True] if r["stage"]!="fill"],"different wake prompts")
        require(not {r["key"] for r in rows[False]}&{r["key"] for r in rows[True] if "key" in r},"cache reuse")
    proof=[]
    for p in sorted((root/low).glob("overlap*/audit.json")):
        record=load(p)
        require(record==classify(root/low,p.parent.name,record["final"]),"changed commit evidence")
        proof.append(record)
    require(proof and all(rec["final"] for rec in proof),"missing post-migration commit check")
    covered=sorted({r for record in proof for r in record["ranks"]})
    require(covered==[0,1,2,3],"incomplete post-migration DP coverage")
    return dict(high=a,low=b,historical=controls,choices=comp,pressure=pressure,joins=proof,covered=covered)

if __name__=="__main__":
    import sys
    doc=combined(*sys.argv[1:])
    dest=root/doc["high"]["name"]/"windows.audit.json"
    if dest.exists():require(doc==load(dest),"stale windows report")
    else:
        with dest.open("x") as out:json.dump(doc,out,allow_nan=False,indent=1)
    print({c:(round(s["tps"],2),round(s["p99"],2)) for c,s in doc["choices"].items()})
