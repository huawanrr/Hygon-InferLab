import json
import sys
from hashlib import sha256
from pathlib import Path

from report import load,root
from guard_probe import compare as guard_pairs
from frontier_probe import assess as frontiers
from preflight import measurements,probes
from graph_audit import audit
from source_check import compare as sources
from trace_parts import events,index

def require(value,reason):
    if not value:raise ValueError(reason)

def profile(cfg):
    expected={"BW_HET_PROFILE":"core","BW_FIRST":"1","BW_FIRST_GRAPH":"1","BW_EPLB":"0","BW_HP_CHUNK":"1584",
        "BW_STORE_ASYNC":"1","BW_FRONTIER_COST":"1","BW_BRIDGE_CACHE":"1","BW_BRIDGE_ASYNC":"1","OMP_NUM_THREADS":"1",
        "BW_EARLY_SAVE":"1","BW_QOS":"1","BW_LONG_TIER":"1","BW_HP_BATCH":"8448"}
    if any(cfg.get(k)!=v for k,v in expected.items()) or cfg.get("BW_MTP_JOIN")=="1":
        raise ValueError("not the guarded core profile")

def controls(d):
    p=frontiers(d)
    require(p==load(d/"frontiers.audit.json"),"frontier drift")
    pairs=guard_pairs(d,2)
    require(pairs==load(d/"ppd_compare_c2.json") and len(pairs)==1 and pairs[0]["same"]==pairs[0]["pairs"]==6,"short suffix mismatch")
    g,r=index(events(d))
    rows=load(d/"first_idle.json")
    direct=[]
    for x in rows:
        if x["stage"] in ("B4","B5") and x["turn"]==3:
            e=r[x["sid"],x["turn"]]
            a=g[e["tid"]]
            from guard_probe import validate_guard
            cap,busy=validate_guard(dict(path=e["path"],usage={"prompt_tokens":x["n"]},local=x["local"]),a)
            direct.append([x["stage"],e["path"],x["n"]-x["local"],cap,busy])
    require(sorted(x[0]for x in direct)==["B4","B5"],"no automatic trajectory guard")
    return dict(probe=pairs[0]["same"],boundaries=sorted([v["p_boundary"],v["d_boundary"],v["actual"]] for v in p),trajectory=direct)

def check(d,phase):
    if d.parent!=root or phase not in ("small","short","long"):raise ValueError("unknown deployment or phase")
    m=load(d/"manifest.json")
    profile(m["env"])
    source=sources(root/"snapshots"/("source_"+d.name))
    proof=dict(manifest=source["identity"],profile=source["profile"],phase=phase,controls=controls(d))
    small=measurements(d,True,False,small=True)[4]
    require(small["n"]==32 and small["graphs"]==32,"incomplete c4")
    proof.update(smoke=[small[k] for k in ("n","ok","follow95","tpot99")])
    if phase!="small":
        proof["integrity"]=probes(d)
        q=audit(d)
        pairs=q["rows"]
        require((d/"graph_pair"/"done").is_file() and len(pairs)==5 and q["complete"]==24 and
                all(v["graph"]["strict"] and v["direct"]["same"] and all(v["answers"]) for v in pairs),"core output check")
        proof["pairs"]=dict(answers=q["complete"],long=max(r["n"] for r in pairs),
            graph_strict=sum(r["graph"]["strict"] for r in pairs),direct_strict=sum(r["direct"]["strict"]for r in pairs))
    if phase=="long":
        if m["env"].get("BW_TAIL_YIELD")=="1":
            from tail_probe import decision
            from workload import checked_run
            src=load(d/"tail/compare.json")
            require(src["eligible"] and src==decision(checked_run(src["control"]),d),"unvalidated third yield")
            proof["yielding"]=src
        proof["latency"]={str(c):[s[k] for k in ("n","ok","follow95","tpot99")] for c,s in measurements(d,True,False).items()}
    return proof

def publish(d,phase):
    proof=check(d,phase)
    for p,digest in load(d/"manifest.json")["sources"].items():
        if sha256((root.parents[1]/p).read_bytes()).hexdigest()!=digest:raise ValueError(("source changed",p))
    path=d/("r5_"+phase+".json")
    if path.exists():require(load(path)==proof,"stale gate")
    else:
        with path.open("x") as out:json.dump(proof,out,indent=1,allow_nan=False)
    print(phase,proof,flush=True)

if __name__=="__main__":publish((root/sys.argv[1]).resolve(),sys.argv[2])
