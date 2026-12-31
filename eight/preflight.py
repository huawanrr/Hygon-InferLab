import json
import sys
from hashlib import sha256
from pathlib import Path
from audit import short
from answer_check import score
from report import root,load
from short_gate import meets,handoff_counts
from trace_parts import events,index
from source_check import compare

def require(ok,label):
    if not ok:raise ValueError(label)

def revision(d,review):
    record=compare(root/"snapshots"/("source_"+d.name))
    manifest=load(d/"manifest.json")
    env=manifest["env"]
    expected=dict(OMP_NUM_THREADS="1",BW_FIRST="1",BW_NUMA="bind:2,2,5,5",BW_BRIDGE_ASYNC="1",
        BW_STORE_ASYNC="1",BW_QOS="1",BW_HP_CHUNK="1584")
    require(all(env.get(k)==v for k,v in expected.items()),"unexpected service flags")
    require(env["BW_HET_PROFILE"] in ("core","balance","mtp") and env["BW_FIRST_GRAPH"]==("0" if env["BW_HET_PROFILE"]=="mtp" else "1"),"wrong first graph mode")
    results=load(root/"neon_review.json")["reviews"]
    selected=[r for r in results if r["name"]==review and r["valid"] and "neon" in r["model"]]
    require(len(selected)==1 and selected[0]["source"],"missing independent review")
    r=selected[0]
    for name,sha in r["source"].items():
        path=name.removeprefix("results/r4/snapshots/source_"+d.name+"/")
        require(manifest["sources"].get(path)==sha,"review revision mismatch "+name)
    return dict(manifest=record["identity"],files=record["count"],review=review,model=r["model"],
        digest=r["review_sha256"],reviewed_files=len(r["source"]),profile=env["BW_HET_PROFILE"],graph=env["BW_FIRST_GRAPH"]=="1",native=env.get("BW_MTP_JOIN")=="1")

def verify_idle(a):
    require(len(a)==16 and {(r["i"],r["turn"]) for r in a}=={(i,t) for i in range(4) for t in range(4)} and all(r["ids"] and "X-HGU-"+str(1410+r["i"])==r["answer"].strip() for r in a),"idle outputs")
    wake={r["stage"]:r for r in a if r["turn"]==2}
    require(wake["B1"]["evicted"][0]["removed"]>0 and wake["B1"]["path"]=="first","B1 eviction")
    require(wake["B2"]["path"]=="store" and wake["B2"]["loaded"][0]["bytes"]>0,"B2 restore")
    require(wake["B4"]["closed"][0]["computed"]==0 and wake["B4"]["active"][0]["held"],"B4 rejected probe")
    require(wake["B5"]["preserve"] and not wake["B5"]["closed"],"B5 direct")
    for k in ("B4","B5"):
        r=wake[k]
        require(r["path"]=="first" and r["local"]>0 and not r["evicted"] and not r["loaded"],"wrong fallback "+k)
    return wake

def probes(d):
    for name in ("front_tier","front_edges","front_smoke","front_samples"):
        require((d/(name+".done")).is_file(),name)
    a=load(d/"first_idle.json")
    wake=verify_idle(a)
    f=load(d/"release_failure.json")
    require(f["expected_error"]==502 and f["cancel"]["origin"]==f["retired"]["origin"]==f["origin"]
        and f["retired"]["remaining"]==0 and f["retired"]["bytes"]>0,"failed compensation")
    edge=load(d/"edge.json")
    if load(d/"manifest.json")["env"].get("BW_HET_PROFILE")=="mtp":
        from candidate_gate import edges
        verify_idle(load(d/"state_replay.json"))
        edges(edge)
    cases=edge["rows"]
    require(len(cases)>=16 and len(cases)==edge["summary"]["trials"] and edge["summary"]["local_hits"]>0,"edge coverage")
    require(all(r["agreement"]["match"] and r["actual"]["ids"]==r["base"]["ids"] for r in cases),"edge mismatch")
    grades=load(d/"first_answers"/"summary.json")
    require([q["i"] for q in grades]==[0,1,2,3],"question set")
    for q in grades:
        require(set(q["trials"])=={"direct","repeat","warm","producer","pd","pd_repeat"},"answer paths")
        for k,v in q["trials"].items():
            answer=load(d/"first_answers"/f'{q["i"]}_{k}.json')
            require(v and answer["finish"]=="stop" and score(q["i"],answer["text"]),"answer quality")
    return dict(idle=len(a),release=f["retired"]["bytes"],restored=wake["B2"]["loaded"][0]["bytes"],
        edge=len(cases),strict_edge=sum(x["agreement"]["passed"] for x in cases),graded=24)

def measurements(d,graph,native,small=False):
    g,_=index(events(d))
    samples={}
    for c in ((4,) if small else (4,16,32)):
        p=d/"first"/f"c{c}.json"
        rec=short(p)
        require(rec==load(p.with_suffix(".audit.json")) and rec["n"]==c*8,"short workload")
        rows=load(p.with_suffix(".parts.json"))["records"]
        require(len(rows)==c*8 and all(r["path"]=="first" and r["d_tail"]==1 and not g[r["tid"]]["load_invalid"] for r in rows),"transfer")
        rec["graphs"],rec["joins"]=handoff_counts(g,[r["tid"] for r in rows],graph,native)
        if graph or native:require(rec["graphs"]==rec["joins"]==rec["n"],"incomplete short graph execution")
        if native:require(rec["c"]==c and rec["span"]==0 and 0<rec["follow95"]<1.5 and 0<rec["tpot99"]<45,"short latency gate")
        if c>4 or small:samples[c]=rec
    if small:return samples
    a=load(d/"first/gate.json")
    require(a["passed"] and meets(samples) and samples=={int(k):v for k,v in a["runs"].items()},"SLO gate")
    return samples

def check(name,review,small=False):
    d=root/name
    version=revision(d,review)
    report=dict(version=version,probes=probes(d))
    if version["profile"]=="mtp":
        from candidate_gate import migration,answers,recovery,decision,device_proof,strict_pairs
        decision(load(root/"neon"/(review+".json")),version)
        require(version["native"] and not version["graph"],"wrong MTP handoff")
        report["recovery"]=recovery(d)
        report["migration"]=migration(d,full=not small)
        report["ep_reference"]=device_proof(d,report["recovery"])
        answers(d)
    if version["graph"] or version["native"]:
        from graph_audit import audit
        pairs=audit(d)["rows"]
        require((d/"graph_pair"/"done").is_file() and len(pairs)==5 and all(r["graph"]["strict"] and r["direct"]["same"] and all(r["answers"]) for r in pairs),"graph check")
        if version["profile"]=="mtp":strict_pairs(pairs)
        report["pairs"]=dict(n=len(pairs),long=max(r["n"] for r in pairs),direct_strict=sum(r["direct"]["strict"] for r in pairs))
    report["short"]=measurements(d,version["graph"],version["native"],small=small)
    if small:return report
    doc=d/"preflight.json"
    body=(json.dumps(report,indent=1,allow_nan=False)+"\n").encode()
    if doc.exists():
        stored=load(doc)
        stored["version"].setdefault("native",False)
        require(stored==json.loads(body),"stale qualification")
    else:doc.write_bytes(body)
    print(name,review,sha256(doc.read_bytes()).hexdigest()[:12],report["probes"],report.get("pairs",{}),flush=True)
    return report

def authorize(d,limit):
    import os
    manifest=d/"manifest.json"
    if not manifest.is_file():raise ValueError("missing deployment manifest")
    if load(manifest)["env"].get("BW_HET_PROFILE")!="mtp" or limit<=4:return
    review=os.environ.get("BW_SCALE_REVIEW","")
    if not review:raise ValueError("MTP expansion requires independent review")
    check(d.name,review,small=limit<=32)

if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--authorize":authorize(Path(sys.argv[2]),int(sys.argv[3]))
    else:check(*sys.argv[1:])
