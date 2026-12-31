from report import load
from trace_parts import events,index
from compare_tokens import compare
from answer_check import first_difference

SIZES=(527,528,529,1055,1056,1057,1058,1059,1583,1584,1585,2112,2220,2221,2222,2223,3167,3168,3169,3170)

def edges(edge):
    rows=edge["rows"]
    if tuple(r["n"] for r in rows)!=SIZES:raise ValueError("incomplete MTP boundaries")
    for i,r in enumerate(rows):
        a,b=r["base"],r["actual"]
        if (b["rank"],b["turn"],a["usage"]["prompt_tokens"],b["usage"]["prompt_tokens"])!=(i%4,i//4,r["n"],r["n"]):
            raise ValueError("misrouted boundary case")
        check=compare(a,b)
        if check!=r["agreement"]:raise ValueError("stale edge proof")
        if not check["passed"]:raise ValueError("boundary precision")

def moved(sample,slots):
    rows=sample["records"]
    if sorted(r["rank"] for r in rows)!=[0,1,2,3]:return False
    main=[[x for x in r["details"] if x["layers"]==40] for r in rows]
    if any(len(v)!=1 for v in main):return False
    if not sample["aligned"] or not sample["agree"] or sample["pending"]:return False
    if any(not r["details"] or any(x["pending"] or x["slots"]!=slots for x in r["details"]) for r in rows):return False
    if len({tuple(sorted((x["layers"],x["sha"]) for x in r["details"])) for r in rows})!=1:return False
    if len({(x["step"],x["sha"],x["relocated"],x["redistributed"]) for v in main for x in v})!=1:return False
    return main[0][0]["redistributed"]>0 and main[0][0]["relocated"]>0

def timeline(d,slots):
    samples={}
    starts=[]
    all_maps={}
    for obj in events(d):
        if obj["kind"]=="map_failed":raise ValueError("failed expert map observation")
        if obj["kind"]=="expert_map":
            if obj["tid"] in all_maps:raise ValueError("duplicate expert observation")
            all_maps[obj["tid"]]=obj
        elif obj["kind"]=="router":starts.append(obj)
    if any(d.glob("expert_*.rejected")):raise ValueError("rejected expert snapshot")
    for p in sorted(d.glob("expert_*.json")):
        snap=load(p)
        rows=snap["records"]
        for row in rows:
            if all_maps.pop(row["tid"],None)!=row:raise ValueError("invalid map proof")
        a=min(r["stamp"] for r in rows)
        b=max(r["stamp"] for r in rows)
        if a in samples:raise ValueError("ambiguous map order")
        samples[a]=(b,p.name,moved(snap,slots))
    if all_maps or not samples:raise ValueError("missing expert snapshot")
    _,routes=index(starts)
    return bounds(samples),routes

def bounds(samples):
    seq=sorted(samples.items())
    if not seq or not seq[-1][1][2]:raise ValueError("unsettled final expert snapshot")
    first=next(t for t,v in seq if v[2])
    if any(not v[2] for t,v in seq if t>=first):raise ValueError("unstable expert snapshot after qualification")
    if samples[first][0]>=seq[-1][0]:raise ValueError("need separate expert snapshots")
    return samples[first][0],seq[-1][0],samples[first][1],seq[-1][1][1]

def after(start,stop,begin,end):
    if not start<begin<=end<stop:raise ValueError("test outside expert snapshots")

def migration(d,full=False):
    slots=256+int(load(d/"manifest.json")["env"]["BW_REDUNDANT"])
    (start,stop,source,_),routes=timeline(d,slots)
    by_tid={v["tid"]:v for v in routes.values()}
    ids=set()
    def add(row):
        if row["tid"] in ids:raise ValueError("duplicate post-migration trial")
        after(start,stop,row["begin"],row["stop"])
        ids.add(row["tid"])
    for label in ("gate_pulse","gate_cancel"):
        v=load(d/label/"clients.json")
        after(start,stop,v["start"],v["stop"])
    for r in load(d/"edge.json")["rows"]:
        v=r["actual"]
        add(routes[v["key"],v["turn"]])
    replay=load(d/"state_replay.json")
    if len(replay)!=16:raise ValueError("missing post-move idle replay")
    for row in replay:add(routes[row["sid"],row["turn"]])
    for c in ((4,16,32) if full else (4,)):
        for row in load(d/"first"/f"c{c}.parts.json")["records"]:add(by_tid[row["tid"]])
    reads=[d/"first_answers"/f"{i}_{k}.json" for i in range(4) for k in ("pd","pd_repeat")]
    reads.extend(d/"graph_pair"/f"{i}_{k}.json" for i in range(5) for k in ("graph","eager"))
    for p in reads:
        v=load(p)
        r=routes[v["id"]+"-"+str(v["rank"]),0]
        if v["port"]!=8102 or r["path"]!="first":raise ValueError("invalid QA route")
        add(r)
    return dict(snapshot=source,slots=slots,post=len(ids))

def answers(d):
    base=d/"first_answers"
    for i in range(4):
        ref=load(base/f"{i}_direct.json")
        for key in ("repeat","warm","pd","pd_repeat"):
            if not first_difference(ref,load(base/f"{i}_{key}.json"))["same"]:
                raise ValueError("post-migration token mismatch")

def confirmed(path,audit):
    if not (path/"done").is_file() or load(path/"audit.json")!=audit or audit.get("passed") is not True:
        raise ValueError("missing or stale "+path.name)
    return audit

def recovery(d):
    import json
    from gate_abort import verify
    from gate_probe import audit
    from stack_report import transitions
    pulse=confirmed(d/"gate_pulse",audit(d,d/"gate_pulse",publish=False))
    cancel=confirmed(d/"gate_cancel",json.loads(json.dumps(verify(d,d/"gate_cancel"/"clients.json"),allow_nan=False)))
    trial=transitions(d)
    if not trial["complete"]:raise ValueError("incomplete four-rank coverage")
    return dict(cancellation=cancel,pressure=pulse["after"],ranks=trial["ranks"])

def decision(record,version):
    if (record.get("name")!=version["review"] or record.get("model")!=version["model"]
        or record.get("review_sha256")!=version["digest"] or
        record.get("response","").strip().splitlines()[:1]!=["ALLOW_B6_SCALE"]):
        raise ValueError("explicit Neon scale approval required")

def strict_pairs(pairs):
    if len(pairs)!=5 or not all(v["direct"]["strict"] and v["graph"]["strict"] and all(v["answers"]) for v in pairs):
        raise ValueError("incomplete direct or handoff precision")

def device_proof(d,proof):
    from bridge_report import observed,position
    from stack_report import capture,grade
    from source_check import compare as verify_sources
    name=load(d/"ep_reference.json")["deployment"]
    if not name.isidentifier() or name==d.name:raise ValueError("need isolated EP capture")
    ref=d.parent/name
    meta=verify_sources(d.parent/"snapshots"/("source_"+name))
    a,b=[load(p/"manifest.json") for p in (d,ref)]
    if not meta["stopped"] or any(a[k]!=b[k] for k in ("env","config_sha256","versions","python","sources")):
        raise ValueError("incompatible EP capture")
    live=position(d,observed(d))
    other=position(ref,observed(ref))
    if not other["dispatch"] or not other["redistributed"] or not other["enabled"]:raise ValueError("reference lacks EP")
    hits=any(v["confirmed"] for v in capture(ref))
    pulse=load(d/"gate_pulse"/"audit.json")
    evidence=dict(live,cycle=all(r["ready"] for r in pulse["ranks"].values()),pulse=pulse["passed"],
        four_ranks=proof['ranks']==[0,1,2,3],cancel=load(d/"gate_cancel"/"audit.json")["passed"])
    if not grade("mtp",evidence,hits,pulse["after"],live["gate"])["complete"]:
        raise ValueError("incomplete runtime or dispatch")
    return dict(deployment=name,manifest=meta["identity"])
