import json
import sys
from collections import Counter
from pathlib import Path
from audit import pct

ROOT=Path(__file__).resolve().parents[1]/"results"/"r4"

def read(f):
    return json.loads(f.read_text(encoding="utf8"))

def window(begin,end,a,b):
    return max(0,min(end,b)-max(begin,a))

def union(times):
    total=0.
    past=float("-inf")
    for lo,hi in sorted(times):
        total+=max(0,hi-max(lo,past))
        past=max(past,hi)
    return total

def dist(values):
    a=[v for v in values if v is not None]
    if not a:return dict(n=0,med=None,p95=None,p99=None,maximum=None)
    return dict(n=len(a),med=pct(a,50),p95=pct(a,95),p99=pct(a,99),maximum=round(max(a),5))

def describe(rows,fields):
    return {k:dist([r.get(k) for r in rows]) for k in fields}

def traces(d):
    from trace_parts import events,index
    raw=list(events(d))
    groups,routes=index(raw)
    batches=[e for e in raw if e["kind"]=="D_rank_batch"]
    lanes=[e for e in raw if e["kind"]=="store_lane"]
    return groups,routes,batches,lanes

def overlap(r,batches,lanes):
    arrivals=r.get("visible") or []
    if len(arrivals)<2:return {}
    gaps=[(b-a,a,b) for a,b in zip(arrivals,arrivals[1:])]
    gap,t0,t1=max(gaps)
    a=r["begin"]+t0
    b=r["begin"]+t1
    ranks=set()
    reads=[]
    streams=[]
    blocked=[]
    num=[]
    for e in batches:
        lo,hi=e["host_start"],e["host_stop"]
        if r.get("tid") in e["tid"] or not window(a,b,lo,hi):continue
        reads.append((max(a,lo),min(b,hi)))
        num.append(sum(e["counts"]))
        ranks.add(e["rank"])
    for e in lanes:
        lo,hi=e["stamp"]-e["elapsed"],e["stamp"]
        if r.get("tid")==e["tid"] or not window(a,b,lo,hi):continue
        streams.append((max(a,lo),min(b,hi)))
        if not e["asynchronous"]:blocked.append((max(a,lo),min(b,hi)))
    return dict(gap=1000*gap,other_d_host=1000*union(reads),other_d_n=sum(num),other_d_ranks=sorted(ranks),
        other_store=1000*union(streams),other_sync=1000*union(blocked))

def storage(g,mode):
    actions=g["store_put"]+g["store_get"]
    if not actions:return {}
    if len(actions)!=1:raise ValueError("unexpected operation count")
    t=actions[0]
    marks=t.get("timing",{})
    if g["store_lane"]:
        if len(g["store_lane"])!=1:raise ValueError("missing Store lane")
        lane=g["store_lane"][0]
        if lane["failed"] or bool(lane["verify"])!=mode.endswith("-check") or bool(lane["asynchronous"])!=mode.startswith("async"):
            raise ValueError(("unexpected Store mode",lane,mode))
        if bool(t["verified"])!=lane["verify"] or g["store_failed"]:raise ValueError("failed verification")
        if not t["verified"] and (marks.get("hash") or marks.get("verify")):raise ValueError("verification overhead")
    else:lane={}
    return dict(store_ms=t["seconds"]*1000,store_bytes=t["bytes"],store_type=t["kind"],queue_ms=lane.get("queued",0)*1000,
        lane_ms=lane.get("elapsed",t["seconds"])*1000,stage_ms=1000*marks.get("pack",0),backend_ms=1000*marks.get("storage",0),
        verify_ms=1000*(marks.get("hash",0)+marks.get("verify",0)),pace_ms=1000*marks.get("spacing",0),
        checked=t.get("verified"),background=lane.get("asynchronous"))

def cycle_data(source,bank):
    groups,routes,batches,lanes=bank
    cfg=source["settings"]
    mode=cfg.get("archive","legacy")
    if mode=="default":mode="async"
    rows=[]
    for r in source["rows"]:
        g=groups[r["tid"]]
        ev=routes[r["key"],r["turn"]]
        if ev["tid"]!=r["tid"]:raise ValueError("transfer id")
        rows.append(dict(i=r["i"],turn=r["turn"],n=len(r["ids"]),cold=r["cold"],tid=r["tid"],path=r["path"],ttft=r["ttft_s"],
            tpot=r["tpot_ms"],first_gap=r.get("first_gap_ms"),span=(r["end"]-r["begin"]-r["ttft_s"])*1000,
            answer=r["ok"],route=r["verified"],**overlap(r,batches,lanes),**storage(g,mode)))
    def summary(rows):
        return dict(n=len(rows),answers=sum(r["answer"] for r in rows),verified=sum(r["route"] for r in rows),
            slow=sum(r["tpot"]>=50 for r in rows),gap100=sum(r.get("gap",0)>=100 for r in rows),
            d100=sum(r.get("other_d_host",0)>=100 for r in rows),sync100=sum(r.get("other_sync",0)>=100 for r in rows),
            **describe(rows,"n_tokens ttft tpot span first_gap gap other_d_host other_d_n other_store other_sync".split()))
    for r in rows:r["n_tokens"]=r.pop("n")
    return dict(mode=mode,stage=cfg["stage"],c=cfg["n"],score=source["metrics"]["all"],
        groups={name:summary([r for r in rows if r["turn"]==i or i==-1]) for i,name in enumerate(("all","save","wake","next"),-1)},
        store={op:describe([r for r in rows if r.get("store_type")==op],
            "store_ms store_bytes queue_ms lane_ms stage_ms backend_ms verify_ms pace_ms".split()) for op in ("store_put","store_get")},rows=rows)

def transfer(rows,bank):
    groups,routes,batches,lanes=bank
    moved=[]
    times=[]
    steps={}
    steps_p={}
    stores=[]
    for r in rows:
        g=groups[r["tid"]]
        x=r.get("hetero")
        if x:
            if x["external"]!=r["d_external"] or not x["bytes"]:raise ValueError("invalid transfer")
            m=dict(total_ms=(x["pack"]+x["move"])*1000,submit_all_ms=x["pack"]*1000,post_ms=x["move"]*1000,
                   bytes=x["bytes"],copy_ms=x.get("copy_ms"),segments=x.get("segments"),rank=x["dp_rank"])
            if x.get("async_bridge"):
                m.update(queue_ms=x["queue_s"]*1000,plan_ms=x["plan_s"]*1000,submit_ms=x["submit_s"]*1000,
                    upload_ms=x["upload_ms"],check_ms=x["check_ms"],verified=x["verified"],stream_wait_ms=x.get("stream_wait_ms"),
                    upstream_ready=x.get("upstream_ready"))
                if abs(m["queue_ms"]+m["plan_ms"]+m["submit_ms"]-m["submit_all_ms"])>.01:raise ValueError("bridge times")
                if g["bridge_ready"]:
                    if len(g["bridge_ready"])!=1:raise ValueError("duplicate readiness")
                    e=g["bridge_ready"][0]
                    if e["rank"]!=x["dp_rank"] or abs(x["transfer_post"]-e["posted"])>1e-6:raise ValueError("event identity")
                    elapsed=(e["observed"]-e["posted"])*1000
                    delay=(x["transfer_end"]-e["observed"])*1000
                    if elapsed<0 or abs(elapsed+delay-m["post_ms"])>.01:raise ValueError("event intervals")
                    m.update(observer_queue_ms=1000*e["worker_delay"],observed_ms=elapsed,unpolled_ms=max(0.,delay),
                        observer_late_ms=max(0.,-delay),ready_bound_ms=min(elapsed,m["post_ms"]))
            moved.append(m)
        for e in g["D_rank_batch"]:steps[e["rank"],e["step"]]=e
        for e in g["P_batch"]:steps_p[e["rank"],e["step"]]=e
        values={k:r.get(k)*1000 for k in ("gate_wait","p_queue","p_service","d_queue","d_residual","router_ttft") if r.get(k) is not None}
        times.append(dict(**values,tail=r["d_tail"],local=r["d_local"],external=r["d_external"]))
        if g["store_lane"]:stores.append(storage(g,"async"))
    def batch(entries):
        return dict(unique=len(entries),ranks=dict(Counter(e["rank"] for e in entries)),
            gpu_ms=dist([e["gpu_ms"] for e in entries]),prompt=dist([sum(e["counts"]) for e in entries]),
            host_ms=dist([1000*(e["host_stop"]-e["host_start"]) for e in entries]))
    return dict(n=len(rows),copies=len(moved),bytes=sum(x["bytes"] for x in moved),paths=dict(Counter(r["path"] for r in rows)),
        times=describe(times,"gate_wait p_queue p_service d_queue d_residual router_ttft tail local external".split()),
        bridge=describe(moved,"total_ms submit_all_ms queue_ms plan_ms submit_ms post_ms observer_queue_ms observed_ms unpolled_ms observer_late_ms ready_bound_ms stream_wait_ms upload_ms copy_ms check_ms bytes segments".split()),
        upstream_pending=sum(x.get("upstream_ready") is False for x in moved),
        verified_copies=sum(bool(x.get("verified")) for x in moved),D=batch(list(steps.values())),P=batch(list(steps_p.values())),
        save=describe([v for v in stores if v["store_type"]=="store_put"],"store_ms queue_ms lane_ms stage_ms backend_ms verify_ms pace_ms".split()),
        restore=describe([v for v in stores if v["store_type"]=="store_get"],"store_ms queue_ms lane_ms stage_ms backend_ms verify_ms pace_ms".split()))

def analyze(d):
    bank=traces(d)
    cycles={}
    for f in sorted(d.glob("*/cycle.json")):
        if not f.parent.name.startswith(("cycle_","archive_","rerun_")):continue
        cycles[f.parent.name]=cycle_data(read(f),bank)
    inputs={}
    for f in sorted(d.glob("*/*.parts.json"))+sorted(d.glob("long*.parts.json")):
        if f.parent!=d and not f.stem.startswith("c"):continue
        k=f.relative_to(d).as_posix().replace(".parts.json","")
        records=read(f)["records"]
        inputs[k]=dict(all=transfer(records,bank),
            follow=transfer([r for r in records if r["turn"] and not r.get("compact",r.get("is_break"))],bank))
    result=dict(cycles=cycles,runs=inputs)
    (d/"breakdown.json").write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    print(d.name,len(inputs),len(cycles))
    return result

if __name__=="__main__":
    for name in sys.argv[1:] or ("hgraph","harc","hcore","hacc","hfront","hfront2","hjoin","hroute","hfinal","heplb","dgate","hbalance","hbal64","mtp","hclean","hfp32"):
        p=ROOT/name
        if (p/"router.log").is_file():analyze(p)
