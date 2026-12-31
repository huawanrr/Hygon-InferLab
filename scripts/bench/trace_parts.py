import json,sys
from pathlib import Path
from collections import defaultdict
from run_live_agent_bench import percentile

def events(folder):
    for f in (folder/"8100.log",folder/"8101.log",folder/"router.log"):
        for line in f.open(errors="replace"):
            if "BW_TRACE " in line:
                yield json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]

def index(rows):
    groups=defaultdict(lambda:defaultdict(list))
    routes={}
    for e in rows:
        if e["kind"]=="router" and e["session"] and e["turn"] is not None:
            routes[e["session"],int(e["turn"])]=e
        if e["kind"]=="ngram":continue
        for tid in e["tid"] if isinstance(e["tid"],list) else [e["tid"]]:
            groups[tid][e["kind"]].append(e)
    return groups,routes

def parts(e,g):
    start=e["begin"]
    end=e["first"]
    if end is None:return {}
    p=g["P_alloc"]
    if not p and e["path"]=="pd":raise ValueError(e["tid"])
    before=g["P_in"][0]["stamp"] if p else start
    admit=p[0]["stamp"] if p else start
    finish=g["P_out"][0]["stamp"] if p else start
    ranks=g["IPC"]
    hetero=g["hetero"][0] if g["hetero"] else None
    x=max(ranks,key=lambda r:r["end"]) if ranks else None
    ipc=x["end"]-x["begin"] if x else 0.
    ipc_pre=max(0,min(end,x["end"])-max(start,x["begin"])) if x else 0.
    if hetero:
        ipc=hetero["pack"]+hetero["move"]
        if "transfer_start" in hetero and "transfer_end" in hetero:
            ipc_pre=min(ipc,max(0,min(end,hetero["transfer_end"])-max(start,hetero["transfer_start"])))
        else:ipc_pre=ipc
    hit=g["D_hit"][-1] if g["D_hit"] else {}
    d=g["D_alloc"][0] if g["D_alloc"] else {}
    pqueue=admit-before
    pservice=finish-admit
    submitted=e.get("submit_at") or start
    p_before=before-submitted if p else 0.
    p_after=e["p_done"]-finish if p else 0.
    gate=e.get("gate_wait",0.)
    front=p_before+p_after+gate
    d_submitted=e.get("d_submit") or (start if e.get("feedback") else e["p_done"])
    d_before=g["D_in"][0]["stamp"]-d_submitted if g["D_in"] else None
    return dict(tid=e["tid"],path=e["path"],variant=e["variant"],feedback=e.get("feedback"),p_queue=pqueue,p_service=pservice,
        gate=e.get("gate"),parallel=e.get("parallel"),growing=e.get("growing"),gate_wait=gate,p_before=p_before,p_after=p_after,d_before=d_before,ipc=ipc,ipc_copy=x["copy"] if x else 0.,lock=x["lock"] if x else 0.,
        ipc_before_first=ipc_pre,ipc_after_first=ipc-ipc_pre,
        d_residual=end-start-front-pqueue-pservice-ipc_pre,frontend=front,router_ttft=end-start,
        d_queue=d["stamp"]-g["D_in"][0]["stamp"] if d and g["D_in"] else None,
        d_inflight=e.get("d_pending"),p_inflight=e.get("p_pending"),
        feedback_s=(e["feedback_at"]-start) if e.get("feedback_at") else None,
        d_local=hit.get("local"),d_external=d.get("external"),p_local=g["P_hit"][-1]["local"] if g["P_hit"] else None,
        d_tail=d.get("n",0)-d.get("external",0)-hit.get("local",0),ranks=len({r["rank"] for r in ranks}),
        hetero=hetero,batches=[(r["rank"],r["begin"],r["bytes"],len(r["tid"])) for r in ranks])

def summarize(rows):
    if not rows:return {}
    res={"n":len(rows),"ppd":sum(r["path"]=="ppd" for r in rows),"ranks":sorted(set(r["ranks"] for r in rows))}
    for k in ["ttft_s","client_residual","gate_wait","p_before","p_after","d_before","p_queue","p_service","ipc","ipc_copy","lock","d_residual","frontend","d_local","d_external","d_tail","p_local","d_queue","d_inflight","p_inflight","feedback_s","first_gap_ms","peak_gap_ms","ipc_before_first","ipc_after_first"]:
        xs=[r[k] for r in rows if r.get(k) is not None]
        if xs:res[k]=[percentile(xs,q) for q in (50,95)]
    return res

def analyze(p,groups,routes):
    data=json.loads(p.read_text())
    s=data["summary"]
    salt=s["settings"]["salt"]
    rows=[]
    for r in data["records"]:
        route=routes[salt+"-"+str(r["session"]),r["turn"]]
        row=parts(route,groups[route["tid"]])
        if row["path"]=="ppd" and (not row["d_local"] or row["d_external"] or row["p_local"] is not None or row["ranks"]):
            raise ValueError(("invalid ppd",row))
        if row["d_external"] and row["path"]!="store" and not row.get("hetero") and row["ranks"]!=(2 if "four" in p.parts else 4):raise ValueError(("missing rank",row))
        if not 0<row["d_tail"]<=r["prompt_tokens"] or row["d_tail"]+row["d_local"]+row["d_external"]!=r["prompt_tokens"]+(row["path"]=="first"):
            raise ValueError(("handoff token accounting",row))
        rows.append(dict(**r,**row,client_residual=r["ttft_s"]-row["router_ttft"]))
    assert len(rows)==s["total_requests"] and not s["failed"]
    summary={k:s[k] for k in ("label","output_tok_per_s","slo_goodput_pct","slo_req_per_s","tpot_p99_ms","prefix_cache_hit_rate")}
    summary["fallback"]=sum(x["path"]=="fallback" for x in rows)
    summary["all"]=summarize(rows)
    summary["follow"]=summarize([r for r in rows if r["turn"] and not r["is_break"]])
    summary["first"]=summarize([r for r in rows if not r["turn"]])
    summary["bytes"]=sum({(rank,b):size for row in rows for rank,b,size,n in row["batches"]}.values())
    summary["bytes"]+=sum(r["hetero"]["bytes"] for r in rows if r["hetero"])
    summary["dp_ranks"]=sorted(set(r["hetero"]["dp_rank"] for r in rows if r["hetero"]))
    p.with_suffix(".parts.json").write_text(json.dumps(dict(summary=summary,records=rows),indent=2))
    print(s["label"],summary["all"]["ranks"],summary["bytes"],summary["follow"])

if __name__=="__main__":
    d=Path(sys.argv[1])
    ev=list(events(d))
    (d/"trace.jsonl").write_text("".join(json.dumps(e)+"\n" for e in ev))
    print("ngram",[(e["offset"],e["observed"],e["expected"]) for e in ev if e["kind"]=="ngram"][:15])
    g,r=index(ev)
    for arg in sys.argv[2:]:
        for p in Path(arg).glob("c*.json"):
            if p.stem[1:].isdigit():analyze(p,g,r)
