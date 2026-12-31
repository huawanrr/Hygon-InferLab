import json
import sys
from collections import Counter
from pathlib import Path
from audit import replay,records,pct,good
from idle import schedule,choose,STAGES,confirm_allocations
from benchmarks.trace_replayer.trace_gen import generate_trace
from trace_parts import events,index,parts

def verify(cond,*args):
    if not cond:raise ValueError(args)

def metrics(rows):
    return dict(n=len(rows),ok=sum(r["ok"] for r in rows),ttft50=pct([r["ttft"] for r in rows],50),
        ttft95=pct([r["ttft"] for r in rows],95),tpot99=pct([r["tpot"] for r in rows],99),
        paths=dict(Counter(r["path"] for r in rows)),
        **{k:sum(int(r[k]) for r in rows) for k in ("saved","loaded","removed","released","hot","cost","cost_restore","cost_skip","prefetched","read_ahead","expired","local_initial","tiers","packed","copied","archive_in","archive_out","bridge","local","tail","tokens","blocked")})

def run(root,job,offline=False):
    path=root/(job+".jsonl")
    fixed=Path(str(path)+".generated").exists()
    if fixed==Path(str(path)+".replies").exists():raise ValueError(("ambiguous transcript",path))
    paired=replay(path,root.parent/"dual"/"long8.jsonl",Path(__file__).with_name("reference.jsonl")) if fixed else replay(path)
    if paired["histories"]!={"reference" if fixed else "live":paired["n"]}:raise ValueError("mixed histories")
    settings=paired["settings"]
    data=records(path)
    stage=next(iter(data.values()))["stage"]
    first=next(iter(data.values()))["variant"]=="first"
    verify(stage in STAGES and settings["gap_scale"]==1,stage,settings)
    trace=generate_trace(paired["sessions"],seed=settings["seed"],arrival_span_s=0)
    schedule_map=schedule(trace)
    if not offline and (root/"feedback").exists():
        import asyncio
        from idle import await_retirement
        asyncio.run(await_retirement(path,[v["snapshot"] for v in data.values() if v.get("snapshot")]))
    grouped,routes=index(events(root))
    hints=path.with_suffix(".hints.jsonl")
    notes=[json.loads(x) for x in hints.read_text().splitlines()] if hints.exists() else []
    calls={k:routes[r["salt"]+k[0],k[1]] for k,r in data.items()}
    rows=[]
    saved={}
    gc={}
    for k,r in sorted(data.items()):
        ev=calls[k]
        tid=ev["tid"]
        g=grouped[tid]
        x=parts(ev,g)
        visit=schedule_map.get(k)
        verify(visit==r["visit"] and r["stage"]==stage and (r["variant"],r["policy"])==choose(stage,visit,first),"policy",k)
        dp=int(k[0].split("_")[-1])%4
        verify(confirm_allocations(g["D_alloc"],r["usage"]["prompt_tokens"]+int(x["path"]=="first"))==x["d_external"],"load accounting",k)
        for kind in ("D_hit","P_in","store_get","store_put","tier_gc","tier_cost","tier_seed","tier_evict","tier_active","tier_miss","hetero","tier_prefetch"):
            if kind not in ("D_hit",):verify(len(g[kind])<=1,"duplicate",k,kind)
        move=x["hetero"]
        if x["path"] in ("pd","first"):
            verify(len(g["P_in"])==1 and len(g["release"])==1 and not g["release"][0]["expired"],"lease",k)
            if x["d_external"]:
                verify(move and move["external"]==x["d_external"] and move["dp_rank"]==dp and move["n"]==x["d_external"]+x["d_local"],"hetero",k)
        else:
            verify(not (g["P_in"] or move or x["ranks"]),"unexpected prefill",k)
        if x["path"]=="ppd":
            verify(x["d_local"] and not x["d_external"],"false bypass",k)
        if x["path"]=="store":verify(g["store_get"] and not x["d_local"],"false restoration",k)
        n=r["usage"]["prompt_tokens"]
        verify(x["d_local"]+x["d_external"]+x["d_tail"]==n+int(x["path"]=="first") and x["d_tail"]>=1,"prompt",k)
        if x["path"]=="first":verify(first and x["d_tail"]==1 and (not move or move["whole"]),"false first",k)
        snap=visit and visit["phase"]=="save"
        wake=visit and visit["phase"]=="wake"
        extent=(n//1056)*1056 if x["path"]=="first" else x["d_local"]+x["d_external"]
        if snap and first and extent:
            verify(g["tier_seed"] and g["tier_seed"][0]["n"]==extent and not g["tier_no_snapshot"],"checkpoint missing",k)
            if stage!="B1":verify(g["store_put"],"lost archive",k)
        p=g["store_put"][0] if g["store_put"] else None
        q=g["store_get"][0] if g["store_get"] else None
        if p:
            verify(snap and r["snapshot"]==tid and p["n"]==extent and p["rank"]==dp and stage!="B1","bad snapshot",k)
            verify(g["tier_seed"] and g["tier_seed"][0]["n"]==p["n"] and not g["store_failed"],"bad seed",k)
            saved[tid]=p
        if q:
            origin=calls[k[0],visit["seed"]]["tid"]
            src=saved[origin]
            verify(wake and x["path"]=="store" and q["origin"]==origin and q["rank"]==dp and not g["tier_miss"],"wrong snapshot",k)
            verify(q["bytes"]==src["bytes"] and q["n"]==src["n"]==x["d_external"] and q["objects"]==src["objects"],"restore extent",k)
        retire=g["tier_gc"][0] if g["tier_gc"] else None
        if retire:
            origin=retire["origin"]
            verify(wake and origin==calls[k[0],visit["seed"]]["tid"] and origin not in gc and origin in saved,"GC",k)
            verify(retire["bytes"]==saved[origin]["bytes"] and not retire["remaining"] and retire["count"]==saved[origin]["objects"],"retirement mismatch",k)
            gc[origin]=retire
        if g["prefetch_hit"]:verify(q and g["prefetch_hit"][0]["origin"]==q["origin"],"unexpected read-ahead",k)
        decision=g["tier_cost"][0] if g["tier_cost"] else None
        if decision:verify(stage=="B5" and wake and (decision["restore"] or not q),"decision mismatch",k)
        hot=bool(g["tier_active"] and g["tier_active"][0]["held"])
        if hot:verify(x["d_local"]>0 and not g["tier_evict"],"missing residency",k)
        rows.append(dict(sid=k[0],turn=k[1],tid=tid,rank=dp,visit=visit,phase=visit["phase"] if visit else "ordinary",
            path=x["path"],ok=good(r),ttft=r["ttft_s"],tpot=r["tpot_ms"],compact=r["compact"],tokens=n,
            local=x["d_local"],external=x["d_external"],tail=x["d_tail"],saved=int(bool(p)),loaded=int(bool(q)),
            local_initial=int(bool(p and x["d_local"])),removed=sum(t["removed"] for t in g["tier_evict"]),
            hot=hot,tiers=int(bool(g["tier_seed"])),expired=int(bool(g["tier_miss"])),
            released=int(bool(retire)),cost=int(bool(decision)),cost_restore=int(bool(decision and decision["restore"])),
            cost_skip=int(bool(decision and not decision["restore"])),decision=decision,
            prefetched=len(g["prefetch_hit"]),read_ahead=len(g["tier_prefetch"]),
            packed=int(bool(p and p.get("packets"))),copied=int(bool(move)),bridge=move["bytes"] if move else 0,
            archive_in=p["bytes"] if p else 0,archive_out=q["bytes"] if q else 0,
            blocked=int(bool(wake and g["tier_miss"]))))
    if stage=="B1":verify(not saved and not gc and not any(x["loaded"] for x in rows),"B1 archive")
    else:verify(saved.keys()==gc.keys() and saved,"not reclaimed",set(saved)-set(gc))
    verify(not any(r["loaded"] and r["blocked"] for r in rows),"stale restore")
    verify(len(notes)==len(set(n["origin"] for n in notes)),"duplicate hint")
    expected_notes={k for k,v in schedule_map.items() if stage in ("B4","B5") and v["phase"]=="save" and v["cold"] and data[k]["snapshot"] in saved}
    verify({(v["key"],v["turn"]) for v in notes}==expected_notes,"missing hint or missing snapshot")
    verify(not [k for k in data if grouped[calls[k]["tid"]]["store_failed"]],"at least one failed snapshot")
    for note in notes:
        v=schedule_map[note["key"],note["turn"]]
        verify(v["cold"] and v["phase"]=="save" and note["origin"]==calls[note["key"],note["turn"]]["tid"],"bad hint")
    stats=dict(all=metrics(rows),write=metrics([v for v in rows if v["phase"]=="save"]),
        wake=metrics([v for v in rows if v["phase"]=="wake"]),long=metrics([v for v in rows if v["tokens"]>=50000]),
        cold=metrics([v for v in rows if v["phase"]=="wake" and v["visit"]["cold"]]),
        hot=metrics([v for v in rows if v["phase"]=="wake" and not v["visit"]["cold"]]),
        restored=metrics([v for v in rows if v["loaded"]]),
        ordinary=metrics([v for v in rows if v["phase"]=="ordinary"]))
    result=dict(stage=stage,paired=paired,summary=stats,visits=len(schedule_map)//2,hints=len(notes),rows=rows)
    if offline:
        previous=json.loads(path.with_suffix(".tier.json").read_text(encoding="utf8"))
        verify(previous==result,"tier verification changed",path)
        return result
    path.with_suffix(".tier.json").write_text(json.dumps(result,indent=2))
    print(job,stage,stats["all"],"wake",stats["wake"]["ttft95"])

if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
