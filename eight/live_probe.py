import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from audit import records,replay as audit

def setup(kind):
    if kind=="B1":return "smoke_live_B1",2,3,0
    if kind=="B2":return "cold_repeat",8,2,3
    if kind in ("B5","dual","ep8"):return "smoke_live",2,3,int(kind=="B5")
    raise ValueError(kind)

def check(folder,kind):
    label,n,turns,count=setup(kind)
    path=folder/(label+".jsonl")
    trials=records(path)
    hist=json.loads(path.with_suffix(".history.json").read_bytes())
    s=audit(path)
    if (s["n"]!=n*turns or s["sessions"]!=n or s["histories"]!={"live":n*turns} or s["salt_count"]!=1 or
            hist["audit"]["verified"]!=n*turns or hist["audit"]["verified_waits"]!=n*(turns-1) or hist["audit"]["writes"]!=n*(turns-1)):
        raise ValueError("incomplete live sample")
    entries={(r["session"],r["turn"]):r for r in hist["rows"]}
    if set(trials)!=set(entries) or len(hist["rows"])!=n*turns:raise ValueError("wrong history")
    for k,r in trials.items():
        if r["prompt_hash"]!=entries[k]["prompt_hash"] or r["reply_hash"]!=entries[k]["history_reply_hash"]:
            raise ValueError("wrong reply in live history")
        if k[1] and not entries[k]["shared_input_ids"]:raise ValueError("no prior input")
        if label.startswith("smoke_live") and k[1] and not r["compact"] and entries[k].get("prior_ids")!=entries[k]["shared_input_ids"]:
            raise ValueError("missing uncut previous history")
    if kind=="B2":
        before=records(folder/"long_B2.jsonl")
        a,b=[],[]
        for k,r in sorted(trials.items()):
            if k[1]:continue
            old=before[k]
            if any(r[f]!=old[f] for f in ("event","prompt_hash","policy","stage","visit","interleave")) or r["salt"]==old["salt"]:
                raise ValueError("changed initial condition")
            a.append(old["tpot_ms"])
            b.append(r["tpot_ms"])
        if len(a)!=n:raise ValueError("missing session")
        s.update(initial_tpot=a,repeat_tpot=b)
    if count:
        from trace_parts import index,events
        g,routes=index(events(folder))
        traces=[g[routes[r["salt"]+k[0],k[1]]["tid"]] for k,r in trials.items()]
        puts=[v for t in traces for v in t["store_put"]]
        retired=[v for t in traces for v in t["tier_gc"]]
        if (any(t["transfer_error"] or t["load_invalid"] or t["store_failed"] for t in traces)
            or len(puts)!=count or len(retired)!=count or len({r["tid"] for r in puts})!=count
            or any(r["remaining"] or r["bytes"]<=0 for r in retired)
            or {r["tid"]:r["bytes"] for r in puts}!={r["origin"]:r["bytes"] for r in retired}):
            raise ValueError("missing live snapshot release")
        s["retired"]=sum(r["bytes"] for r in retired)
    return s

def main(folder,kind):
    import replay
    import verify_history
    import idle
    urls={"dual":"http://127.0.0.1:8100,http://127.0.0.1:8101","ep8":"http://127.0.0.1:8100","B5":"http://127.0.0.1:8102"}
    urls["B1"]=urls["B2"]=urls["B5"]
    label,n,turns,count=setup(kind)
    p=folder/(label+".jsonl")
    if any(folder.glob(label+"*")):raise FileExistsError(p)
    if any(os.getenv(k) for k in ("BENCH_JOIN","BENCH_CHUNK","BW_POLICY")):raise ValueError("unexpected override")
    trace=replay.generate_trace(n,seed=2026,arrival_span_s=0)
    trace["events"]=[e for e in trace["events"] if e["turn"]<turns and not (e["turn"]==turns-1 and e["event"]=="tool_wait")]
    if count and len(idle.schedule(trace))!=2*count:raise ValueError("wrong visits")
    first=kind.startswith("B")
    args=SimpleNamespace(url=urls[kind],out=str(p),seed=2026,sessions=n,gap_scale=1,context=65536,dry=False,
        variant="first" if first else None,stage=kind if first else None,quality=False,
        interleave=first,capture_replies=True,replay_replies=None)
    with patch.object(replay,"generate_trace",return_value=trace):
        asyncio.run(replay.run(args))
    if first:
        asyncio.run(idle.await_retirement(p,[r["snapshot"] for r in records(p).values() if r.get("snapshot")]))
    with patch.object(replay,"generate_trace",return_value=trace):
        verify_history.strict(p,"live")
    result=check(folder,kind)
    p.with_suffix(".audit.json").write_text(json.dumps(result,indent=1,allow_nan=False))
    print(kind,result["n"],result["histories"],result.get("retired"))

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])
