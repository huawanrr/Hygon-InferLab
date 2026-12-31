import json
import argparse
from pathlib import Path
from collections import Counter
from hashlib import sha256
from audit import records,pct,replay

def mode(path,expect=None):
    got=[kind for kind,suffix in (("live",".replies"),("fixed",".generated")) if Path(str(path)+suffix).is_file()]
    if len(got)!=1 or expect and got[0]!=expect:raise ValueError(("wrong history mode",path,got,expect))
    return got[0]

def strict(path,expect=None,retire=False):
    fixed=mode(path,expect)=="fixed"
    from replay import grow,encode,decode,generate_trace
    ref=Path(__file__).with_name("reference.jsonl") if fixed else None
    summary=replay(path,None,ref)
    cfg=summary["settings"]
    data=records(path)
    if retire:
        import asyncio,idle
        asyncio.run(idle.await_retirement(path,[r["snapshot"] for r in data.values() if r.get("snapshot")]))
    previous={}
    last={}
    events=generate_trace(cfg["sessions"],seed=cfg["seed"],arrival_span_s=0)["events"]
    expected=records(ref if ref else str(path)+".replies")
    waits={(e["session_id"],e["turn"]+1):e["est_wait_s"]*cfg["gap_scale"] for e in events if e["event"]=="tool_wait"}
    rows=[]
    reasons=Counter()
    for e in events:
        if e["event"]!="request":continue
        key=e["session_id"]
        turn=e["turn"]
        idx=(key,turn)
        row=data[idx]
        before=previous.get(key,[])
        clipped=len(before)>min(e["prompt_tokens"],cfg["context"]-e["output_tokens"]-256)-128
        reason=e.get("prefix_break") or ("context_limit" if clipped else ("follow" if turn else "initial"))
        reasons[reason]+=1
        ids=grow(before,e,cfg["context"])
        text=decode(ids)
        newhash=sha256(text.encode()).hexdigest()
        wait=waits.get(idx,0.)
        gap=row["start"]-last[key] if turn else 0.
        if row["event"]!=e or newhash!=row["prompt_hash"] or row["compact"]!=bool(clipped or e.get("prefix_break")):
            raise ValueError(("changed request",idx))
        if gap+.01<wait or turn and key not in previous:
            raise ValueError(("incorrect tool wait",idx,wait,gap))
        if row["history_from"]!=("reference" if fixed else "live"):
            raise ValueError(("unexpected writeback",idx))
        if not fixed and row["reply_hash"]!=expected[idx]["reply_hash"]:raise ValueError(("reply mismatch",idx))
        last[key]=row["stop"]
        used=0
        for a,b in zip(before,ids):
            if a!=b:break
            used+=1
        previous[key]=encode(text+"\nAssistant response:\n"+expected[idx]["reply"]+"\nTool output:\n")
        rows.append(dict(session=key,turn=turn,reason=reason,shared_input_ids=used,prior_ids=len(before),request_ids=len(ids),
            prompt_hash=newhash,history_reply_hash=expected[idx]["reply_hash"],wait=wait,gap=gap))
    if len(rows)!=len(data) or len({r["salt"] for r in data.values()})!=1:raise ValueError("row coverage")
    extra=[r["gap"]-r["wait"] for r in rows if r["turn"]]
    audit=dict(verified=len(rows),sessions=len(previous),history="fixed" if fixed else "live",reasons=dict(reasons),
        full_prior=sum(0<r["prior_ids"]==r["shared_input_ids"] for r in rows),
        writes=len(rows)-len(previous),verified_waits=len(extra),extra_gap_p95=pct(extra,95),
        extra_gap_max=pct(extra,100),prompt_tokens=sum(r["usage"]["prompt_tokens"] for r in data.values()))
    path.with_suffix(".history.json").write_text(json.dumps(dict(audit=audit,rows=rows),indent=2,allow_nan=False))
    print(path,audit,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("paths",nargs="+",type=Path)
    cli.add_argument("--expect",choices=("live","fixed"))
    cli.add_argument("--retire",action="store_true")
    args=cli.parse_args()
    for file in args.paths:strict(file,args.expect,args.retire)
