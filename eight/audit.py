from pathlib import Path
import json
import sys
import math
from hashlib import sha256
from collections import Counter
from statistics import median

def pct(values,quantile):
    s=sorted(values)
    if not s:return None
    k=(len(s)-1)*quantile/100
    f=math.floor(k)
    return round(s[f]+(k-f)*(s[math.ceil(k)]-s[f]),5)

def good(row):
    return row["ttft_s"]<2 and row["tpot_ms"]<50

def describe(rows,wall):
    keep=[r for r in rows if good(r)]
    output=lambda group:sum(r["usage"]["completion_tokens"] for r in group)
    return dict(n=len(rows),ok=len(keep),rate=round(100*len(keep)/len(rows),3) if rows else None,
                wall=round(wall,4),good_rps=round(len(keep)/wall,6),good_tps=round(output(keep)/wall,3),
                total_tps=round(output(rows)/wall,3),tokens=output(rows),good_tokens=output(keep),
                first_only=sum(r["ttft_s"]>=2 and r["tpot_ms"]<50 for r in rows),
                decode_only=sum(r["ttft_s"]<2 and r["tpot_ms"]>=50 for r in rows),
                both_late=sum(r["ttft_s"]>=2 and r["tpot_ms"]>=50 for r in rows),
                ttft95=pct([r["ttft_s"] for r in rows],95),tpot99=pct([r["tpot_ms"] for r in rows],99),
                follow95=pct([r["ttft_s"] for r in rows if r["event"]["turn"] and not r["compact"]],95))

def key(r):
    return r["event"]["session_id"],r["event"]["turn"]

def records(path):
    rows=[json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines()]
    if len({key(r) for r in rows})!=len(rows):raise ValueError("duplicate session/turn")
    return {key(r):r for r in rows}

def replay(path,base=None,ref=None):
    path=Path(path)
    rows=records(path)
    raw=records(str(path)+".generated") if ref else records(str(path)+".replies")
    expected=records(ref) if ref else raw
    if not rows or rows.keys()!=expected.keys() or rows.keys()!=raw.keys():
        raise ValueError("incomplete transcript")
    sessions={k[0] for k in rows}
    if len(sessions)!=next(iter(rows.values()))["settings"]["sessions"]:raise ValueError("missing sessions")
    settings=set()
    for k,r in rows.items():
        g=raw[k]
        t=expected[k]
        if g["event"]!=r["event"] or t["event"]!=r["event"]:raise ValueError(("different event",k))
        if r["prompt_hash"]!=t["prompt_hash"] or r["prompt_hash"]!=g["prompt_hash"]:raise ValueError(("different prompt",k))
        if r["reply_hash"]!=sha256(g["reply"].encode()).hexdigest() or g["reply_hash"]!=r["reply_hash"]:raise ValueError(("different reply",k))
        if sha256(t["reply"].encode()).hexdigest()!=t["reply_hash"]:raise ValueError(("invalid reference",k))
        if abs(r["stop"]-r["start"]-r["total_s"])>.00001:raise ValueError("timing")
        out=r["usage"]["completion_tokens"]
        if not 0<out<=r["event"]["output_tokens"]:raise ValueError("length")
        if abs(r["ttft_s"]+r["tpot_ms"]/1000*max(1,out-1)-r["total_s"])>.00001:raise ValueError("timing identity")
        if k[1] and rows[k[0],k[1]-1]["stop"]>r["start"]:raise ValueError("session order")
        if not all(math.isfinite(r[v]) and r[v]>=0 for v in ("ttft_s","tpot_ms","total_s")):raise ValueError("bad duration")
        settings.add(tuple(sorted((j,v) for j,v in r["settings"].items() if j!="max_tokens")))
    if len(settings)!=1:raise ValueError("inconsistent settings")
    data=list(rows.values())
    wall=max(r["stop"] for r in data)-min(r["start"] for r in data)
    info=describe(data,wall)
    info.update(sessions=len(sessions),settings=dict(settings.pop()),max_input=max(r["usage"]["prompt_tokens"] for r in data),
             min_output=min(r["usage"]["completion_tokens"] for r in data),
             prompt_hashes=len(rows),reference_matches=sum(r["reply_hash"]==expected[k]["reply_hash"] for k,r in rows.items()) if ref else None,
             long50k=sum(r["usage"]["prompt_tokens"]>=50000 for r in data),
             histories=dict(Counter(r["history_from"] for r in data)),salt_count=len({r["salt"] for r in data}))
    info["first_gap95_ms"]=pct([r["first_gap_ms"] for r in data if r.get("first_gap_ms") is not None],95)
    info["peak_gap99_ms"]=pct([r["peak_gap_ms"] for r in data if r.get("peak_gap_ms") is not None],99)
    info["compact"]=sum(bool(r["compact"]) for r in data)
    info["ge50k_follow95"]=pct([r["ttft_s"] for r in data if r["usage"]["prompt_tokens"]>=50000 and r["event"]["turn"] and not r["compact"]],95)
    if base:
        initial=records(base)
        if rows.keys()!=initial.keys():raise ValueError("unpaired")
        for k,r in rows.items():
            b=initial[k]
            if not (r["settings"]==b["settings"] and r["event"]==b["event"] and r["prompt_hash"]==b["prompt_hash"] and
                    r["usage"]["prompt_tokens"]==b["usage"]["prompt_tokens"]):raise ValueError(("unpaired inputs",k))
        info["vs_base"]=dict(paired=len(rows),length_matches=sum(r["usage"]["completion_tokens"]==initial[k]["usage"]["completion_tokens"] for k,r in rows.items()),
                reply_matches=sum(r["reply_hash"]==initial[k]["reply_hash"] for k,r in rows.items()),
                newly_good=sum(good(r) and not good(initial[k]) for k,r in rows.items()),
                no_longer_good=sum(not good(r) and good(initial[k]) for k,r in rows.items()))
    return info

def short(path):
    a=json.loads(Path(path).read_text(encoding="utf8"))
    s=a["summary"]
    cfg=s["settings"]
    rows=a["records"]
    if s["failed"] or s["succeeded"]!=len(rows) or not rows:raise ValueError("bad run")
    if {(r["session"],r["turn"]) for r in rows}!={(i,j) for i in range(cfg["num_sessions"]) for j in range(cfg["turns"])} or len(rows)!=cfg["num_sessions"]*cfg["turns"]:raise ValueError("incomplete")
    for r in rows:
        if r["tpot_s"] is None or not r["completion_tokens"]:raise ValueError("incomplete stream")
    data=[dict(usage=r,event=r,compact=r["is_break"],ttft_s=r["ttft_s"],tpot_ms=r["tpot_s"]*1000) for r in rows]
    info=describe(data,s["wall_s"])
    info["first_gap95_ms"]=pct([r["first_gap_ms"] for r in rows if r.get("first_gap_ms") is not None],95)
    info["peak_gap99_ms"]=pct([r["peak_gap_ms"] for r in rows if r.get("peak_gap_ms") is not None],99)
    info.update(c=cfg["num_sessions"],span=cfg["arrival_span"],hit=s["prefix_cache_hit_rate"],input_tokens=s["total_prompt_tokens"])
    return info

if __name__=="__main__":
    p=Path(sys.argv[1])
    if p.suffix==".json":
        result=short(p)
    else:
        base=Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!="-" else None
        ref=Path(__file__).with_name("reference.jsonl") if Path(str(p)+".generated").exists() else None
        result=replay(p,base,ref)
    print(json.dumps(result,indent=2,allow_nan=False))
    p.with_suffix(".audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
