import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from audit import records,replay
from report import root,load,rel

BASE=root.parents[1]
SEARCH=[str(BASE),str(BASE/"scripts/bench"),str(BASE/"benchmarks/trace_replayer")]
NAMES="""source_check report review matrix_report admission precision comparison forward_report kernel_report fixed_report consumer_report scorecard suffix_report cross_quality cadence_report boundary_report repeat_report hetero_report r4_timeline quality_online archive_report bridge_report stack_report ablation long_report restore_report wake_audit wake_gaps front_report plot_inputs""".split()

def verify_client(d):
    from hashlib import sha256
    checks=load(root/"cpu_hold6.json")
    review=load(root/"neon/27_writeback.json")
    metadata=[r for r in load(root/"neon_review.json")["reviews"] if r["name"]=="27_writeback" and r["valid"]]
    if (not review["response"].strip() or "neon" not in review["model"] or len(metadata)!=1 or
            review["review_sha256"]!=metadata[0]["review_sha256"] or review["model"]!=metadata[0]["model"]):
        raise ValueError("writeback review missing")
    manifest=load(d/"manifest.json")["sources"]
    for path in ("eight/replay.py","eight/audit.py","eight/idle.py"):
        if manifest[path]!=metadata[0]["source"][path]:raise ValueError(("live dependencies changed",path))
    path="eight/long.sh"
    if manifest[path]!=metadata[0]["source"][path]:
        meters=load(root/"neon/33_meters.json")
        latest=[r for r in load(root/"neon_review.json")["reviews"] if r["name"]=="33_meters" and r["valid"]]
        test=load(root/"cpu_hold16.json")
        f=root/"snapshots"/"ready_hold16"/path
        if (not meters["response"].strip() or "neon" not in meters["model"] or len(latest)!=1 or
                meters["review_sha256"]!=latest[0]["review_sha256"] or meters["model"]!=latest[0]["model"] or
                not test["tests"].startswith("414 passed,") or d.name not in ("ep8live","duallive") or
                not (test["sha256"][path]==manifest[path]==latest[0]["source"][path]==sha256(f.read_bytes()).hexdigest())):
            raise ValueError(("unapproved metric revision",d.name,path))
    for path in ("eight/live_probe.py","eight/verify_history.py","eight/live.sh","tests/test_live_guard.py"):
        f=root/"snapshots"/"ready_hold6"/path
        reference=checks["sha256"][path]
        if reference!=sha256(f.read_bytes()).hexdigest():raise ValueError(("client patch changed",path))
        if d.name in ("ep8live","duallive") and reference!=manifest[path]:raise ValueError(("live overlay mismatch",path))
        if path!="eight/live.sh" and reference!=sha256((BASE/path).read_bytes()).hexdigest():raise ValueError(("client module changed",path))
    if not checks["tests"].startswith("342 passed,") or sorted(r["rank"] for r in checks["distributed"]["ranks"])!=list(range(4)):
        raise ValueError("client regression record")

def verify_writes(p,ref):
    from verify_history import mode
    history_mode=mode(p,"fixed" if ref else "live")
    h=load(p.with_suffix(".history.json"))
    x=records(p)
    y=records(ref or str(p)+".replies")
    info=h["audit"]
    rows={(r["session"],r["turn"]):r for r in h["rows"]}
    if not (rows.keys()==x.keys()==y.keys() and len(h["rows"])==len(rows)==info["verified"] and
            sum(r["usage"]["prompt_tokens"] for r in x.values())==info["prompt_tokens"]):
        raise ValueError(("history count mismatch",p))
    if info["verified_waits"]!=info["writes"] or info["writes"]+info["sessions"]!=len(x):
        raise ValueError(("history length",p))
    if info["history"]!=history_mode:raise ValueError(("history mode",p))
    if history_mode=="live":
        from history_proof import validate as retokenized
        verify_client(p.parent)
        retokenized(p,BASE)
        if history_mode!="live" or info["full_prior"]!=sum(0<r["prior_ids"]==r["shared_input_ids"] for r in rows.values()):
            raise ValueError(("full writebacks",p))
        if any(k[1] and (r["prior_ids"]<=0 or not 0<=r["shared_input_ids"]<=r["prior_ids"]
                or not x[k]["compact"] and r["prior_ids"]!=r["shared_input_ids"]) for k,r in rows.items()):
            raise ValueError(("prior missing",p))
    for k,r in rows.items():
        if x[k]["prompt_hash"]!=r["prompt_hash"] or r["history_reply_hash"]!=y[k]["reply_hash"]:raise ValueError(("wrong history",k))
        if k[1]:
            gap=x[k]["start"]-x[k[0],k[1]-1]["stop"]
            if abs(gap-r["gap"])>1e-5 or gap+.01<r["wait"]:raise ValueError(("incorrect wait",k))
    return info

def verify_admission():
    from preflight import check
    for d in root.iterdir():
        if not d.is_dir():continue
        stamp=d/"preflight.json"
        if not stamp.exists():
            if d.name in ("hfinal","hbalance","hclean","mtp") and any(d.glob("long*.done")):
                raise ValueError(("missing preflight",d))
            continue
        v=load(stamp)["version"]
        record=load(root/"neon"/(v["review"]+".json"))
        if record["name"]!=v["review"] or record["model"]!=v["model"] or record["review_sha256"]!=v["digest"] or not record["response"].strip():
            raise ValueError(("inconsistent external review",d))
        check(d.name,v["review"])

def validate():
    verify_admission()
    from tier_audit import run
    jobs={}
    reference=Path(__file__).with_name("reference.jsonl")
    for p in sorted(root.glob("*/long*.jsonl")):
        if not p.with_suffix(".done").exists():continue
        ref=reference if Path(str(p)+".generated").exists() else None
        initial=load(p.with_suffix(".audit.json"))
        value=replay(p,root/"dual"/"long8.jsonl" if "vs_base" in initial else None,ref)
        if value!=initial:raise ValueError(("client verification changed",p))
        info=verify_writes(p,ref)
        raw=records(p)
        out=dict(n=value["n"],ok=value["ok"],source=info["history"],prompt_tokens=info["prompt_tokens"],waits=info["verified_waits"])
        if any(r.get("stage")for r in raw.values()):
            details=run(p.parent,p.stem,offline=True)
            out.update(stage=details["stage"],visits=details["visits"])
        if p.with_suffix(".parts.json").exists():
            z=load(p.with_suffix(".parts.json"))["records"]
            if len(z)!=len(raw) or len({s["tid"] for s in z})!=len(raw):raise ValueError(("incomplete trace",p))
            for s in z:
                r=raw[s["key"],s["turn"]]
                if r["ttft_s"]!=s["ttft_s"] or r["tpot_ms"]!=s["tpot_ms"] or s["n"]!=r["usage"]["prompt_tokens"]:
                    raise ValueError(("incorrect request",p))
        jobs[rel(p)]=out
    print("verified",len(jobs),"replays",sum(r["n"] for r in jobs.values()),"responses",
        sum(r["waits"] for r in jobs.values()),"writebacks",flush=True)
    return jobs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--charts",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    os.chdir(BASE)
    sys.path[1:1]=SEARCH
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(SEARCH))
    seen=validate()
    if args.check_only:return
    for name in NAMES+(["charts"] if args.charts else []):
        subprocess.run([sys.executable,"-B","-X","utf8","eight/"+name+".py"],cwd=BASE,env=env,check=True)
    overview=load(root/"ablation.json")
    for k,v in seen.items():
        item=overview[k.removesuffix(".jsonl")]["info"]
        if (item["n"],item["ok"])!=(v["n"],v["ok"]):raise ValueError(("ablation mismatch",k))
    if len(seen)!=len(overview):raise ValueError("stale ablations")
    print("checked",len(NAMES),"reports",sorted(load(root/"plot_inputs.json")),"chart sources")

if __name__=="__main__":main()
