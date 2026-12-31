import argparse
import asyncio
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"results/r4"
EP=ROOT/"epv3_64/profile.json"
ALLOWED=(1,2,4,8,16,32,64)
VARIABLES=("BW_VERIFY_LIMIT","BW_MTP_JOIN","BW_FIXED_DRAFT","BW_PREFILL_ALIGN","BW_EP_ACCUM","BW_POLICY",
           "BENCH_JOIN","BENCH_CHUNK","BW_PEER_PLE","BW_SCALE_REVIEW","BW_SP","BW_TAIL_YIELD","BW_QSA_FIXED","BW_LIVE_GUARD")

def plan(peak,isolated=False):
    if type(peak) is not int or not 1<=peak<=64 or type(isolated) is not bool:
        raise ValueError("invalid total peak concurrency")
    low=isolated and peak<=4
    profile="mtp" if low else "balance"
    flags=dict(BW_HET_PROFILE=profile,BW_EPLB="1",BW_REDUNDANT="0",BW_FIRST="1",BW_FIRST_GRAPH="0" if low else "1",
        BW_QOS="1",BW_FOCUSED="1",BW_PROF="1",BW_NUMA="bind:2,2,5,5",BW_HP_CHUNK="1584",BW_HP_BATCH="8448",
        BW_HD_BATCH="8192",BW_EARLY_SAVE="1",BW_FRONTIER_COST="1",BW_FRONTIER_TRACK="1",BW_STORE_ASYNC="1",OMP_NUM_THREADS="1")
    if low:flags.update(BW_VERIFY_LIMIT="32",BW_PREFILL_ALIGN="1",BW_MTP_JOIN="1")
    return dict(peak=peak,isolated_decode=isolated,profile=profile,flags=flags,sizes=[n for n in ALLOWED if n<=peak])

def environment(policy,environ):
    env={k:v for k,v in environ.items() if k not in VARIABLES}
    env.update(policy["flags"],BW_EP_PLAN=str(EP))
    return env

def check_manifest(d,policy):
    expected=plan(policy["peak"],policy["isolated_decode"])
    if policy!=expected:raise ValueError("policy mismatch")
    manifest=json.loads((d/"manifest.json").read_bytes())
    cfg=manifest["env"]
    actual={k:cfg.get(k) for k in policy["flags"]}
    if actual!=policy["flags"] or any(k in cfg and k not in actual for k in VARIABLES):
        raise ValueError("inconsistent launch environment")
    if not cfg.get("BW_EP_PLAN","").endswith("/epv3_64/profile.json"):
        raise ValueError("wrong expert dispatch")
    return manifest

def checked_run(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,39}",name):raise ValueError("invalid run name")
    return ROOT/name

def inspect_process(d,role):
    pid=int((d/(role+".pid")).read_text())
    if pid<=1:raise ValueError("invalid server PID")
    os.kill(pid,0)
    proc=Path("/proc")/str(pid)
    if not (proc/"fd/1").samefile(d/(role+".log")):raise ValueError("server belongs to another run")
    args=(proc/"cmdline").read_bytes().decode().split("\0")
    if role=="router":
        if "scripts/deploy/conductor.py" not in args:raise ValueError("unexpected router")
        return True
    def option(field,default=None):
        if field not in args:return default
        if args.count(field)!=1:raise ValueError("duplicate "+field)
        return args[args.index(field)+1]
    if "vllm.entrypoints.openai.api_server" not in args or option("--port")!=role:raise ValueError("unexpected server")
    return dict(tp=int(option("--tensor-parallel-size")),dp=int(option("--data-parallel-size",1)),
        ep="--enable-expert-parallel" in args,eplb="--enable-eplb" in args,
        speculative=json.loads(option("--speculative-config","null")),kv_bytes=option("--kv-cache-memory-bytes"))

def validate_runtime(policy,runtime,ep):
    expected=dict(method="mtp",num_speculative_tokens=1) if policy["profile"]=="mtp" else None
    for side in ("8100","8101"):
        proc=runtime[side]
        dims=(4,1,False,False) if side=="8100" else (1,4,True,True)
        if tuple(proc[k] for k in ("tp","dp","ep","eplb"))!=dims or proc["speculative"]!=expected:
            raise ValueError("runtime topology does not match policy")
    if (not runtime["router"] or runtime["graph_lens"]!=(4 if expected else 0) or runtime["plans"]!=[ep]
        or runtime["ranks"]!=list(range(4)) or runtime["tracker"]!=1):raise ValueError("worker initialization evidence")

def inspect_runtime(d):
    import re
    actual={role:inspect_process(d,role) for role in ("8100","8101","router")}
    log=(d/"8101.log").read_text(errors="replace")
    actual.update(plans=sorted(set(re.findall(r"BW_EP_PLAN ([a-f0-9]{64}) ",log))),
        ranks=sorted(map(int,re.findall(r"BW_HET_POOL False (\d+) 1056 1056",log))),
        graph_lens=log.count("BW_DRAFT_GRAPH_LENS 1 2"),
        tracker=(d/"8100.log").read_text(errors="replace").count("BW_FRONTIER_TRACK\n"))
    return actual

def freeze(d):
    import shutil
    manifest=json.loads((d/"manifest.json").read_bytes())
    snapshot=ROOT/"snapshots"/("source_"+d.name)
    if not manifest["sources"]:raise ValueError("empty source manifest")
    for name,want in manifest["sources"].items():
        src=BASE/name
        dst=snapshot/name
        if (src.resolve()!=src or not src.is_relative_to(BASE) or dst.resolve()!=dst or
            not dst.is_relative_to(snapshot) or src.suffix not in (".py",".sh",".8100",".8101",".cpp") or
            sha256(src.read_bytes()).hexdigest()!=want):raise ValueError(("source changed",name))
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            with src.open("rb") as f,dst.open("xb") as out:shutil.copyfileobj(f,out)
        if sha256(dst.read_bytes()).hexdigest()!=want:raise ValueError(("snapshot mismatch",name))
    return snapshot

def start(name,policy):
    d=checked_run(name)
    if d.exists():raise FileExistsError(d)
    ep=json.loads(EP.read_bytes())
    if (ep["experts"],ep["local"],ep["k"])!=(256,64,8):raise ValueError("invalid dispatch plan")
    env=environment(policy,os.environ)
    print(json.dumps(policy),flush=True)
    subprocess.run(["bash","eight/front.sh",name],cwd=BASE,env=env,check=True)
    if not (d/"front_tier.done").is_file():raise ValueError("missing wake smoke")
    check_manifest(d,policy)
    freeze(d)
    runtime=inspect_runtime(d)
    validate_runtime(policy,runtime,sha256(EP.read_bytes()).hexdigest())
    with (d/"workload.json").open("x") as out:
        json.dump(dict(policy=policy,runtime=runtime,ep=sha256(EP.read_bytes()).hexdigest(),manifest=sha256((d/"manifest.json").read_bytes()).hexdigest()),out,indent=1)

def verified(d):
    obj=json.loads((d/"workload.json").read_bytes())
    if sha256(EP.read_bytes()).hexdigest()!=obj["ep"] or sha256((d/"manifest.json").read_bytes()).hexdigest()!=obj["manifest"]:
        raise ValueError("deployment or EP plan changed")
    check_manifest(d,obj["policy"])
    validate_runtime(obj["policy"],obj["runtime"],obj["ep"])
    return obj["policy"]

def bench(name,label):
    import sys
    sys.path[:0]=[str(BASE/p) for p in ('eight','.','scripts/bench','benchmarks/trace_replayer')]
    from preflight import verify_idle,authorize
    from sweep import run
    d=checked_run(name)
    policy=verified(d)
    sizes=policy["sizes"]
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,39}",label):raise ValueError("invalid benchmark label")
    if (d/"stopped.done").exists() or not (d/"ready").exists():raise ValueError("inactive service")
    if inspect_runtime(d)!=json.loads((d/"workload.json").read_bytes())["runtime"]:raise ValueError("changed workload runtime")
    verify_idle(json.loads((d/"first_idle.json").read_bytes()))
    authorize(d,max(sizes))
    if max(sizes)>4:
        from preflight import measurements
        if not (d/"front_smoke.done").is_file():raise ValueError("c4 handoff smoke required")
        smoke=measurements(d,True,False,small=True)[4]
        if not (smoke["follow95"]<1.5 and smoke["tpot99"]<45):raise ValueError("short latency gate")
    if (d/label).exists():raise FileExistsError(d/label)
    from decode_probe import main as prime
    asyncio.run(prime(d/(label+"_primer.json"),"8101",4,sizes[:-1] or sizes))
    asyncio.run(run(d,label,3,sizes=sizes))

def main():
    cli=argparse.ArgumentParser()
    commands=cli.add_subparsers(dest="action",required=True)
    for action in ("plan","start"):
        branch=commands.add_parser(action)
        if action=="start":branch.add_argument("name")
        branch.add_argument("--peak",type=int,required=True)
        branch.add_argument("--isolated-decode",action="store_true")
    commands.add_parser("freeze").add_argument("name")
    b=commands.add_parser("bench")
    b.add_argument("name")
    b.add_argument("label",nargs="?",default="sweep")
    args=cli.parse_args()
    if args.action=="freeze":return print(freeze(checked_run(args.name)))
    if args.action=="bench":return bench(args.name,args.label)
    policy=plan(args.peak,args.isolated_decode)
    if args.action=="start":return start(args.name,policy)
    print(json.dumps(policy,indent=2))

if __name__=="__main__":main()
