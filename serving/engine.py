import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from . import branch,store

ROOT=Path(__file__).resolve().parents[1]
MODEL=Path("/dev/shm/models/qwen4-35b-a3b")
NAME="Qwen4-35B-A3B"
PORTS=(8101,8100)
API="vllm.entrypoints.openai.api_server"

def directory(tag):
    if not re.fullmatch("[a-z][a-z0-9_]{1,48}",tag):raise ValueError("Unexpected launch name")
    return ROOT/"results/agent"/tag

PROFILES=("core","balanced","interactive")

def command(port,model=MODEL,profile="core"):
    if profile not in PROFILES:raise ValueError("Bad engine profile")
    if port not in PORTS:raise ValueError(port)
    p=port==8100
    kv=dict(kv_connector="AgentConnector",kv_connector_module_path="serving.connector",
            kv_role="kv_producer" if p else "kv_consumer")
    if profile!="core":
        kv.update(kv_connector="StackConnector",kv_connector_module_path="serving.stack_connector",kv_load_failure_policy="recompute")
    graph={"cudagraph_mode":"full_decode_only"}
    if not p:graph.update(mode=0,cudagraph_capture_sizes=[1,2,4,8,16,32])
    args=[sys.executable,"-Bu","-m",API,"--model",str(model),"--tokenizer",str(model/"tokenizer-compat"),
        "--served-model-name",NAME,"--host","127.0.0.1","--port",str(port),"--dtype","bfloat16",
        "--kv-cache-dtype","auto","--enable-prefix-caching","--gpu-memory-utilization","0.88",
        "--max-model-len","65536","--kv-transfer-config",json.dumps(kv),
        "--no-async-scheduling","--middleware","serving.tickets.TicketControl","--compilation-config",json.dumps(graph),
        "--tensor-parallel-size","4" if p else "1","--max-num-seqs","64" if p else "32",
        "--max-num-batched-tokens","8448" if p else "8192"]
    if p:
        args+=["--prefix-cache-retention-interval","528","--scheduling-policy","priority",
               "--scheduler-cls","serving.scheduler.AgentScheduler" if profile=="core" else "serving.stack_scheduler.StackPrefillScheduler"]
    else:
        args+=["--scheduler-cls","serving.scheduler.AgentDecodeScheduler" if profile=="core" else "serving.stack_scheduler.StackDecodeScheduler",
            "--data-parallel-size","4","--enable-expert-parallel","--enable-auto-tool-choice",
            "--tool-call-parser","qwen3_xml","--reasoning-parser","qwen3"]
    if profile=="interactive":
        args+=["--speculative-config",json.dumps({"method":"mtp","num_speculative_tokens":1})]
        if not p:args+=["--prefix-cache-retention-interval","1056"]
    return args

def env_for(port,bridge,overlay,profile="core"):
    clean={k:v for k,v in os.environ.items() if not k.startswith("BW_") and k not in
        ("CUDA_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","VLLM_KV_CACHE_LAYOUT","PYTHONHOME","PYTHONPATH")}
    paths=[str(ROOT)]
    if port==8100 and profile!="core":paths.insert(0,str(overlay.with_name(overlay.name+"-prefill")))
    if port==8101:
        paths.insert(0,str(overlay))
        deps=ROOT/"results/agent/deps/parser"
        if deps.is_dir():
            if not (deps/"mistral_common").is_dir() or any((deps/n).exists() for n in ("vllm","sitecustomize.py","usercustomize.py")):
                raise RuntimeError("Unexpected dependencies directory")
            paths.append(str(deps))
    if port in PORTS:
        clean.update(HIP_VISIBLE_DEVICES="0,1,2,3" if port==8100 else "4,5,6,7",
            BW_FIRST="1",BW_BRIDGE_ASYNC="1",BW_HET_PROFILE="core",BW_BRIDGE=str(bridge),
            BW_STEPS="1",BW_QOS="1",VLLM_ENABLE_SCALE_OUT_ENDPOINTS="1",
            BW_INSTANCE=hashlib.sha256(str(bridge).encode()).hexdigest()[:32],BW_ROLE="producer" if port==8100 else "consumer")
        if profile!="core":
            mtp=profile=="interactive"
            clean.update(BW_AGENT_PROFILE=profile,BW_STORE="1",BW_PACK="1",BW_NUMA="bind:2,2,5,5",
                         BW_STORE_MIB="2048",BW_STAGING_MIB="192",BW_STORE_ASYNC="1",BW_STORE_VERIFY="1",
                         BW_EARLY_SAVE="0",BW_FEEDBACK=str(bridge/"feedback"),
                         BW_HET_PROFILE="mtp" if mtp else "core",BW_FIRST_GRAPH="0" if mtp else "1",
                         BW_MTP_JOIN="1" if mtp else "0",BW_PREFILL_ALIGN="1" if mtp else "0")
            if port==8101:paths.append(str(store.HOME))
    if os.environ.get("BW_CONTROL_TOKEN"):clean["BW_CONTROL_TOKEN"]=os.environ["BW_CONTROL_TOKEN"]
    clean.update(PYTHONPATH=os.pathsep.join(paths),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",
                 TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",PYTHONUNBUFFERED="1")
    return clean

def occupied(port):
    with socket.socket() as s:
        s.settimeout(.5)
        return s.connect_ex(("127.0.0.1",port))==0

def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:return r.status==200
    except OSError:return False

def process(d,port,cmd,env):
    with (d/f"{port}.log").open("xb") as log:
        child=subprocess.Popen(cmd,env=env,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (d/f"{port}.pid").write_text(str(child.pid))
    print("start",port,child.pid,flush=True)
    return child

def owned(d,port):
    path=d/f"{port}.pid"
    if not path.exists():return None
    pid=int(path.read_text())
    if pid<=1:raise ValueError("Invalid PID")
    proc=Path("/proc")/str(pid)
    try:
        args=(proc/"cmdline").read_bytes().split(b"\0")
        if not args[0]:return None
        module=b"serving" if port==8102 else API.encode()
        if (module not in args or str(port).encode() not in args or (port!=8102 and NAME.encode() not in args)
                or not (proc/"cwd").samefile(ROOT) or not (proc/"fd/1").samefile(d/f"{port}.log")
                or os.getpgid(pid)!=pid):raise RuntimeError(("Ownership check failed",port,pid))
    except (FileNotFoundError,ProcessLookupError):return None
    return pid

def stop(d,ports=(8102,*PORTS),starting=False):
    if not (d/"manifest.json").is_file():raise RuntimeError("Missing launch manifest")
    entries={p:owned(d,p) for p in ports}
    for group in ((8102,),PORTS):
        pending={p:pid for p,pid in entries.items() if p in group and pid}
        for port,pid in pending.items():
            if owned(d,port)==pid:
                with contextlib.suppress(ProcessLookupError):
                    if starting and port in PORTS and os.getsid(pid)==pid:os.killpg(pid,signal.SIGTERM)
                    else:os.kill(pid,signal.SIGTERM)
        until=time.monotonic()+120
        while any(owned(d,p)==pid for p,pid in pending.items()):
            if time.monotonic()>=until:raise TimeoutError("Server did not exit")
            time.sleep(1)
    if any(occupied(p) for p in entries):raise RuntimeError("Listener still active")
    if set(PORTS)<=set(ports):
        if (d/"store/master.pid").is_file() and not (d/"store/stopped").exists():
            store.main(d/"store","stop")
            (d/"store/stopped").touch()
        (d/"stopped.done").touch()
    print("stopped",entries,flush=True)

def wait_for(children,deadline):
    until=time.monotonic()+deadline
    while time.monotonic()<until:
        for port,child in children.items():
            if child.poll() is not None:raise RuntimeError(("Startup failed",port,child.returncode))
        if all(health(p) for p in children):return
        time.sleep(2)
    raise TimeoutError("Endpoint did not come up")

USED="boundary bridge_async first_graph first_input handoff hetero hetero_copy hetero_layout local_ipc pages prefill_priority prefill_steps publication shard_ple".split()

STACK_MODULES="archive_lane draft_gate hetero_plus idle_store keep load_failure mtp_pages mtp_join numa_store packet_store packet_triton prewarm tail_reuse tier".split()
CONTROL_MODULES="__init__ online cost_model kv_hint_engine router_ppd session_indexer".split()

def sources(profile="core"):
    files=[ROOT/"vllm_patches"/(name+".py") for name in USED]
    files.extend(sorted((ROOT/"serving").glob("*.py")))
    if profile!="core":
        files.extend(ROOT/"vllm_patches"/(name+".py") for name in STACK_MODULES)
        files.extend(ROOT/"control_plane"/(name+".py") for name in CONTROL_MODULES)
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def gateway(d):
    if occupied(8102) or not all(health(p) for p in PORTS):raise RuntimeError("Check the engine ports")
    if not all(owned(d,p) for p in PORTS):raise RuntimeError("Unexpected engines")
    state=Path((d/"runtime").read_text())/"local"/"state.db"
    pools=d/"pools.json"
    if not pools.exists():
        config=json.loads((ROOT/"serving/pools.json").read_bytes())
        profile=json.loads((d/"manifest.json").read_bytes()).get("profile","core")
        config[0].update(profile=profile,suffix=1024)
        if profile=="interactive":config[0]["slots"]=4
        if os.environ.get("BW_CONTROL_TOKEN"):config[0]["auth_env"]="BW_CONTROL_TOKEN"
        pools.write_text(json.dumps(config,indent=2))
    cmd=[sys.executable,"-Bu","-m","serving","--config",str(pools),"--state",str(state),"--port","8102","--workers","2"]
    c=process(d,8102,cmd,env_for(8102,None,None))
    try:wait_for({8102:c},40)
    except BaseException:
        stop(d,(8102,))
        raise
    (d/"ready").touch()
    print("gateway_ready",flush=True)

def start(d,model,with_gateway,profile="core"):
    if not (model/"tokenizer-compat").is_dir():raise ValueError("Model or compatibility tokenizer missing")
    if any(occupied(p) for p in (*PORTS,8102)):raise RuntimeError("Port already in use")
    if Path(sys.modules.get("sitecustomize",os).__file__).resolve()==ROOT/"vllm_patches/sitecustomize.py":
        raise RuntimeError("Remove vllm_patches from PYTHONPATH")
    d.mkdir(mode=0o700,parents=True,exist_ok=False)
    runtime=Path(tempfile.mkdtemp(prefix="bwagent."))
    bridge=Path(tempfile.mkdtemp(prefix="bwagent.",dir="/dev/shm"))
    (d/"bridge").write_text(str(bridge))
    (d/"runtime").write_text(str(runtime))
    overlay=runtime/"vendor"
    audit=branch.build(branch.installed(),overlay,profile)
    cmds={port:command(port,model,profile) for port in PORTS}
    manifest=dict(start=time.time(),branch=audit,sources=sources(profile),commands=cmds,profile=profile,
                  options={k:v for k,v in env_for(8101,bridge,overlay,profile).items() if k.startswith("BW_") and k!="BW_CONTROL_TOKEN"})
    (d/"manifest.json").write_text(json.dumps(manifest,indent=2))
    children={}
    try:
        if profile!="core":(bridge/"feedback").mkdir(mode=0o700)
        with (d/"preflight.log").open("xb") as log:
            subprocess.run([sys.executable,"-Bu","-m","serving.preflight"],cwd=ROOT,env=env_for(8101,bridge,overlay,profile),
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        print("parsers_ready",flush=True)
        if profile!="core":
            store.main(d/"store","start")
            print("mooncake_ready",flush=True)
        for port in PORTS:
            children[port]=process(d,port,cmds[port],env_for(port,bridge,overlay,profile))
        wait_for(children,1500)
        from .readiness import verify
        activation=verify(bridge,manifest["options"]["BW_INSTANCE"],profile)
        for rank in activation:os.kill(rank["peers"]["pid"],0)
        (d/"activation.json").write_text(json.dumps(activation,indent=2))
        if not all((bridge/f"d{i}.layout").is_file() for i in range(4)):raise RuntimeError("Missing layout")
        (d/"engines.ready").touch()
        print("engines_ready",flush=True)
        if with_gateway:gateway(d)
    except BaseException:
        stop(d,starting=True)
        raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","engines","gateway","stop","status"))
    parser.add_argument("tag")
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--profile",choices=PROFILES,default="core")
    args=parser.parse_args()
    os.umask(0o077)
    d=directory(args.tag)
    if args.action in ("start","engines"):start(d,args.model.resolve(),args.action=="start",args.profile)
    elif args.action=="gateway":gateway(d)
    elif args.action=="stop":stop(d)
    else:print(json.dumps({p:dict(pid=owned(d,p),ok=health(p)) for p in (*PORTS,8102)}))

if __name__=="__main__":main()
