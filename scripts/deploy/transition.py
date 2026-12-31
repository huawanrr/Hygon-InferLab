import json, time, signal, os, subprocess, sys, urllib.request
from pathlib import Path

def stop(directory):
    pids=[]
    for port in (8100,8101):
        pid=int((directory/f"{port}.pid").read_text())
        proc=Path(f"/proc/{pid}/cmdline")
        if not proc.exists(): continue
        args=proc.read_bytes().split(b"\x00")
        if not args[0]: continue
        if b"vllm.entrypoints.openai.api_server" not in args or str(port).encode() not in args or b"Qwen4-35B-A3B" not in args:
            raise RuntimeError(f"unrecognized server {pid}")
        pids.append(pid)
    for pid in pids: os.kill(pid,signal.SIGTERM)
    for _ in range(120):
        if all(not Path(f"/proc/{pid}/cmdline").exists() or not Path(f"/proc/{pid}/cmdline").read_bytes() for pid in pids):
            time.sleep(12)
            return
        time.sleep(1)
    raise TimeoutError("server shutdown")

def wait_ready():
    for _ in range(600):
        try:
            for port in (8100,8101):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=3) as res:
                    if res.status!=200: raise ValueError
            return
        except Exception:
            time.sleep(3)
    raise TimeoutError("startup")

if __name__=="__main__":
    prior=Path(sys.argv[1])
    dst=Path(sys.argv[2])
    if prior.name=="dp":
        for _ in range(360):
            if "finished" in (prior/"sweep.log").read_text(): break
            time.sleep(5)
        else: raise TimeoutError("DP sweep")
        for c in (16,32,64,128):
            result=json.loads((prior/f"c{c}.json").read_text())["summary"]
            assert result["failed"]==0 and result["succeeded"]==8*c
    if prior.name!="none": stop(prior)
    if dst.name=="stop": sys.exit(0)
    dst.mkdir(exist_ok=True)
    if (dst/"use_ipc").exists() and "BW_FEEDBACK" not in os.environ:
        import tempfile
        os.environ["BW_FEEDBACK"]=tempfile.mkdtemp(dir="/dev/shm",prefix="bwfb.")
    subprocess.run(["bash","scripts/deploy/pair.sh",str(dst)],check=True)
    wait_ready()
    if (dst/"8100.json").exists():
        with (dst/"router.log").open("w") as log:
            child=subprocess.Popen([sys.executable,"-u","scripts/deploy/conductor.py","pd"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (dst/"router.pid").write_text(str(child.pid))
        time.sleep(2)
        assert child.poll() is None
        with (dst/"verify.log").open("w") as log:
            subprocess.run([sys.executable,"-u","scripts/bench/verify_server.py","--base-url","http://127.0.0.1:8102","--out",str(dst/"verify.json")],stdout=log,stderr=subprocess.STDOUT,check=True)
        print("PD verified",flush=True)
