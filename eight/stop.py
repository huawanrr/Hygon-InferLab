from pathlib import Path
import signal
import sys
import os
import time
import urllib.request

def read(pid):
    try:return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:return []

def stop(d):
    targets={}
    for filename,port in (("router",8102),("8100",8100),("8101",8101),("8111",8111)):
        f=d/(filename+".pid")
        if not f.is_file():continue
        pid=int(f.read_text())
        argv=read(pid)
        if not argv or not argv[0]:continue
        expected=b"scripts/deploy/conductor.py" in argv if filename=="router" else b"vllm.entrypoints.openai.api_server" in argv and str(port).encode() in argv and b"Qwen4-35B-A3B" in argv
        stdout=Path(f"/proc/{pid}/fd/1")
        if not expected or not stdout.samefile(d/(filename+".log")):
            raise RuntimeError(("not our server",pid,filename))
        if os.readlink(f"/proc/{pid}/cwd")!=os.path.realpath("."):raise RuntimeError("wrong directory")
        targets[pid]=argv
    for pid,argv in targets.items():
        if read(pid)==argv:os.kill(pid,signal.SIGTERM)
    for _ in range(120):
        if not any(read(pid)==argv for pid,argv in targets.items()):break
        time.sleep(1)
    else:raise TimeoutError("server still running")
    time.sleep(7)
    for port in (8100,8101,8102,8111):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=1):raise RuntimeError(("still listening",port))
        except urllib.error.URLError:pass
    print("Stopped",d,sorted(targets))

if __name__=="__main__":
    stop(Path("results/r4")/sys.argv[1])
