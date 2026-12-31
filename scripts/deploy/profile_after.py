import os, signal, time, subprocess, json
from pathlib import Path
from transition import stop
root=Path("results/ipc")
for _ in range(300):
    if "finished" in (root/"sweep.log").read_text():break
    time.sleep(4)
else:raise TimeoutError
for c in (16,32):
    m=json.loads((root/f"c{c}.json").read_text())["summary"]
    assert m["succeeded"]==c*8 and m["failed"]==0
pid=int((root/"router.pid").read_text())
assert b"scripts/deploy/conductor.py" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
os.kill(pid,signal.SIGTERM)
stop(root)
for script in ("transfer_stats","report"):
    subprocess.run(["python",f"scripts/bench/{script}.py"],check=True)
subprocess.run(["bash","scripts/bench/profile.sh","results/profile"],check=True)
