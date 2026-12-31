from pathlib import Path
import sys, time, os, signal, subprocess, json
from transition import stop

for _ in range(300):
    if "finished" in Path("results/ppd/sweep.log").read_text():
        break
    time.sleep(5)
else:
    raise TimeoutError("PPD did not complete")

for mode in ("pd","ppd"):
    for c in (16,32):
        summary=json.loads(Path(f"results/{mode}/c{c}.json").read_text())["summary"]
        if summary["failed"] or summary["succeeded"]!=8*c:
            raise RuntimeError("Incomplete "+mode)
    pid=int(Path(f"results/{mode}/router.pid").read_text())
    cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
    if b"scripts/deploy/conductor.py" in cmd and mode.encode() in cmd:
        os.kill(pid,signal.SIGTERM)

stop(Path("results/pd"))
print("PD stopped",flush=True)
subprocess.run(["bash","scripts/bench/transport_matrix.sh"],check=True)
print("probes finished",flush=True)
if "--mtp" in sys.argv:
    os.environ["OMP_NUM_THREADS"]="1"
    subprocess.run(["bash","scripts/deploy/pair.sh","results/mtp"],check=True)
    print("EP and MTP started",flush=True)
    subprocess.run(["bash","scripts/bench/ep_pair.sh"],check=True)
    stop(Path("results/mtp"))
    print("EP and MTP finished",flush=True)
