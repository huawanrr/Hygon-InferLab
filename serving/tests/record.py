import argparse
import json
from pathlib import Path
import re
import urllib.request

from serving.engine import directory,owned,sources,PORTS
from .trace_reader import traces

def inspect(d):
    manifest=json.loads((d/"manifest.json").read_bytes())
    assert sources(manifest.get("profile","core"))==manifest["sources"]
    state=json.load(urllib.request.urlopen("http://127.0.0.1:8102/state",timeout=4))
    assert state["ready"] and not state["config_error"] and all(row["active"]==0 for row in state["pools"].values())
    report={}
    for port in (*PORTS,8102):
        pid=owned(d,port)
        assert pid
        proc=Path("/proc")/str(pid)
        env={k.decode():v.decode() for k,v in (s.split(b"=",1) for s in (proc/"environ").read_bytes().split(b"\0") if b"=" in s)
            if k in (b"HIP_VISIBLE_DEVICES",b"OMP_NUM_THREADS",b"PYTHONPATH",b"BW_ROLE")}
        assert "vllm_patches" not in env["PYTHONPATH"] and env["OMP_NUM_THREADS"]=="1"
        v=dict(pid=pid,experiment_hooks=False)
        if port in PORTS:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=3) as r:
                assert r.status==200 and r.headers["X-BW-Instance"]
                v.update(boot=r.headers["X-BW-Instance"])
            devices=env["HIP_VISIBLE_DEVICES"]
            assert devices==("0,1,2,3" if port==8100 else "4,5,6,7")
            assert env["BW_ROLE"]==("producer" if port==8100 else "consumer")
            cmd=(proc/"cmdline").read_bytes().decode().split("\0")[:-1]
            assert cmd==manifest["commands"][str(port)]
            assert "serving.tickets.TicketControl" in cmd
            v.update(devices=devices,role=env["BW_ROLE"],matches_manifest=True)
        report[str(port)]=v
    from serving.readiness import verify
    receipts=verify(Path((d/"bridge").read_text()),manifest["options"]["BW_INSTANCE"],manifest["profile"])
    assert receipts==json.loads((d/"activation.json").read_bytes())
    checks=[[p["rank"],p["rows"],p["checked"],p["imports"]] for p in (x["peers"] for x in receipts)]
    assert sorted(c[0] for c in checks)==[0,1,2,3] and all(c[2:]==[384,3] for c in checks)
    metadata=[json.loads(row.split("PRECHECK ",1)[1]) for row in (d/"preflight.log").read_text(errors="replace").splitlines() if row.startswith("PRECHECK ")]
    precheck,=metadata
    rows=traces(d)
    published={tid for tid,g in rows.items() if g["P_out"] and g["P_out"][0]["published"]}
    released={tid for tid,g in rows.items() if len(g["release"])==1 and not g["release"][0]["expired"]}
    assert published==released
    root=Path((d/"bridge").read_text())
    pending=[f.name for f in root.iterdir() if re.match(r"a[0-9a-f]{32}",f.name)]
    if (root/"plans").is_dir():pending.extend(f.name for f in (root/"plans").iterdir())
    assert not pending
    return dict(preflight=precheck,api=report,state=state,shards=sorted(checks),published=len(published),released=len(released),pending=pending)

def main():
    if not __debug__:raise RuntimeError("Enable verification")
    args=argparse.ArgumentParser()
    args.add_argument("tag")
    p=args.parse_args()
    d=directory(p.tag)
    value=inspect(d)
    with (d/"active.json").open("x") as f:json.dump(value,f,indent=2)
    print("verified",value["published"],value["released"],value["state"]["counters"])

if __name__=="__main__":main()
