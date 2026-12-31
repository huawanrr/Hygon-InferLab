import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from serving.engine import directory
from serving.store import HOME,EXE,up
from .record import inspect
from .verify import read
from .verify_stack import validate_sources


def record(d):
    manifest=validate_sources(d)
    check=inspect(d)
    pid=int((d/"store/master.pid").read_text())
    master=(Path("/proc")/str(pid)/"exe").resolve(strict=True)
    assert EXE.samefile(master) and all(up(p) for p in (19087,19088,19089))
    assert str(HOME).encode() in (Path("/proc")/str(check["api"]["8101"]["pid"])/"environ").read_bytes()
    data=subprocess.check_output(["hy-smi","--showmeminfo","vram"]).decode()
    used=sorted((int(i),int(v)) for i,v in re.findall(r"HCU\[(\d)\].*Used Memory \(MiB\): (\d+)",data))
    assert [i for i,v in used]==list(range(8)) and min(v for i,v in used)>20000
    dlog=(d/"8101.log").read_text(errors="replace")
    plog=(d/"8100.log").read_text(errors="replace")
    activation=read(d/"activation.json")
    shards=[[x["store"][k] for k in ("rank","node","mib")] for x in activation]
    mtp=[x["mtp"]["rank"] for x in activation]
    assert mtp==list(range(4)) and shards==[[i,node,2048] for i,node in enumerate((2,2,5,5))]
    data=dict(start=manifest["start"],as_of=datetime.now(timezone.utc).isoformat(),memory_mib=[list(e) for e in used],
              mtp_ranks=mtp,numa_mib=shards,store_master=hashlib.sha256(master.read_bytes()).hexdigest(),
              runtime="persistent",store_ports=[19087,19088,19089],
              warnings=dict(thunk=(plog+dlog).count("ROCT-Thunk-Interface/src/rocmgr.c:435, WARNING]: Version mismatch"),
                            draft_group=(plog+dlog).count("no KV cache group could be identified")))
    for name,value in [("active.json",check),("devices.json",data)]:
        with (d/name).open("x") as out:json.dump(value,out,indent=2)
        assert read(d/name)==value
    print("STACK_LIVE",used,mtp,shards,check["published"],check["released"],check["state"]["ready"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    record(directory(parser.parse_args().tag))
