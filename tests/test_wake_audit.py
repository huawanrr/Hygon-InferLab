import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eight"))
from wake_audit import ordinary

def trace(local,limit=3072,route="first",closed=(0,)):
    return dict(wake_plan=[dict(n=5000,local=local,delta=5000-local,route=route,limit=limit)],
        probe_closed=[dict(computed=n) for n in closed],P_in=[{}] if route=="first" else [])

def row(path="first"):
    return dict(tokens=5000,tid="abc",ok=True,path=path)

def test_residency_before_route():
    record=ordinary(row("ppd"),trace(4000,1024,"local",()))
    assert record["admitted"] and record["delta"]==1000
    record=ordinary(row(),trace(1000))
    assert not record["admitted"] and record["delta"]==4000

@pytest.mark.parametrize("path,entry",[
    ("first",trace(1000,closed=(1,))),
    ("first",trace(1000,closed=())),
    ("first",trace(1000,closed=(0,0))),
    ("ppd",trace(4000,512,"local",())),
    ("ppd",trace(3700,3072,"local",())),
    ("ppd",trace(4000,1024,"local")),
    ("ppd",dict(wake_plan=[],probe_closed=[])),
])
def test_rejects_unsafe_reentry(path,entry):
    with pytest.raises(ValueError):ordinary(row(path),entry)
