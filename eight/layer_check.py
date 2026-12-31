import sys
import json
import os
import re
import uuid
from pathlib import Path

def delta(a,b):
    base=a["records"]
    repeat=b["records"]
    if [x["layer"] for x in base]!=[x["layer"] for x in repeat] or set(x["layer"] for x in base)!=set(range(40)):
        raise ValueError("incomplete layers")
    changed=[]
    for old,new in zip(base,repeat):
        if any(old[k]!=new[k] for k in ("name","shape","dtype")):raise ValueError("different calls")
        if old["hash"]==new["hash"]:continue
        ids=[i for i,(x,y) in enumerate(zip(old["rows"],new["rows"])) if x!=y]
        changed.append(dict(layer=old["layer"],name=old["name"],rows=ids))
    return dict(n=len(base),diverged=len(changed),first=changed[0] if changed else None,examples=changed[:8])

def run(d,name):
    from compare_tokens import compare,query
    bridge=Path((d/"bridge").read_text().strip())
    if (bridge.resolve()!=bridge or bridge.parent!=Path("/dev/shm") or not re.fullmatch("bwhet[.][0-9a-zA-Z]+",bridge.name)
        or bridge.stat().st_uid!=os.getuid() or bridge.stat().st_mode&0o077):raise ValueError("unexpected trigger directory")
    out=d/name
    out.mkdir()
    text="Complete this Python function.\ndef multiply(x, y):"
    results=[]
    prior={}
    master=None
    for i,rank in enumerate((0,0,0,1,1,2,2,3,3,0)):
        stamp=uuid.uuid4().hex
        os.environ["BW_DIAG_DP"]=str(rank)
        signal=bridge/f"layers.{rank}"
        stage=bridge/("signal."+stamp)
        with stage.open("x") as fp:fp.write(stamp)
        stage.replace(signal)
        item=query(8101,text,uuid.uuid4().hex,"both","bwdiag"+stamp)
        if item["usage"]["prompt_tokens"]!=35:raise ValueError(("changed prompt",item["usage"]))
        data=json.loads((bridge/("layers."+stamp+".json")).read_text())
        if data["dp_rank"]!=rank or data["label"]!=stamp:raise ValueError("different request")
        if master is None:master=data
        if rank not in prior:prior[rank]=(item,data)
        obj=dict(sample=i,rank=rank,stamp=stamp,result=item,vs_repeat=compare(prior[rank][0],item),
            within=delta(prior[rank][1],data),across=delta(master,data))
        print(i,rank,obj["within"]["first"],obj["across"]["first"],obj["vs_repeat"]["max_abs_logp"],flush=True)
        results.append(obj)
        (out/f"trial_{i}.json").write_text(json.dumps(data))
        (out/"summary.json").write_text(json.dumps(results,indent=2))
    for rank in range(4):
        (bridge/f"layers.{rank}").write_text("idle")
    if {a["rank"] for a in results}!=set(range(4)):raise ValueError("missing rank")
    print("checked",len(results),flush=True)

if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
