import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from trace_parts import events,index

def directory(file):
    p=Path(file.read_text().strip())
    spec="bwhet" if file.name=="bridge" else "bwhfb"
    if (p!=p.resolve() or p.parent!=Path("/dev/shm") or not re.fullmatch(spec+r"\.[a-zA-Z0-9]{8}",p.name)
        or p.stat().st_uid!=os.getuid() or p.stat().st_mode&0o077):raise ValueError("unexpected private directory")
    return p

def classify(file):
    names=Counter()
    for p in directory(file).iterdir():
        if p.is_symlink():raise ValueError("unexpected link")
        key=p.name
        if re.fullmatch(r"[pd][0-3]\.(?:layout|region)|layers\.[0-3]|copy-slot-\d+",key):kind="persistent"
        elif re.fullmatch(r"(?:layers|vectors)\.[a-f0-9]{32}\.(?:json|npz)",key):kind="diagnostic"
        elif re.fullmatch(r"[as][0-9a-fv][0-9a-f]{31}(?:\.(?:ack|cancel|notice))?",key):kind="transfer"
        elif key.startswith(("pkeep-","saved-","hint-")):kind="archive"
        else:kind="other"
        names[kind]+=1
    return dict(names)

def audit(d):
    raw=list(events(d))
    groups,_=index(raw)
    count=Counter(e["kind"] for e in raw)
    streams=Counter()
    mismatch=[]
    for tid,g in groups.items():
        publish=bool(g["P_in"] and g["P_in"][0]["cut"])
        if g["P_out"]:publish=g["P_out"][0].get("published",publish)
        if g["D_fallback"] and g["D_fallback"][0]["published"]!=publish:mismatch.append(("fallback",tid))
        if publish:streams["offered"]+=1
        if len(g["release"])!=int(publish) or any(e["expired"] for e in g["release"]):mismatch.append(("lease",tid))
        if g["hetero"]:
            streams["copied"]+=1
            if not publish or len(g["hetero"])!=1:mismatch.append(("unexpected copy",tid))
            if g["hetero"][0].get("async_bridge") and len(g["bridge_ready"])!=1:mismatch.append(("completion",tid))
        if g["store_put"] and len(g["store_put"])!=1:mismatch.append(("multi-save",tid))
    saved={r["tid"]:(r["rank"],r["bytes"],r["objects"]) for r in raw if r["kind"]=="store_put"}
    freed={r["origin"]:(r["rank"],r["bytes"],r["count"]) for r in raw if r["kind"]=="tier_gc" and not r["remaining"]}
    leaked=set(saved)-set(freed)
    removed=sum(s[1] for s in freed.values())
    written=sum(s[1] for s in saved.values())
    linked=len(saved)==count["store_put"] and len(freed)==count["tier_gc"] and saved==freed
    faults=[e for e in raw if e["kind"]=="load_invalid"]
    errors={k:count[k] for k in ("store_failed","transfer_error","tier_gc_error","tier_gc_absent","map_failed") if count[k]}
    cancellations=sum(e.get("reason")=="cancel" for e in faults)
    complete=not errors and cancellations==len(faults)==count["load_failure"] and linked and not mismatch
    return dict(offers=streams["offered"],copied=streams["copied"],released=count["release"],errors=errors,
        cancelled=cancellations,failed=len(faults),mismatches=mismatch,stored=len(saved),reclaimed=len(freed),
        pending=len(leaked),bytes_written=written,bytes_reclaimed=removed,ready=complete)

def run(folder,tag):
    path=folder/("lifetime_"+tag+".json")
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    while True:
        directories={k:classify(folder/k) for k in ("bridge","feedback")}
        clear=all(not v.get(k) for v in directories.values() for k in ("archive","transfer","other"))
        if clear or time.monotonic()-start>42:break
        time.sleep(.5)
    time.sleep(.25)
    evidence=audit(folder)
    evidence.update(directories=directories,drain=round(time.monotonic()-start,3),clear=clear)
    path.write_text(json.dumps(evidence,indent=1))
    print({k:v for k,v in evidence.items() if k!="mismatches"})
    if not clear or not evidence["ready"]:raise ValueError(("incomplete lifecycle",evidence["mismatches"][:5]))

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),sys.argv[2])
