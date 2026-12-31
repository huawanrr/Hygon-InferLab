import json
import re
import sys
from pathlib import Path
import os

def usage(pid,cap,bound=None):
    proc=Path(f"/proc/{pid}")
    if (proc/"cwd").resolve()!=Path.cwd():raise ValueError("wrong instance")
    sizes={}
    for line in (proc/"maps").read_text().splitlines():
        extent,perms,*_=line.split()
        a,b=extent.split("-")
        if perms.startswith("rw"):sizes[a]=(int(b,16)-int(a,16))>>20
    candidates=[]
    for line in (proc/"numa_maps").read_text().splitlines():
        a,policy,*rest=line.split()
        mib=sizes.get(a,0)
        if bound is not None:
            if not re.search(rf"bw-store-node{bound}(?![0-9])",line) or mib!=cap:continue
        elif not cap<=mib<=cap+256:continue
        fields={kv.split("=")[0]:int(kv.split("=")[1]) for kv in rest if re.fullmatch(r"N[0-9]+=[0-9]+",kv)}
        kib=int(next((s.split("=")[1] for s in rest if s.startswith("kernelpagesize_kB=")),"4"))
        candidates.append(dict(mib=mib,policy=policy,pages=fields,kib=kib,resident_mib=kib*sum(fields.values())/1024))
    return candidates

def record(root,out):
    logs=(root/"8101.log").read_text(errors="replace")
    marks=re.findall(r"Worker_DP(\d+)_EP\d+ pid=(\d+)\) BW_STORE_READY (\d+) (\d+) (\d+)",logs)
    bound={r:(node,cap) for r,node,cap,n in re.findall(r"BW_STORE_BOUND (\d+) (\d+) (\d+) (\d+)",logs) if int(n)>0}
    if "BW_STORE_BOUND " in logs and not bound:raise ValueError("missing mounted segment")
    if bound and set(bound)!={"0","1","2","3"}:raise ValueError("incomplete binding")
    ranks=[]
    for r,p,check,cap,node in marks:
        if r!=check or Path(f"/proc/{p}/fd/1").resolve()!=(root/"8101.log").resolve():raise ValueError("unknown worker")
        if bound and bound[r]!=(node,cap):raise ValueError("unexpected target")
        tables=usage(int(p),int(cap),node if bound else None)
        if bound and (len(tables)!=1 or tables[0]["policy"]!=f"bind:{node}"):raise ValueError("cannot verify bound pool")
        hits=sum(v["pages"].get("N"+node,0) for v in tables)
        pages=sum(sum(v["pages"].values()) for v in tables)
        if bound and not pages:print("no resident pages yet",r,node)
        if bound and pages and hits!=pages:raise ValueError(("nonlocal DRAM",r,hits,pages))
        ranks.append(dict(rank=int(r),node=int(node),capacity=int(cap),segments=tables,bound=bool(bound),observed=bool(pages),
            ratio=hits/pages if len(tables)==1 and pages else None))
    if len(ranks)!=4 or len({x["rank"] for x in ranks})!=4:raise ValueError(("rank evidence",len(ranks)))
    (root/out).write_text(json.dumps(ranks,indent=2))
    print([(r["rank"],r["node"],r["ratio"],sum(t["resident_mib"] for t in r["segments"])) for r in ranks])
if __name__=="__main__":record(Path(sys.argv[1]),sys.argv[2])
