import gzip
import hashlib
import json
import re
import sys
from collections import Counter,defaultdict
from pathlib import Path

def label(name,category,size):
    s=name.lower()
    if "memcpy" in s or "memcpy" in category.lower():
        if size<262144:return "small_copy"
        if any(v in s for v in ("dtoh","d2h","device to host","device -> pinned","device -> pageable")):return "D2H"
        if any(v in s for v in ("htod","h2d","host to device","pinned -> device","pageable -> device")):return "H2D"
        return "copy"
    if "memset" in s:return "set"
    if "bw_ep_dispatch" in s:return "EP4_assign"
    if "_packet" in s:return "packet"
    if "_segments" in s:return "ipc"
    if "indexselect" in s or "index_select" in s:return "gather"
    if "indexcopy" in s or "index_copy" in s or "indexput" in s:return "scatter"
    if "allgather" in s or "all_gather" in s:return "AG"
    if "reducescatter" in s or "reduce_scatter" in s:return "RS"
    if any(k in s for k in ("nccl","rccl","allreduce","all_reduce","p2p_kernel","msccl")):return "collective"
    if any(k in s for k in ("moe","gemm","expert")):return "MoE/GEMM"
    return "other_kernel"

def merge(times):
    out=[]
    for a,b in sorted(times):
        if b<a:raise ValueError("negative time")
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out

def length(times):
    return sum(b-a for a,b in merge(times))

def overlap(left,right):
    a,b=merge(left),merge(right)
    i=j=0
    total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total

def reduce_trace(trace):
    raw=trace["traceEvents"]
    categories=Counter()
    active=defaultdict(list)
    streams=defaultdict(Counter)
    volumes=Counter()
    hits=Counter()
    seen={}
    for e in raw:
        cat=e.get("cat","")
        categories[cat]+=1
        if e.get("ph")!="X" or not e.get("dur") or cat.lower() not in ("kernel","gpu_memcpy","gpu_memset","gpu_user_annotation","gpu_kernel","hip_kernel"):continue
        if "annotation" in cat.lower():continue
        a=e["ts"]
        b=a+e["dur"]
        meta=e.get("args",{})
        name=e["name"]
        size=int(meta.get("bytes",0))
        key=label(name,cat,size)
        active[key].append((a,b))
        hits[key]+=1
        if len(seen.setdefault(key,[]))<5:
            clean=re.sub(r"[^a-zA-Z0-9:_,.()<>~* +\-]","",name[:140])
            if clean not in seen[key]:seen[key].append(clean)
        volumes[key]+=size
        streams[key][str(meta.get("stream",e.get("tid","-")))]+=1
    if not active:return dict(categories=categories,events=len(raw),device=False)
    start=min(a for arr in active.values() for a,b in arr)
    stop=max(b for arr in active.values() for a,b in arr)
    transport=sum((active.get(k,[]) for k in ("D2H","H2D","copy","packet","gather","scatter")),[])
    ep=sum((active.get(k,[]) for k in ("AG","RS","collective")),[])
    return dict(device=True,events=len(raw),categories=categories,hits=hits,names=seen,streams=streams,bytes=volumes,
        elapsed_us=round(stop-start,4),busy_us={k:round(length(arr),4) for k,arr in active.items()},
        transfer_us=round(length(transport),4),comm_us=round(length(ep),4),overlap_us=round(overlap(transport,ep),4),
        ag_rs_overlap_us=round(overlap(transport,active.get("AG",[])+active.get("RS",[])),4),
        intervals={k:[[round(a-start,3),round(b-start,3)] for a,b in merge(v)] for k,v in active.items()})

def known(folder):
    return {p.name for p in (folder/"profile8101").glob("*.pt.trace.json*")}

def rank_from_name(name):
    m=re.fullmatch(r"dp([0-3])_pp0_tp0_dcp0_ep([0-3])_rank0\.\d+\.pt\.trace\.json(?:\.gz)?",name,re.I)
    if not m or m[1]!=m[2]:raise ValueError(("expected DP4 EP4 profile",name))
    return int(m[1])

def digest(source):
    sha=hashlib.sha256()
    with source.open("rb") as stream:
        for data in iter(lambda:stream.read(8<<20),b""):sha.update(data)
    return sha.hexdigest()

def ranked(rows,lookup=None):
    out=[]
    if len(rows)!=4 or len({r["sha256"] for r in rows})!=4:raise ValueError("four distinct samples required")
    for r in rows:
        h=r["sha256"]
        if not re.fullmatch("[0-9a-f]{64}",h) or not r["device"]:raise ValueError("incomplete device evidence")
        name=r.get("file") or (lookup or {}).get(h)
        if not name:raise ValueError("unknown trace rank")
        i=rank_from_name(name)
        if r.get("rank") is not None and (type(r["rank"])!=int or r["rank"]!=i):raise ValueError("trace rank mismatch")
        out.append(dict(r,rank=i,file=name))
    if {r["rank"] for r in out}!=set(range(4)):raise ValueError("incomplete rank coverage")
    return sorted(out,key=lambda r:r["rank"])

def devices(path):
    index=path.with_name("rank_index.json")
    return ranked(json.loads(path.read_bytes()),json.loads(index.read_bytes()) if index.exists() else None)

def recover(folder,output):
    rows=json.loads((output/"device.json").read_bytes())
    names={digest(folder/"profile8101"/f):f for f in known(folder)}
    index={r["sha256"]:names[r["sha256"]] for r in rows}
    print([r["rank"] for r in ranked(rows,index)])
    with (output/"rank_index.json").open("x") as fp:json.dump(index,fp,indent=1)

def analyze(folder,output,before):
    entries=[]
    for f in sorted(known(folder)-set(before)):
        source=folder/"profile8101"/f
        with (gzip.open(source,"rt",errors="replace") if f.endswith(".gz") else source.open("r",errors="replace")) as stream:
            r=reduce_trace(json.load(stream))
        r.update(sha256=digest(source),rank=rank_from_name(f),file=f)
        print(f[-61:],r["device"],r["events"],r.get("hits"),r.get("overlap_us"),flush=True)
        entries.append(r)
    entries=ranked(entries)
    with (output/"device.json").open("x") as fp:json.dump(entries,fp,allow_nan=False)

if __name__=="__main__":
    d=Path(sys.argv[1])
    marker=d/(sys.argv[2]+".files")
    if sys.argv[3]=="before":
        with marker.open("x") as fp:json.dump(sorted(known(d)),fp)
    elif sys.argv[3]=="index":recover(d,d/sys.argv[2])
    elif sys.argv[3]=="after":analyze(d,d/sys.argv[2],json.loads(marker.read_text()))
    else:raise ValueError("invalid step")
