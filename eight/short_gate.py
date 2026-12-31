import json
import sys
from pathlib import Path
from eight.audit import short
from trace_parts import events,index

def meets(pair):
    return set(pair)=={16,32} and all(a["c"]==c and a["n"]==c*8 and a["span"]==0 and
        0<a["follow95"]<1.5 and 0<a["tpot99"]<45 for c,a in pair.items())

def graph_counts(groups,tids,enabled):
    if len(set(tids))!=len(tids):raise ValueError("duplicate transfer id")
    events=[groups[tid]["first_graph"] for tid in tids]
    if any(len(group)>1 for group in events):raise ValueError("replayed more than once")
    graphs=sum(bool(g[0]["graph"]) for g in events if g)
    if enabled and not graphs:raise ValueError("first graph missing")
    if not enabled and any(events):raise ValueError("unexpected first graph")
    return graphs,sum(map(len,events))

def handoff_counts(groups,tids,graph,native):
    count,joins=graph_counts(groups,tids,graph)
    if graph and count!=len(tids):raise ValueError("incomplete first graph execution")
    if native:
        if graph:raise ValueError("incompatible graph modes")
        if not all(len(groups[tid]["draft_import"])==1 for tid in tids):raise ValueError("missing MTP import")
        batches=[groups[tid]["draft_join"] for tid in tids]
        if any(len(v)!=1 for v in batches):raise ValueError("missing or repeated imported input")
        count=sum(r["graph"] for v in batches for r in v)
        joins=sum(map(len,batches))
        if not batches or any(v[0]["graph"] is not True for v in batches):raise ValueError("incomplete native graph coverage")
    return count,joins

def report(root,label):
    if not label.isidentifier():raise ValueError(label)
    d=root/label
    conf=json.loads((root/"manifest.json").read_text())["env"]
    if conf.get("BW_FIRST")!="1" or conf.get("OMP_NUM_THREADS")!="1":raise ValueError("wrong service")
    graph=conf.get("BW_FIRST_GRAPH")=="1"
    native=conf.get("BW_MTP_JOIN")=="1"
    if conf.get("BW_HET_PROFILE") in ("core","balance") and not graph:raise ValueError("first graph missing from manifest")
    if native and conf.get("BW_HET_PROFILE")!="mtp":raise ValueError("native mode outside MTP")
    grouped,_=index(events(root))
    pair={}
    for c in (16,32):
        raw=d/f"c{c}.json"
        s=short(raw)
        if s!=json.loads(raw.with_suffix(".audit.json").read_text()):raise ValueError("stale short audit")
        rows=json.loads(raw.with_suffix(".parts.json").read_text())["records"]
        verified=json.loads(raw.with_suffix(".front.json").read_text())
        if len(rows)!=s["n"] or verified["n"]!=s["n"] or verified["paths"]!={"first":c*8}:raise ValueError("incomplete first run")
        if not all(r["path"]=="first" and r["d_tail"]==1 and not grouped[r["tid"]]["load_invalid"] for r in rows):
            raise ValueError("failed transfer")
        s["graphs"],s["joins"]=handoff_counts(grouped,[r["tid"] for r in rows],graph,native)
        pair[c]=s
    out=dict(source=label,passed=meets(pair),runs=pair)
    (d/"gate.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print("SLO",label,out["passed"],[(c,a["follow95"],a["tpot99"],a["graphs"],a["n"]) for c,a in pair.items()])
    return out

if __name__=="__main__":
    if not report(Path(sys.argv[1]),sys.argv[2])["passed"]:raise SystemExit(19)
