import json
import os
import sys
import uuid
from pathlib import Path
from hashlib import sha256

def compare_states(a,b):
    def order(items):
        result=[(x["layer"],x["name"],x["dtype"],x["shape"]) for x in items]
        if set(k[0] for k in result)!=set(range(40)):raise ValueError("incomplete layer set")
        return result
    if order(a)!=order(b):raise ValueError("unmatched trace shapes")
    changes=[]
    for x,y in zip(a,b):
        if y.get("changes",0)>0 and x["digest"]==y["digest"]:
            raise ValueError("invalid state digest")
        if x["digest"]!=y["digest"]:
            changes.append({k:y[k] for k in ["layer","name","changes","relative","maximum"] if k in y})
    return dict(n=len(a),changed=len(changes),first=changes[0] if changes else None,last=changes[-1] if changes else None,
        first_numeric=next((x for x in changes if x.get("changes",0)),None),examples=changes[:5])

def collect(root,tag,side,points):
    docs={}
    sections=[]
    for f in sorted(root.glob(side+"."+tag+".*.json")):
        v=json.loads(f.read_text())
        if v["info"]["tag"]!=tag or any(k in docs for k in v["records"]):raise ValueError("conflicting observation")
        docs.update(v["records"])
        sections.append(v["info"]["range"])
    if set(map(int,docs))!=set(points):raise ValueError(("unexpected diagnostic span",side,points,list(docs)))
    return dict(records=docs,sections=sections)

def run(d,name):
    from compare_tokens import query,compare
    from run_live_agent_bench import build_sessions
    from verify_server import build_long_code_context
    from vllm_patches.boundary import folder
    out=d/name
    out.mkdir()
    root=folder((d/"feedback").read_text().strip())
    prefix=build_long_code_context()
    text=build_sessions(1,8,8000,1600,.125,42)[0][0]["prompt"]
    cases=[("short",35,"Complete this Python function.\ndef multiply(x, y):"),
           ("q4",10368,prefix+"Which pd_ratio is configured? Reply only with the ratio."),
           ("agent",4334,text)]
    results={}
    for key,n,body in cases:
        series=uuid.uuid4().hex
        edge=(n-1)//528*528
        sample=sorted(set(x for x in [edge-1,edge,n-3,n-2,n-1] if x>=0 and (x or edge)))
        row={}
        for which in ["base","repeat","aligned","tail1","again"]:
            tag=uuid.uuid4().hex
            direct=which in ("base","repeat","again")
            cut=n-1 if which=="tail1" else edge if not direct else 0
            want={"D":[x for x in sample if x>=cut]}
            if not direct:
                want["P"]=[cut-1] if cut else [n-2]
            for side,points in want.items():
                tmp=root/("trial."+tag+"."+side)
                with tmp.open("x") as f:json.dump(dict(tag=tag,series=series,base=which=="base",points=points),f)
                tmp.replace(root/("boundary."+side))
            value=query(8101 if direct else 8102,body,uuid.uuid4().hex,"tail1" if which=="tail1" else "both","bwdiag"+tag)
            if value["usage"]["prompt_tokens"]!=n:raise ValueError(("unexpected tokenization",key,value["usage"]))
            observed={side:collect(root,tag,side,points) for side,points in want.items()}
            if which=="base":base=observed["D"]["records"]
            record=dict(result=value,points=want,cut=cut,input_hash=sha256(body.encode()).hexdigest(),tag=tag,sections={},
                quality=compare(row["base"]["result"] if row else value,value),states={})
            for side,events in observed.items():
                record["sections"][side]=events["sections"]
                record["states"][side]={pos:compare_states(base[pos],r) for pos,r in events["records"].items()}
                (out/(key+"."+which+"."+side+".json")).write_text(json.dumps(events,allow_nan=False))
            row[which]=record
            results[key]=row
            print(key,which,record["sections"],record["quality"],record["states"]["D"][str(n-1)]["first"],flush=True)
            (out/"summary.json").write_text(json.dumps(results,allow_nan=False,indent=2))
    (out/"complete").touch()

if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2])
