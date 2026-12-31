import os
import re
import json
import sys
import uuid
import time
from pathlib import Path
from hashlib import sha256

def selected(root):
    from audit import records
    from replay import grow,decode,encode
    data=records(root.parent/"dual"/"long8.jsonl")
    ref=records(Path(__file__).with_name("reference.jsonl"))
    for sid in sorted({k for k,t in ref}):
        candidates=[]
        goals=[9000,30000,50000]
        for key,t in sorted(k for k in ref if k[0]==sid):
            entry=data[key,t]
            n=entry["usage"]["prompt_tokens"]
            if n>=goals[len(candidates)] and n%1056>=64 and n%8192>=64 and not entry["event"]["prefix_break"]:
                candidates.append(t)
                if len(candidates)==len(goals):break
        if len(candidates)==3:break
    else:raise ValueError("no long trajectory")
    previous=[]
    for t in range(max(candidates)+1):
        entry=data[sid,t]
        ids=grow(previous,entry["event"],65536)
        text=decode(ids)
        if sha256(text.encode()).hexdigest()!=entry["prompt_hash"]:raise ValueError("wrong trajectory hash")
        if t in candidates:yield sid,t,entry,text
        previous=encode(text+"\nAssistant response:\n"+ref[sid,t]["reply"]+"\nTool output:\n")

def measure(left,right):
    import numpy as np
    if left.keys()!=right.keys() or not left:raise ValueError("layer capture differs")
    layers=[]
    for i in range(40):
        names=sorted(k for k in left if k.startswith(f"l{i:02d}_"))
        if not names or any(left[k].shape!=right[k].shape for k in names):raise ValueError(("layer shape",i))
        a=np.concatenate([left[k] for k in names]).astype(np.float64)
        b=np.concatenate([right[k] for k in names]).astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError(("nonfinite",i))
        denom=max(1.e-12,np.linalg.norm(a))
        layers.append(dict(layer=i,relative=float(np.linalg.norm(b-a)/denom),
            norm_ratio=float(np.linalg.norm(b)/denom),rms=float(np.sqrt(np.mean(a*a))),
            max_abs=float(np.max(np.abs(a-b))),n=len(a),changed=int(np.count_nonzero(a!=b))))
    return layers

def inspect(d,label):
    import numpy as np
    from compare_tokens import query,compare
    bridge=Path((d/"bridge").read_text().strip())
    if (bridge.resolve()!=bridge or bridge.parent!=Path("/dev/shm") or not re.fullmatch("bwhet[.][0-9a-zA-Z]+",bridge.name)
        or bridge.stat().st_uid!=os.getuid() or bridge.stat().st_mode&0o077):raise ValueError("unexpected trigger directory")
    directory=d/label
    directory.mkdir()
    cross=os.getenv("BW_CROSS_RANK")=="1"
    trials=[]
    for sid,turn,record,text in selected(d):
        n=record["usage"]["prompt_tokens"]
        run=dict(session=sid,turn=turn,n=n,hash=record["prompt_hash"],requests={},comparisons={})
        trials.append(run)
        salt=uuid.uuid4().hex
        vec={}
        runs=[("cold",8101,0),("warm_a",8101,0),("warm_b",8101,0),("bridge_a",8102,0),("bridge_b",8102,0)]
        if cross:runs.extend([("cold_other",8101,1),("bridge_other",8102,1)])
        for key,port,rank in runs:
            os.environ["BW_DIAG_DP"]=str(rank)
            signal=bridge/f"layers.{rank}"
            tag=uuid.uuid4().hex
            stage=bridge/("signal."+tag)
            with stage.open("x") as fp:fp.write(f"{tag}/{n}")
            stage.replace(signal)
            start=time.monotonic()
            reply=query(port,text,salt if port==8101 else uuid.uuid4().hex,"both","bwdiag"+tag)
            if reply["usage"]["prompt_tokens"]!=n:raise ValueError("unexpected prompt length")
            metadata=json.loads((bridge/f"vectors.{tag}.json").read_text())
            if metadata["rank"]!=rank or metadata["label"]!=tag or not metadata["finite"]:raise ValueError("bad sample")
            with np.load(bridge/f"vectors.{tag}.npz",allow_pickle=False) as raw:
                vec[key]={k:raw[k] for k in raw.files}
            if len(vec[key])!=metadata["fields"] or len(vec[key])<40:raise ValueError("incomplete layers")
            run["requests"][key]=dict(seconds=time.monotonic()-start,meta=metadata,sample=reply)
            print(sid,turn,n,key,metadata["shape"],repr(reply["text"][:24]),flush=True)
            (directory/"progress.json").write_text(json.dumps(trials,indent=2))
        pairs=[("cold","warm_a"),("warm_a","warm_b"),("warm_a","bridge_a"),("bridge_a","bridge_b"),("cold","bridge_a")]
        if cross:pairs.extend([("cold","cold_other"),("bridge_a","bridge_other"),("cold_other","bridge_other")])
        for a,b in pairs:
            x,y=[run["requests"][k] for k in (a,b)]
            layers=measure(vec[a],vec[b])
            info=dict(same_batch=x["meta"]["shape"]==y["meta"]["shape"],generation=compare(x["sample"],y["sample"]),
                layers=layers,relative_max=max(z["relative"] for z in layers),
                first_change=next((v["layer"] for v in layers if v["changed"]),None))
            run["comparisons"][a+"__"+b]=info
            print(a,b,info["same_batch"],round(info["relative_max"],6),info["generation"],flush=True)
        (directory/"summary.json").write_text(json.dumps(trials,indent=2,allow_nan=False))
    if len(trials)!=3 or trials[-1]["n"]<50000:raise ValueError("missing long session")
    for rank in range(4):
        tmp=bridge/("signal."+uuid.uuid4().hex)
        with tmp.open("x") as fp:fp.write("off")
        tmp.replace(bridge/f"layers.{rank}")
    print("verified vectors",sum(len(r["requests"]) for r in trials),flush=True)

if __name__=="__main__":inspect(Path(sys.argv[1]),sys.argv[2])
