from pathlib import Path
from hashlib import sha256,blake2b
import os
import json
import re
import inspect
import time

def snapshot(values):
    import torch
    records=[]
    for index,label,row in values:
        b=row.contiguous().view(torch.uint8).cpu()
        data=b.numpy().tobytes()
        size=len(data)//b.shape[0]
        digest=lambda x:blake2b(x,digest_size=16).hexdigest()
        records.append(dict(layer=index,name=label,shape=list(row.shape),dtype=str(row.dtype),hash=digest(data),
            rows=[digest(data[i*size:(i+1)*size]) for i in range(b.shape[0])]))
    return records

def install(root,rank):
    import torch
    from vllm.models.qwen4_exp.amd import model
    base=model.Qwen4ExpDecoderLayer
    fingerprint=sha256(Path(inspect.getfile(base)).read_bytes()).hexdigest()
    if fingerprint!="e9ee63d7921d1fba937a3674320225a1f914e668d5a2f91dbde11dfc70e2214e":
        raise ValueError("unexpected Qwen4 implementation")
    if hasattr(base,"_bw_checked"):raise RuntimeError("duplicate layer trace")
    old=base.forward
    flag=root/f"layers.{rank}"
    seen=set()
    active=None
    numeric=None
    buffer=[]
    disabled=False
    def wrap(layer,*args,**kwargs):
        nonlocal active,disabled,numeric
        if disabled:return old(layer,*args,**kwargs)
        layer_id=layer.layer_idx
        if layer_id==0:
            active=None
            numeric=None
            hidden=kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            if hidden.shape[0]>1 and not torch.cuda.is_current_stream_capturing() and flag.is_file():
                label=flag.read_text().strip()
                if label=="off":
                    disabled=True
                    return old(layer,*args,**kwargs)
                match=re.fullmatch(r"([0-9a-f]{32})/(\d{1,5})",label)
                if match and match[1] not in seen:
                    positions=kwargs.get("positions")
                    if positions is not None:
                        pos=positions.reshape(-1,positions.shape[-1])[0].tolist()
                        goal=int(match[2])-1
                        if goal in pos:
                            idx=pos.index(goal)
                            if idx>0 and pos[:idx+1]==list(range(goal-idx,goal+1)):
                                active=match[1]
                                seen.add(active)
                                buffer.clear()
                                numeric=dict(ordinal=idx,first=pos[0],last=goal,sequence=idx+1,batch=hidden.shape[0])
                if 35<=hidden.shape[0]<=128 and re.fullmatch("[0-9a-f]{32}",label) and label not in seen:
                    positions=kwargs.get("positions")
                    if positions is not None and positions.reshape(-1,positions.shape[-1])[0,:35].tolist()==list(range(35)):
                        active=label
                        seen.add(label)
                        buffer.clear()
        if active is None:return old(layer,*args,**kwargs)
        if numeric is not None:
            result=old(layer,*args,**kwargs)
            for i,tensor in enumerate(result):
                if isinstance(tensor,torch.Tensor) and tensor.shape[0]==numeric["batch"]:
                    buffer.append((f"l{layer_id:02d}_{i}",tensor[numeric["ordinal"]].detach().clone()))
            if layer_id==39:
                import numpy as np
                from .publication import publish
                arrays={k:t.float().reshape(-1).cpu().numpy() for k,t in buffer}
                report=dict(label=active,rank=rank,shape=numeric,fields=len(arrays),
                    finite=all(bool(np.isfinite(x).all()) for x in arrays.values()))
                with (root/f"vectors.{active}.npz").open("xb") as out:np.savez(out,**arrays)
                publish(root/f"vectors.{active}.json",report)
                print("BW_VECTOR_SAMPLE",rank,active,len(arrays),numeric,flush=True)
                active=None
                numeric=None
                buffer.clear()
            return result
        def collect(name,x):
            if isinstance(x,(list,tuple)):
                for i,val in enumerate(x):collect(f"{name}.{i}",val)
            elif isinstance(x,torch.Tensor) and x.ndim>=1 and x.shape[0]>=35 and x.numel()<=128*32768:
                buffer.append((layer_id,name,x[:35].detach().clone()))
        def before(name):
            def apply(m,pos,kw):
                collect(name+".in",kw.get("hidden_states",pos[0] if len(pos) else None))
            return apply
        def after(name):
            def apply(m,pos,output):
                collect(name+".out",output)
            return apply
        callbacks=[]
        collect("input",kwargs["hidden_states"] if "hidden_states" in kwargs else args[0])
        for name in ("ple","linear_attn","self_attn","mlp","mlp.gate","mlp.experts","mlp.shared_expert"):
            m=layer
            for attr in name.split("."):m=getattr(m,attr,None)
            if isinstance(m,torch.nn.Module):
                callbacks.append(m.register_forward_pre_hook(before(name),with_kwargs=True))
                callbacks.append(m.register_forward_hook(after(name)))
        try:
            result=old(layer,*args,**kwargs)
            collect("output",result)
        finally:
            for h in callbacks:h.remove()
        if layer_id==39:
            try:
                data=dict(label=active,dp_rank=rank,observed=35,stamp=time.time(),records=snapshot(buffer))
                with (root/("layers."+active+".json")).open("x") as writer:
                    json.dump(data,writer,allow_nan=False)
                print("BW_LAYER_COLLECT",rank,active,len(buffer),flush=True)
            finally:
                active=None
                buffer.clear()
        return result
    base._bw_checked=True
    base.forward=wrap
    print("BW_LAYER_AUDIT",rank,fingerprint,flush=True)
