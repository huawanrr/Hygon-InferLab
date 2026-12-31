import json
import sys
import random
import math
import statistics
import time
from pathlib import Path
import torch
import vllm
from moe_probe import sample,weights,measure
from vllm_patches.ep_dispatch import dispatch
import importlib
backend=importlib.import_module("vllm.model_executor.layers.fused_moe.fused_moe")

def assignments(ids,mapping,rows,variant):
    n=ids.numel()
    order,which,stop=dispatch(ids,mapping,rows,variant)
    used=int(stop.item())
    assert 0<used<=len(which)*rows and used%rows==0
    expected=mapping[ids.flatten().long()]
    if order is None:
        assert used==n*rows and torch.equal(expected,which)
    else:
        assert torch.all(which[used//rows:]==-1)
        live=order[:used]
        assert live.max().item()<=n and live.min().item()>=0
        mask=live<n
        tokens=live[mask].long()
        assert torch.equal(tokens.sort().values,torch.arange(n,device=ids.device))
        assert torch.equal(which[:used//rows].repeat_interleave(rows)[mask],expected[tokens])
    return used//rows

def invoke(inputs):
    return backend.fused_experts_impl(*inputs[:5],global_num_experts=inputs[5].numel(),expert_map=inputs[5])

def bench(m,kind,w1,w2):
    local=w1.shape[0]
    total=local*4
    hs,scale,ids,mapping=sample(m,local,kind)
    mapping=torch.arange(total,dtype=torch.int32,device=ids.device)
    mapping[local:]=-1
    if total>256:
        ids[0,0]=local-1
        ids[0,-1]=total-1
    original=backend._prepare_expert_assignment
    args=hs,w1,w2,scale,ids,mapping
    cfg=backend.try_get_optimal_moe_config(w1.shape,w2.shape,8,None,m)
    result={}
    compiled={}
    variants=("default","fold","direct") if m<=32 else ("default","fold")
    expected=None
    def configured(flavor):
        def assign(topk_ids,config,num_tokens,top_k_num,global_num_experts,expert_map,**kw):
            assert num_tokens==m and top_k_num==8 and global_num_experts==total
            if flavor=="default":return original(topk_ids,config,num_tokens,top_k_num,global_num_experts,expert_map)
            return dispatch(topk_ids,expert_map,config["BLOCK_SIZE_M"],flavor)
        return assign
    for flavor in variants:
        try:
            backend._prepare_expert_assignment=configured(flavor)
            if flavor!="default":blocks=assignments(ids,mapping,cfg["BLOCK_SIZE_M"],flavor)
            else:
                _,_,post=original(ids,cfg,m,8,total,mapping)
                blocks=int(post.item())//cfg["BLOCK_SIZE_M"]
            val=invoke(args)
            assert torch.isfinite(val).all().item()
            if flavor=="default":expected=val.clone()
            assert torch.equal(expected,val)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):output=invoke(args)
            graph.replay()
            assert torch.equal(expected,output)
            result[flavor]=dict(blocks=blocks,ms=[],exact=True,updated=False)
            compiled[flavor]=(graph,output)
        except Exception as exc:
            if flavor=="default":raise
            result[flavor]=dict(exact=False,reason=type(exc).__name__+" "+str(exc)[:220])
        finally:backend._prepare_expert_assignment=original
    saved=ids.clone(),mapping.clone()
    for shift in (17,104,0):
        ids.copy_((saved[0]+shift*3)%total)
        mapping.copy_(saved[1].roll(shift))
        direct_ref=invoke(args)
        for name,(g,out) in compiled.items():
            g.replay()
            if not torch.equal(out,direct_ref):raise RuntimeError(("changed map",m,kind,name,shift))
            result[name]["updated"]=True
    order=list(compiled)
    rng=random.Random(50+m)
    for _ in range(11):
        rng.shuffle(order)
        for k in order:result[k]["ms"].append(measure(compiled[k][0],20 if m<=32 else 9))
    for k in order:
        v=result[k]
        v["median"]=statistics.median(v["ms"])
        assert math.isfinite(v["median"]) and v["median"]>0
        v["ratio"]=statistics.median(result["default"]["ms"])/v["median"]
    print(m,kind,{k:(round(v.get("ratio",0),3),v.get("blocks"),v.get("reason","")[:85]) for k,v in result.items()},flush=True)
    return dict(m=m,kind=kind,rows=cfg["BLOCK_SIZE_M"],variants=result)

def main(d,extra=0):
    if not 0<=extra<=64 or extra%4:raise ValueError("only equal EP4 placement")
    local=(256+extra)//4
    result=dict(architecture="BW",device=torch.cuda.get_device_name(0),experts=256+extra,local=local,k=8,version=vllm.__version__,picks=[],choices={})
    if "BW" not in result["device"]:raise ValueError("different accelerator")
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        w1,w2=weights(local,512)
        mapping=torch.arange(local*4,dtype=torch.int32,device=w1.device)
        mapping[local:]=-1
        bad=torch.tensor([0,-1,local-1,local*4,1<<32,-(1<<32),1,local],dtype=torch.int64,device=w1.device)
        expect=torch.tensor([0,-1,local-1,-1,-1,-1,1,-1],device=w1.device,dtype=torch.int32)
        for variant in ("fold","direct"):
            order,which,stop=dispatch(bad,mapping,16,variant)
            if order is None:assert torch.equal(which,expect)
            else:
                n=int(stop.item())
                keep=order[:n]<8
                assert torch.equal(which[:n//16].repeat_interleave(16)[keep],expect[order[:n][keep].long()])
        corrupt=mapping.long()
        corrupt[local:local+2]=torch.tensor([-(1<<32),1<<32],device=w1.device)
        ids=torch.tensor([local,local+1,0,local-1],device=w1.device)
        expected=torch.tensor([-1,-1,0,local-1],dtype=torch.int32,device=w1.device)
        for variant in ("fold","direct"):
            order,which,stop=dispatch(ids,corrupt,16,variant)
            if order is None:assert torch.equal(which,expected)
            else:
                n=int(stop.item())
                keep=order[:n]<ids.numel()
                assert torch.equal(which[:n//16].repeat_interleave(16)[keep],expected[order[:n][keep].long()])
        result["invalid_ids"]=True
        result["invalid_mapping"]=True
        for m in (1,2,3,4,5,6,7,8,9,10,12,14,16,20,24,28,32,40,48,56,64,96,128):
            trials=[bench(m,k,w1,w2) for k in ("uniform","skew")]
            result["picks"]+=trials
            candidates={}
            for name in ("fold","direct"):
                runs=[t["variants"].get(name,{}) for t in trials]
                if all(t.get("exact") and t["updated"] for t in runs):
                    ratios=[t["ratio"] for t in runs]
                    if min(ratios)>=1.04:candidates[name]=min(ratios)
            if candidates:result["choices"][m]=max(candidates,key=candidates.get)
            (d/"profile.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("EP_VALIDATED",result["choices"],flush=True)
    (d/"done").touch(exist_ok=False)

if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)
