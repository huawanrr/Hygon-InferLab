import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import torch
import triton
import vllm
from vllm.model_executor.layers.fused_moe import override_config,get_config
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl,get_default_config,get_config_file_name,try_get_optimal_moe_config

DIMS={"tp":(256,128),"dp":(64,512),"ep":(32,512)}
WIDTH=2048

def choices(m,ref):
    items=[(16,32,128,1,2,2),(16,64,64,1,2,2),(16,64,128,1,4,2),(16,128,64,1,4,2),
           (16,128,32,1,4,2),(16,32,64,1,1,2),(32,64,64,1,2,2),(32,128,64,1,4,2),
           (32,128,32,1,4,2),(64,64,64,1,4,2),(64,128,32,1,4,2),(64,128,64,4,4,2),
           (64,128,64,1,4,2),(128,128,32,1,4,2),(128,128,64,1,8,2),(128,64,32,1,4,2)]
    variants={"default":ref}
    for bm,bn,bk,group,nw,ns in items:
        if m<=48 and bm>32 or m>=384 and bm<32 or m<=256 and bm>64:continue
        cfg=dict(BLOCK_SIZE_M=bm,BLOCK_SIZE_N=bn,BLOCK_SIZE_K=bk,GROUP_SIZE_M=group,SPLIT_K=1,num_warps=nw,num_stages=ns)
        if cfg!=ref:variants[f"{bm}_{bn}_{bk}_{group}_{nw}_{ns}"]=cfg
    return variants

def weights(e,n):
    torch.manual_seed(12509)
    vals=[torch.randn(shape,dtype=torch.bfloat16,device="cuda").mul_(scale) for shape,scale in
          [((e,2*n,WIDTH),WIDTH**-.5),((e,WIDTH,n),n**-.5)]]
    return vals

def sample(m,e,kind):
    torch.manual_seed(297*m+(0 if kind=="uniform" else 1))
    hidden=torch.randn((m,WIDTH),dtype=torch.bfloat16,device="cuda")
    scores=torch.randn((m,256),device="cuda")
    if kind=="skew":scores[:,:24]+=1.65
    if e!=256:scores[0,0]=scores[0].max()+.5
    values,ids=torch.topk(scores,8,dim=1)
    scales=values.softmax(-1)
    mapping=torch.arange(256,dtype=torch.int32,device="cuda") if e!=256 else None
    if mapping is not None:mapping[e:]=-1
    return hidden,scales,ids.int(),mapping

def launch(args,cfg):
    if get_config() is not None:raise ValueError("nested configuration")
    failed=None
    with override_config(dict(cfg)):
        try:
            result=fused_experts_impl(*args[:5],global_num_experts=256,expert_map=args[5])
        except Exception as e:failed=e
    if failed is not None:raise failed
    return result

def measure(graph,repeat):
    start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop)/repeat

def probe(role,m,kind,tensors):
    e,n=DIMS[role]
    first,second=tensors
    hidden,scales,ids,expert_map=sample(m,e,kind)
    ref_cfg=get_default_config(m,e,n,WIDTH,8,None,None)
    resolved=try_get_optimal_moe_config(first.shape,second.shape,8,None,m)
    if ref_cfg!=resolved:raise ValueError(("uncontrolled baseline",ref_cfg,resolved))
    args=(hidden,first,second,scales,ids,expert_map)
    ref=launch(args,ref_cfg)
    if not torch.isfinite(ref).all().item() or not ref.any().item():raise ValueError("bad reference output")
    result={}
    graphs={}
    for key,cfg in choices(m,ref_cfg).items():
        try:
            eager=launch(args,cfg)
            actual=launch(args,cfg)
            diff=(actual.float()-ref.float()).abs()
            row=dict(cfg=cfg,different=(diff>0).sum().item(),maximum=diff.max().item(),n=ref.numel(),
                stable=torch.equal(eager,actual),ms=[])
            result[key]=row
            if not row["stable"] or row["different"] or not math.isfinite(row["maximum"]):
                if key=="default":raise ValueError("nonrepeatable reference")
                continue
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):saved=launch(args,cfg)
            graph.replay()
            if not torch.equal(ref,saved):raise ValueError("wrong replay")
            graphs[key]=(graph,saved)
        except Exception as err:
            if key=="default":raise
            result[key]=dict(cfg=cfg,error=type(err).__name__+" "+str(err)[:150])
            print("skipped",key,result[key]["error"][:50],flush=True)
    order=list(graphs)
    repeat=12 if m<=128 else 5
    r=random.Random(37)
    for _ in range(7):
        r.shuffle(order)
        for key in order:
            result[key]["ms"].append(measure(graphs[key][0],repeat))
    base=statistics.median(result["default"]["ms"])
    for key in order:
        row=result[key]
        graph,saved=graphs[key]
        if not torch.equal(ref,saved):raise ValueError(("late mismatch",key))
        row["median"]=statistics.median(row["ms"])
        row["speedup"]=base/row["median"]
    best=min(order,key=lambda k:result[k]["median"])
    print(time.strftime("%H:%M:%S"),role,m,kind,len(order),len(result),round(base,5),best,round(result[best]["speedup"],3),flush=True)
    return dict(role=role,m=m,kind=kind,local_experts=e,width=n,experts=256,inputs=WIDTH,topk=8,
        invocation="graph",file=get_config_file_name(e,n,None,None),variants=result)

def main(out,role,sizes):
    if out.exists() or os.getenv("VLLM_TUNED_CONFIG_FOLDER"):raise ValueError("uncontrolled run")
    data=dict(role=role,device=torch.cuda.get_device_name(0),torch=torch.__version__,vllm=vllm.__version__,
         triton=triton.__version__,sizes=sizes,measurements=[])
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        tensors=weights(*DIMS[role])
        for m in sizes:
            for kind in ("uniform","skew"):
                data["measurements"].append(probe(role,m,kind,tensors))
                stage=out.with_suffix(".tmp")
                stage.write_text(json.dumps(data,indent=2,allow_nan=False))
                stage.replace(out)
    print("verified",len(data["measurements"]),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:])))
