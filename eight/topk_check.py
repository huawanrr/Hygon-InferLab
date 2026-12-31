import os
import sys
import time
from pathlib import Path
import torch
import json
from vllm import _custom_ops as ops
from vllm_patches.qsa_order import select

held=[]

def oracle(x,length,k):
    base=torch.argsort(x,dim=1,descending=True,stable=True)[:,:k].to(torch.int32)
    return base.sort(dim=1).values.masked_fill(torch.arange(k,device=x.device)>=length[:,None],-1)

def run(rows,n,kind):
    torch.manual_seed(556)
    k=512
    device="cuda"
    length=torch.randint(1,n+1,(rows,),device=device,dtype=torch.int32)
    if rows>8:length[:8]=torch.tensor([0,1,17,511,512,513,515,n],device=device)
    x=torch.randn((rows,n+8),device=device)[:,:n]
    if kind=="ties":x.copy_(x.bfloat16().float().relu())
    if kind=="flat":x.fill_(1)
    x.masked_fill_(torch.arange(n,device=device)>=length[:,None],-torch.inf)
    actual=torch.empty((rows,k),device=device,dtype=torch.int32)
    def launch(mode):
        args=x,1,length,actual,rows,x.stride(0),1,k
        if mode=="native":ops.top_k_per_row_decode(*args)
        else:select(ops,mode,*args)
    res={}
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for mode in os.getenv("BW_CHECK","canonical").split(","):
            print("capture",mode,rows,n,kind,flush=True)
            launch(mode)
            target=oracle(x,length,k)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=s):launch(mode)
            held.append((graph,s,x,length,actual))
            graph.replay()
            y=actual.clone()
            mismatches=[]
            for _ in range(6):
                graph.replay()
                mismatches.append((actual!=y).any(dim=1).sum().item())
            def check():
                idx=actual.masked_fill(torch.arange(k,device=device)>=length[:,None],2147483647)
                ordered=idx.sort(dim=1).values.masked_fill(torch.arange(k,device=device)>=length[:,None],-1)
                return (ordered!=target).any(dim=1).sum().item()
            bad=check()
            s.synchronize()
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            start.record()
            wall=time.perf_counter()
            for _ in range(25):graph.replay()
            end.record()
            end.synchronize()
            elapsed=(time.perf_counter()-wall)*40000
            valid=torch.arange(n,device=device)<length[:,None]
            old=x.clone()
            x.copy_(torch.where(valid,-x,x))
            target=oracle(x,length,k)
            graph.replay()
            changed=check()
            x.copy_(old)
            res[mode]=dict(mismatch=bad,swapped=changed,unstable=max(mismatches),us=elapsed,event_us=start.elapsed_time(end)*40)
            if mode=="canonical" and (bad or changed or max(mismatches)):
                raise RuntimeError((rows,n,kind,res[mode]))
        s.synchronize()
    return dict(rows=rows,columns=n,kind=kind,methods=res)

if __name__=="__main__":
    report=[]
    p=Path(sys.argv[1])
    for rows,n in [(1,16384),(32,16384),(513,4096),(2048,16400)]:
        for kind in ("random","ties","flat"):
            row=run(rows,n,kind)
            report.append(row)
            print(row,flush=True)
            p.write_text(json.dumps(report,indent=2))
    torch.cuda.synchronize()
    print("topk verified",len(report),flush=True)
