import torch
import json
import time
import sys
from pathlib import Path
from vllm import _custom_ops as ops

def check(rows,columns,kind):
    device="cuda"
    torch.manual_seed(167)
    x=torch.randn((rows,columns),device=device,dtype=torch.float32)
    if kind=="flat":x.zero_()
    if kind=="ties":x=x.bfloat16().float().relu()
    length=torch.randint(520,columns+1,(rows,),device=device,dtype=torch.int32)
    x.masked_fill_(torch.arange(columns,device=device)[None,:]>=length[:,None],-torch.inf)
    k=512
    def native():
        y=torch.empty((rows,k),device=device,dtype=torch.int32)
        ops.top_k_per_row_decode(x,1,length,y,rows,x.stride(0),x.stride(1),k)
        return y
    y=native()
    canonical=y.sort(dim=1).values
    expected=x.topk(k,dim=1).values
    def diff(z):
        ordered=z.sort(dim=1).values
        valid=((ordered>=0)&(ordered<length[:,None])).all()&(ordered[:,1:]>ordered[:,:-1]).all()
        if not valid.item():raise RuntimeError("invalid index")
        return [(z!=y).any(dim=1).sum().item(),(ordered!=canonical).any(dim=1).sum().item(),
                (x.gather(1,z.long()).sort(dim=1,descending=True).values!=expected).any(dim=1).sum().item()]
    repeat=[diff(native()) for _ in range(8)]
    timings={}
    opset={"native":native,"sort_indices":lambda:native().sort(dim=1).values,
           "torch_topk":lambda:x.topk(k,dim=1).indices,"stable":lambda:torch.argsort(x,dim=1,descending=True,stable=True)[:,:k]}
    for name,fn in opset.items():
        for _ in range(2):fn()
        torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(10):fn()
        torch.cuda.synchronize()
        timings[name]=round((time.perf_counter()-t)*100000,2)
    return dict(rows=rows,columns=columns,kind=kind,different_order=max(t[0] for t in repeat),
        changed_set=max(t[1] for t in repeat),wrong_score=max(t[2] for t in repeat),us=timings)

if __name__=="__main__":
    a=[]
    for r,n in [(1,16368),(32,16368),(512,4096),(2048,16400)]:
        for kind in ("random","ties","flat"):
            a.append(check(r,n,kind))
            print(a[-1],flush=True)
            Path(sys.argv[1]).write_text(json.dumps(a,indent=2))
