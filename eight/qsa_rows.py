import sys
from pathlib import Path
import statistics
import json
import torch
from sparse_probe import data,time_ms,qsa

class TraceSplit:
    def __init__(self,op):
        self.op=op
        self.hit=None

    def __getitem__(self,grid):
        def call(*args,**kw):
            self.hit={key:kw[key] for key in ("NUM_SPLITS","BLOCK_N","BLOCK_M","NUM_TILES","num_warps")}
            if self.hit["NUM_SPLITS"]!=grid[-1]:raise ValueError("invalid split")
            return self.op[grid](*args,**kw)
        return call

def compare(out,target):
    if not torch.isfinite(out).all().item() or not torch.isfinite(target).all().item():raise ValueError("nonfinite data")
    delta=(out.float()-target.float()).abs()
    return dict(values=delta.numel(),affected=(delta!=0).sum().item(),max_abs=delta.max().item(),
        mean_abs=delta.mean().item(),norm=(delta.norm()/target.float().norm()).item())

def run(tp,block,length):
    q,k,v,s,t,r=data(1056,block,length,tp)
    samples=[]
    op=qsa._qsa_sparse_paged_gqa_splitk_kernel
    scope=TraceSplit(op)
    qsa._qsa_sparse_paged_gqa_splitk_kernel=scope
    try:
        def invoke(n):return qsa.qsa_sparse_paged_attention(q[-n:],k,v,s[-n:],t,r[-n:])
        baseline=invoke(len(q))
        if scope.hit["NUM_SPLITS"]!=1:raise ValueError("unexpected full-width mode")
        for n in (1,4,8,16,31,32,33,64,96,128,180,256,257,336,512,513,528,1056):
            actual=invoke(n)
            stable=torch.equal(actual,invoke(n))
            report=compare(actual,baseline[-n:])
            if scope.hit["NUM_SPLITS"]==1 and report["affected"]:raise ValueError("same tile shape changed result")
            if not stable:raise ValueError("unstable attention with unchanged inputs")
            ms=[time_ms(lambda:invoke(n)) for _ in range(5)]
            samples.append(dict(tp=tp,block=block,length=length,rows=n,stable=stable,call=scope.hit,ms=ms,median=statistics.median(ms),**report))
            print(tp,length,n,scope.hit["NUM_SPLITS"],round(statistics.median(ms),3),report["affected"],report["max_abs"],flush=True)
    finally:qsa._qsa_sparse_paged_gqa_splitk_kernel=op
    return samples

if __name__=="__main__":
    path=Path(sys.argv[1])
    if path.exists():raise FileExistsError(path)
    rows=[]
    for case in [(4,528,2048),(4,528,10368),(4,128,51053),(1,1056,10368)]:
        rows.extend(run(*case))
        path.write_text(json.dumps(rows,indent=2,allow_nan=False))
    print("verified",len(rows),flush=True)
