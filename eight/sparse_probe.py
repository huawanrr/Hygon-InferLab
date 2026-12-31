import random
import sys
import json
import statistics
from pathlib import Path
import torch
from vllm.models.qwen4_exp.amd.ops import qsa

class Configure:
    def __init__(self,op,warps,width,height=0):
        self.op=op
        self.warps=warps
        self.width=width
        self.height=height

    def __getitem__(self,grid):
        def run(*args,**kwargs):
            assert kwargs["NUM_SPLITS"]==1 and kwargs["BLOCK_N"]==64 and kwargs["TOPK"]==2051
            kwargs.update(BLOCK_N=self.width,NUM_TILES=(2050+self.width)//self.width,num_warps=self.warps)
            if self.height:
                assert self.height>=kwargs['GROUP_SIZE']
                kwargs['BLOCK_M']=self.height
            return self.op[grid](*args,**kwargs)
        return run

def time_ms(fn):
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(4):fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/4

def data(rows,block,seq,tp):
    torch.manual_seed(rows+seq+tp)
    heads=16//tp
    kvheads=max(1,2//tp)
    pages=((65536+block-1)//block+7)//8*8
    stride=block*(256*kvheads*2+32)*10
    table=torch.randperm(pages,dtype=torch.int32,device="cuda").reshape(1,-1)
    req=torch.zeros(rows,dtype=torch.int32,device="cuda")
    q=torch.randn((rows,heads,256),dtype=torch.bfloat16,device="cuda")
    cache=torch.empty_strided((pages,block,2,kvheads,256),(stride,512*kvheads,256*kvheads,256,1),dtype=q.dtype,device=q.device)
    cache.normal_()
    k,v=cache.unbind(2)
    pos=torch.arange(seq-rows+1,seq+1,device=q.device,dtype=torch.long).clamp_min_(1)
    scores=torch.rand((rows,seq//4),device=q.device)
    scores.masked_fill_(torch.arange(seq//4,device=q.device)[None,:]>=pos[:,None]//4,-torch.inf)
    blocks=scores.topk(512,1).indices
    blocks=torch.where(blocks<pos[:,None]//4,blocks,999999).sort(dim=1).values.to(torch.int32)
    sel=qsa.expand_qsa_block_indices_cuda(blocks,pos-1,torch.tensor([seq],device=q.device,dtype=torch.int32),req,4,2048)
    if not torch.equal((sel>=0).sum(1),torch.minimum(pos//4,torch.full_like(pos,512))*4+pos%4):raise RuntimeError("bad indices")
    return q,k,v,sel,table,req

def probe(rows,block,seq,tp,variants,run_id):
    inputs=data(rows,block,seq,tp)
    original=qsa._qsa_sparse_paged_gqa_splitk_kernel
    invoke=lambda:qsa.qsa_sparse_paged_attention(*inputs)
    ref=invoke()
    if not torch.isfinite(ref).all().item():raise ValueError("bad reference")
    measures={}
    methods={}
    try:
        for variant in variants:
            w,n=variant[:2]
            m=variant[2] if len(variant)>2 else 0
            key=f"w{w}_n{n}"+(f"_m{m}" if m else "")
            obj=Configure(original,w,n,m)
            qsa._qsa_sparse_paged_gqa_splitk_kernel=obj
            try:
                actual=invoke()
                diff=(actual.float()-ref.float()).abs()
                if not torch.isfinite(diff).all().item():raise ValueError("nonfinite result")
                measures[key]=dict(ms=[],divergent=(diff!=0).sum().item(),max_diff=diff.max().item(),
                                   mean_diff=diff.mean().item(),size=diff.numel(),stable=torch.equal(invoke(),actual),warps=w,tile=n,padded=m)
            except Exception as e:
                measures[key]=dict(error=type(e).__name__+" "+str(e)[:160])
                print(key,measures[key],flush=True)
                continue
            methods[key]=obj
        order=list(methods)
        rng=random.Random(7)
        for _ in range(7):
            rng.shuffle(order)
            for key in order:
                qsa._qsa_sparse_paged_gqa_splitk_kernel=methods[key]
                measures[key]["ms"].append(time_ms(invoke))
        base=statistics.median(measures["w2_n64"]["ms"])
        for key in methods:
            info=measures[key]
            info["median"]=statistics.median(info["ms"])
            info["speedup"]=base/info["median"]
        print(run_id,rows,block,seq,tp,[(k,round(measures[k]["median"],3),round(measures[k]["speedup"],2),measures[k]["divergent"]) for k in methods],flush=True)
        return dict(rows=rows,block=block,seq=seq,tp=tp,groups=measures)
    finally:qsa._qsa_sparse_paged_gqa_splitk_kernel=original

if __name__=="__main__":
    path=Path(sys.argv[1])
    if path.exists():raise FileExistsError(path)
    variants=[(2,64),(1,64),(4,64),(8,64),(2,32),(4,32),(2,16),(1,64,16),(2,64,16),(4,64,16),(2,32,16),(4,32,16),(2,16,16)]
    data_rows=[]
    for i,shape in enumerate(((1056,528,4200,4),(528,528,6788,4),(2112,528,65013,4),(2048,128,2048,4),
                              (2048,128,4240,4),(1056,1056,4930,1),(528,1056,49153,1))):
        data_rows.append(probe(*shape,variants,i))
        path.write_text(json.dumps(data_rows,indent=2,allow_nan=False))
    print("verified",len(data_rows),flush=True)
