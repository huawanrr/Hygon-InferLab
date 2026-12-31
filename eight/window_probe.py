import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from vllm.models.qwen4_exp.amd.ops import qsa
from vllm_patches.qsa_order import install
from vllm_patches.qsa_window import window_select,choose_columns

def run(cache,table,length,rows,pattern):
    r=table.shape[0]
    dev=table.device
    rng=torch.Generator(device=dev)
    rng.manual_seed(331*rows+length)
    q=torch.randn((rows,4,128),generator=rng,device=dev,dtype=torch.bfloat16)
    lengths=torch.tensor([length,max(1,length//2),max(1,length-38)],device=dev,dtype=torch.int32)
    req=torch.arange(rows,device=dev,dtype=torch.int32)%r
    offsets=(torch.arange(rows,device=dev)//r).flip(0)
    pos=(lengths[req].long()-1-offsets).clamp_min(0)
    if pattern=="flat":
        q.zero_()
    if rows>=16:
        pos[:8]=torch.tensor([0,1,2,3,4,5,6,7],device=dev)
        req[8]=-1
    m=SimpleNamespace(logical_positions=pos,token_to_req=req,seq_lens=lengths,block_table=table)
    capacity=table.shape[1]*cache.shape[1]
    width=choose_columns(length,4,512,capacity)
    original=lambda:qsa.qsa_select_paged_tokens(q,cache,table,req,pos,lengths,2048,4)
    narrow=lambda:window_select(qsa,q,cache,m,None,width) if width<capacity else original()
    target=original()
    misses=[]
    for _ in range(4):
        value=narrow()
        misses.append(int((value!=target).any(dim=1).sum().item()))
    if any(misses):raise ValueError(("not equal",length,rows,pattern,misses))
    def timed(fn):
        s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(3):fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)/3
    ref=[]
    opt=[]
    for i in range(5):
        if i%2:
            opt.append(timed(narrow))
            ref.append(timed(original))
        else:
            ref.append(timed(original))
            opt.append(timed(narrow))
    return dict(n=length,rows=rows,pattern=pattern,columns=capacity,trim=width,different=misses,
        baseline_ms=ref,window_ms=opt,ref=statistics.median(ref),opt=statistics.median(opt),
        speedup=statistics.median(ref)/statistics.median(opt))

def main(out):
    if out.exists():raise FileExistsError(out)
    torch.manual_seed(1)
    install(qsa,"canonical")
    results=[]
    for block,cases in ((528,[(1,1),(2048,512),(2051,33),(2052,33),(4096,1056),(4097,528),(8400,2112),
            (9280,513),(16384,528),(30720,528),(65046,256)]),(128,[(2048,64),(4096,512),(5400,512),(6144,2048),(65001,256)])):
        pages=((65536+block-1)//block+7)//8*8
        slots=pages*3
        cache=torch.empty_strided((slots,block//4,1,128),(block*5440,128,128,1),device="cuda",dtype=torch.bfloat16)
        cache.normal_()
        table=torch.randperm(slots,device="cuda",dtype=torch.int32).view(3,pages)
        for length,rows in cases:
            for kind in (["random","flat"] if 2048<=length<=9200 else ["random"]):
                item=run(cache,table,length,rows,kind)
                item["page"]=block
                print(block,length,rows,kind,item["trim"],round(item["ref"],3),round(item["opt"],3),round(item["speedup"],2),flush=True)
                results.append(item)
                out.write_text(json.dumps(results,indent=2))
    print("verified",len(results),sum(x["rows"] for x in results),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]))
