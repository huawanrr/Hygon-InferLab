import json
import statistics
import torch
import triton
import triton.language as tl

@triton.jit
def combine(X,W,Y,H:tl.constexpr,K:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    h=tl.program_id(1)*B+tl.arange(0,B)
    acc=tl.full((B,),0,tl.float32)
    for k in tl.static_range(K):
        w=tl.load(W+row*K+k)
        x=tl.load(X+(row*K+k)*H+h,mask=h<H,other=0).to(tl.float32)
        acc=acc+x*w
    tl.store(Y+row*H+h,acc,mask=h<H)

def timed(fn):
    for _ in range(10): fn()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    times=[]
    for _ in range(7):
        a.record()
        for _ in range(100): fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*10)
    return statistics.median(times)

def test():
    torch.manual_seed(123)
    results=[]
    for n in (1,8,16,32,64,128,512,2048):
        x=torch.randn(n,8,2048,device="cuda",dtype=torch.bfloat16)
        w=torch.randn(n,8,device="cuda").softmax(1)
        y=torch.empty(n,2048,dtype=x.dtype,device="cuda")
        ref=lambda:torch.bmm(w.unsqueeze(1),x.float()).squeeze(1).bfloat16()
        gold=(x.float()*w.unsqueeze(-1)).sum(1).bfloat16()
        trials=[]
        for b in (128,256,512,1024):
            fn=lambda:combine[(n,triton.cdiv(2048,b))](x,w,y,2048,8,b,num_warps=4)
            fn()
            torch.testing.assert_close(y,gold,atol=.007813,rtol=.008)
            trials.append((timed(fn),b,float((gold.float()-y.float()).abs().max())))
        best=min(trials)
        results.append(dict(tokens=n,triton_us=best[0],block=best[1],max_abs=best[2],torch_bmm_us=timed(ref),trials=trials))
    print(json.dumps(results))

if __name__=="__main__":
    test()
