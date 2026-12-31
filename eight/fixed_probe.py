import json
from pathlib import Path
import sys
import statistics
import random
import torch
from sparse_probe import data,time_ms,qsa
from qsa_rows import compare
from vllm_patches.qsa_fixed import launch,settings

def build(tp,block,length):
    q,k,v,s,t,r=data(1056,block,length,tp)
    size,pages,kv,dim=k.shape
    stride=block*(kv*512+32)*10
    raw=torch.empty_strided((size,pages,kv,2,dim),(stride,kv*512,512,256,1),device=q.device,dtype=q.dtype)
    raw[:,:,:,0].copy_(k)
    raw[:,:,:,1].copy_(v)
    k,v=raw.unbind(3)
    return q,k,v,s,t,r

def ground_truth(q,k,v,s,t,r,which):
    answers=[]
    ratio=q.shape[1]//k.shape[2]
    for i in which:
        logical=s[i].long()
        logical=logical[logical>=0]
        page=t[r[i],logical//k.shape[1]].long()
        slot=logical%k.shape[1]
        qq=q[i].cpu().double().view(k.shape[2],ratio,-1)
        kk=k[page,slot].transpose(0,1).cpu().double()
        vv=v[page,slot].transpose(0,1).cpu().double()
        weights=((qq@kk.transpose(1,2))*(qq.shape[-1]**-.5)).softmax(dim=-1)
        answers.append((weights@vv).reshape(q.shape[1],q.shape[2]))
    return torch.stack(answers)

def reference_errors(actual,reference,ids):
    sample=actual[ids].cpu().double()
    delta=(sample-reference).abs()
    return dict(elements=sample.numel(),max_abs=delta.max().item(),mean_abs=delta.mean().item(),
        relative_l2=(delta.norm()/reference.norm()).item(),rounded_diff=int((sample!=reference.bfloat16().double()).sum()))

def probe(tp,block,length,profiles):
    q,k,v,s,t,r=build(tp,block,length)
    modes=["native",*profiles]
    def invoke(n,mode):
        args=q[-n:],k,v,s[-n:],t,r[-n:]
        if mode=="native":return qsa.qsa_sparse_paged_attention(*args)
        return launch(qsa._qsa_sparse_paged_gqa_splitk_kernel,settings(mode),*args)
    full={m:invoke(len(q),m) for m in modes}
    ids=sorted({0,1,31,128,248,352,527,768,1023,1055})
    truth=ground_truth(q,k,v,s,t,r,ids)
    baselines={m:reference_errors(full[m],truth,ids) for m in modes}
    print(tp,block,length,"relative_l2",[(m,round(z["relative_l2"],6)) for m,z in baselines.items()],flush=True)
    groups=[]
    for n in (1,4,8,16,32,64,96,123,256,336,512,513,528,1056):
        stats={}
        for mode in modes:
            actual=invoke(n,mode)
            if not torch.equal(invoke(n,mode),actual):raise RuntimeError(("unstable",mode,n,tp))
            row=dict(ms=[],self_reference=compare(actual,full[mode][-n:]),native=compare(actual,invoke(n,"native")))
            stats[mode]=row
        order=list(modes)
        rng=random.Random(79)
        for _ in range(5):
            rng.shuffle(order)
            for mode in order:stats[mode]["ms"].append(time_ms(lambda:invoke(n,mode)))
        for z in stats.values():z["median"]=statistics.median(z["ms"])
        print(tp,block,length,n,[(m,round(z["median"],4),z["self_reference"]["affected"]) for m,z in stats.items()],flush=True)
        groups.append(dict(n=n,stats=stats))
    return dict(tp=tp,block=block,length=length,groups=groups,ref_rows=ids,accuracy=baselines)

if __name__=="__main__":
    f=Path(sys.argv[1])
    if f.exists():raise FileExistsError(f)
    torch.set_num_threads(1)
    layouts={"small":(4,528,4334),"large":(4,528,10368),"thin":(4,128,10368),"dp":(1,1056,10368),
        "long":(4,528,65046),"dplong":(1,1056,65046),"short":(4,528,2048),"dpthin":(1,128,4779)}
    name=sys.argv[2]
    profiles=["matrix16","matrix32","matrix64"]
    if layouts[name][0]==4:profiles.append("aligned")
    with torch.inference_mode():row=probe(*layouts[name],profiles)
    f.write_text(json.dumps(row,indent=2,allow_nan=False))
    print("verified",name,flush=True)
