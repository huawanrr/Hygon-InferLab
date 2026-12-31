import os
import json
from pathlib import Path
from hashlib import sha256
import torch
import triton
import triton.language as tl

@triton.jit
def _max(a,b):
    return tl.maximum(a,b)

@triton.jit
def bw_ep_dispatch(indices,mapping,order,experts,post,n,rows:tl.constexpr,span:tl.constexpr,fold:tl.constexpr,local_count:tl.constexpr,world_count:tl.constexpr):
    lanes=tl.arange(0,span)
    live=lanes<n
    raw=tl.load(indices+lanes,mask=live,other=-1)
    valid=live & (raw>=0) & (raw<world_count)
    logical=tl.where(valid,raw,0).to(tl.int32)
    mapped=tl.load(mapping+logical,mask=valid,other=-1)
    local=tl.where(valid&(mapped>=0)&(mapped<local_count),mapped,-1).to(tl.int32)
    if fold:
        key=tl.where(live,tl.where((local>=0)&(local<local_count),local,local_count),local_count+1)
        pairs=tl.sort(key*span+lanes)
        bucket=pairs//span
        prev=tl.gather(bucket,tl.maximum(lanes-1,0),axis=0)
        start=tl.associative_scan(tl.where(bucket!=prev,lanes,0),0,_max)
        offset=(lanes-start)%rows
        first=(offset==0)&live
        inc=first.to(tl.int32)
        block=tl.cumsum(inc,axis=0)-1
        tl.store(order+block*rows+offset,pairs%span,mask=live)
        tl.store(experts+block,tl.where(bucket<local_count,bucket,-1),mask=first)
        tl.store(post,tl.sum(inc,0)*rows)
    else:
        tl.store(experts+lanes,tl.where((local>=0)&(local<local_count),local,-1),mask=live)
        tl.store(post,n*rows)

def dispatch(ids,mapping,rows,variant):
    n=ids.numel()
    total=mapping.numel()
    if (not ids.is_cuda or ids.device!=mapping.device or not ids.is_contiguous() or not mapping.is_contiguous()
        or ids.dtype not in (torch.int32,torch.int64) or mapping.dtype not in (torch.int32,torch.int64)):
        raise ValueError("invalid EP4 tensors")
    if total<256 or total%4 or mapping.ndim!=1:raise ValueError("unbalanced EP4 physical slots")
    local_count=total//4
    if not 0<n<=1024 or rows not in (16,32,64):raise ValueError("unsupported EP4 batch")
    fold=variant=="fold"
    if not fold and variant!="direct":raise ValueError("unknown EP assignment")
    groups=min(n,local_count+1+triton.cdiv(n,rows)) if fold else n
    order=torch.full((groups*rows,),n,device=ids.device,dtype=torch.int32) if fold else None
    experts=(torch.full((groups,),-1,device=ids.device,dtype=torch.int32) if fold else
        torch.empty((groups,),device=ids.device,dtype=torch.int32))
    post=torch.empty((1,),device=ids.device,dtype=torch.int32)
    span=max(64,triton.next_power_of_2(n))
    with torch.cuda.device(ids.device):
        bw_ep_dispatch[(1,)](ids,mapping,order if fold else experts,experts,post,n,rows,span,fold,local_count,total,
            num_warps=1 if span<=64 else 4,num_stages=1)
    return order,experts,post

def install(module):
    import inspect
    source=inspect.getfile(module._prepare_expert_assignment)
    if sha256(Path(source).read_bytes()).hexdigest()!="7072eb06237be9d33dcb0ef7101410f886a6363c98cbee70a014c68b70f639cb":
        raise ImportError("unexpected assignment backend")
    profile=Path(os.environ["BW_EP_PLAN"])
    obj=json.loads(profile.read_text())
    total=obj["experts"]
    if obj["architecture"]!="BW" or total<256 or obj["local"]*4!=total or obj["k"]!=8:
        raise ValueError("invalid EP4 plan")
    choices={int(m):v for m,v in obj["choices"].items()}
    if not choices or any(m<1 or m>128 or v not in ("fold","direct") for m,v in choices.items()):
        raise ValueError("unvalidated EP4 configuration")
    prior=module._prepare_expert_assignment
    seen=set()
    from .ep_guard import PhysicalMaps,watch,check_width,require_hook
    eplb=os.getenv("BW_EPLB")=="1"
    approved=PhysicalMaps(total)
    watch(approved.validate)
    def resolve(mapping,freeze):
        from vllm.distributed.parallel_state import get_ep_group
        try:
            if get_ep_group().world_size!=4:return None
        except (AssertionError,RuntimeError,AttributeError):return None
        if mapping.device.index!=torch.cuda.current_device():return None
        return approved.resolve(mapping,torch.cuda.is_current_stream_capturing(),freeze)
    def apply(topk_ids,config,num_tokens,top_k_num,global_num_experts,expert_map,**kw):
        freeze=eplb and require_hook()
        if top_k_num==8 and expert_map is not None:
            check_width(total,global_num_experts,expert_map.numel())
        flavor=choices.get(num_tokens)
        if (top_k_num==8 and global_num_experts==total and expert_map is not None
            and topk_ids.is_cuda and topk_ids.device==expert_map.device
            and expert_map.dtype in (torch.int32,torch.int64) and topk_ids.dtype in (torch.int32,torch.int64)
            and expert_map.ndim==1 and expert_map.numel()==total and expert_map.is_contiguous() and topk_ids.is_contiguous()
            and topk_ids.numel()==num_tokens*8 and not any(kw.values())
            and flavor and config.get("BLOCK_SIZE_M") in (16,32,64) and (checked:=resolve(expert_map,freeze)) is not None):
            if num_tokens not in seen:
                print("BW_EP_DISPATCH",num_tokens,flavor,config["BLOCK_SIZE_M"],flush=True)
                seen.add(num_tokens)
            return dispatch(topk_ids,checked,config["BLOCK_SIZE_M"],flavor)
        return prior(topk_ids,config,num_tokens,top_k_num,global_num_experts,expert_map,**kw)
    module._prepare_expert_assignment=apply
    print("BW_EP_PLAN",sha256(profile.read_bytes()).hexdigest(),choices,flush=True)
