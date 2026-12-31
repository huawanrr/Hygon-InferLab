import os

def settings(mode):
    modes={"aligned":(0,64,4),"matrix64":(16,64,4),"matrix32":(16,32,2),"matrix16":(16,16,2)}
    if mode not in modes:raise ValueError(("unsupported attention profile",mode))
    return modes[mode]

def launch(kernel,profile,q,k,v,sel,t,r,out=None):
    import torch
    padded,width,warps=profile
    rows,heads,dim=q.shape
    pages,block,kv,width_head=k.shape
    if not (rows>=1 and pages>=1 and width_head==dim==256 and (heads,kv) in ((4,1),(16,2),(2,1))
            and k.shape==v.shape and sel.shape==(rows,2051) and r.shape==(rows,) and t.ndim==2
            and min(t.shape)>0 and all(a.is_cuda and a.device==q.device and a.stride(-1)==1 for a in (q,k,v,sel,t,r))
            and q.dtype==k.dtype==v.dtype==torch.bfloat16 and sel.dtype==r.dtype==t.dtype==torch.int32):
        raise ValueError("unsupported BF16 paged QSA layout")
    if out is None:out=torch.empty_like(q)
    if (out.shape!=q.shape or out.device!=q.device or out.dtype!=q.dtype or out.stride(-1)!=1):
        raise ValueError("unexpected output buffer")
    kernel[(rows,kv,1)](q,k,v,sel,t,r,out,out,out,q.stride(0),q.stride(1),k.stride(0),k.stride(1),k.stride(2),
        v.stride(0),v.stride(1),v.stride(2),sel.stride(0),t.stride(0),out.stride(0),out.stride(1),
        rows,pages,t.shape[0],TOPK=2051,PAGE_SIZE=block,PAGE_TABLE_WIDTH=t.shape[1],GROUP_SIZE=heads//kv,
        HEAD_DIM=dim,NUM_QUERY_HEADS=heads,NUM_SPLITS=1,NUM_TILES=(2050+width)//width,
        BLOCK_M=padded or heads//kv,BLOCK_N=width,num_warps=warps,num_stages=1)
    return out

def install(module):
    import torch
    if os.environ.get("BW_TOPK")!="canonical" or os.getenv("BW_QSA_TILE"):
        raise ValueError("fixed QSA requires canonical indexing without retile")
    mode=os.environ["BW_QSA_FIXED"]
    profile=settings(mode)
    original=module.qsa_sparse_paged_attention
    kernel=module._qsa_sparse_paged_gqa_splitk_kernel
    minimum=int(os.getenv("BW_QSA_MIN","1"))
    if minimum<1 or minimum>513:raise ValueError("bad minimum batch")
    print("BW_QSA_FIXED",mode,minimum,flush=True)
    def run(q,k_cache,v_cache,logical_indices,block_table,token_to_req,out=None):
        if q.shape[0]<minimum:
            return original(q,k_cache,v_cache,logical_indices,block_table,token_to_req,out)
        return launch(kernel,profile,q,k_cache,v_cache,logical_indices,block_table,token_to_req,out)
    module.qsa_sparse_paged_attention=run
