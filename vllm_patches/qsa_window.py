import os

def choose_columns(maximum,ratio,k,capacity):
    if not isinstance(maximum,int) or maximum<=0 or k!=512 or ratio!=4:return capacity
    visible=maximum//ratio
    if visible<=k:return 0
    return min(capacity,1<<(visible-1).bit_length())

def window_select(ops,q,cache,m,out,width):
    import torch
    k=512
    top=2048
    ratio=4
    n=q.shape[0]
    if out is None:out=torch.empty((n,top+ratio-1),device=q.device,dtype=torch.int32)
    if out.shape!=(n,top+ratio-1) or out.dtype!=torch.int32:raise ValueError("bad QSA output layout")
    if not n:return out
    if width==0:
        blocks=torch.arange(k,device=q.device,dtype=torch.int32).expand(n,-1)
        return ops.expand_qsa_block_indices_cuda(blocks,m.logical_positions,m.seq_lens,m.token_to_req,ratio,top,out)
    limit=max(1,(128<<20)//(4*width))
    buffer=torch.empty((min(n,limit),k),device=q.device,dtype=torch.int32)
    for i in range(0,n,limit):
        stop=min(n,i+limit)
        r=slice(i,stop)
        blocks=buffer[:stop-i]
        scores,valid=ops.qsa_mqa_paged(q[r],cache,m.block_table,m.token_to_req[r],m.logical_positions[r],
            m.seq_lens,ratio,num_columns=width)
        ops.ops.top_k_per_row_decode(scores,1,valid,blocks,stop-i,scores.stride(0),1,k)
        ops.expand_qsa_block_indices_cuda(blocks,m.logical_positions[r],m.seq_lens,m.token_to_req[r],ratio,top,out[r])
    return out

def install(module):
    import torch
    if os.environ.get("BW_TOPK")!="canonical":raise ValueError("QSA window requires deterministic top-k")
    old=module.QSAIndexer._select
    seen=set()
    verify=os.getenv("BW_WINDOW_PROVE")=="1"
    def select(layer,q,metadata,out):
        if (layer.token_topk!=2048 or layer.compress_ratio!=4 or not metadata.num_prefill_tokens
            or not q.shape[0] or torch.cuda.is_current_stream_capturing()):
            return old(layer,q,metadata,out)
        from vllm.models.qwen4_exp.amd.ops import qsa
        cache=layer.compressed_key_cache.kv_cache
        capacity=metadata.block_table.shape[1]*cache.shape[1]
        width=choose_columns(metadata.max_seq_len,layer.compress_ratio,512,capacity)
        if width==capacity:return old(layer,q,metadata,out)
        result=window_select(qsa,q,cache,metadata,out,width)
        if width not in seen:
            if verify:
                baseline=old(layer,q,metadata,None)
                if not torch.equal(baseline,result):raise ValueError(("QSA indices diverged",width,q.shape))
            seen.add(width)
            print("BW_QSA_WINDOW",capacity,width,metadata.max_seq_len,q.shape[0],verify,flush=True)
        return result
    module.QSAIndexer._select=select
