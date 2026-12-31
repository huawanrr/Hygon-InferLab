import functools
import hashlib
from pathlib import Path
from .first_input import valid_first
from .handoff import emit

def handoff(request,count,record,require_native=True):
    n,tid,_=record
    p=request.kv_transfer_params or {}
    if not ((p.get("bw_native") or not require_native) and p.get("bw_whole") and not p.get("bw_probe") and not p.get("bw_skip")
        and count==1 and n==request.num_computed_tokens and request.num_tokens==request.num_prompt_tokens==n+1
        and p.get("bw_size")==p.get("bw_cut")==n and tid==p.get("transfer_id") and tid
        and getattr(getattr(request,"sampling_params",None),"prompt_logprobs",None) is None):return
    token=p.get("bw_first")
    if valid_first(n,token) and request.prompt_token_ids[-1]==token:return token

def receive(out,rid,request,record):
    count=out.num_scheduled_tokens[rid]
    if count==2 and out.scheduled_spec_decode_tokens.get(rid)==[-1]:
        if handoff(request,1,record,require_native=False) is None:return
        if (getattr(out,"num_spec_tokens_to_schedule",1)!=1
                or out.total_num_scheduled_tokens!=sum(out.num_scheduled_tokens.values())
                or getattr(request,"num_output_placeholders",0)
                or getattr(request,"spec_token_ids",())):raise ValueError("unexpected MTP placeholder")
        out.num_scheduled_tokens[rid]=1
        out.total_num_scheduled_tokens-=1
        del out.scheduled_spec_decode_tokens[rid]
        count=1
        emit("draft_unpad",record[1],old=2,new=1,total=out.total_num_scheduled_tokens)
    if count!=1 or out.scheduled_spec_decode_tokens.get(rid):return
    return handoff(request,count,record)

def plan(out,state):
    if not state or not state.has_prefill or out.scheduled_spec_decode_tokens or out.scheduled_encoder_inputs:return ()
    if state.num_tokens!=len(state.req_ids) or any(v!=1 for v in state.num_scheduled_tokens):return ()
    supplied=getattr(out.kv_connector_metadata,"bw_decode_inputs",None)
    imported=getattr(out.kv_connector_metadata,"bw_imported",None)
    if not supplied or not imported:return ()
    rows=[]
    for i,rid in enumerate(state.req_ids):
        if not state.is_prefilling_np[i]:continue
        if rid not in supplied or rid not in imported:return ()
        n,tid,_=imported[rid]
        token=supplied[rid]
        if not (state.num_computed_prefill_tokens_np[i]==n and state.prefill_len_np[i]==n+1 and
                tid and valid_first(n,token)):return ()
        rows.append((i,token,tid))
    return tuple(rows)

def width(dummy,q):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group
    value=torch.tensor([int(not dummy and q==x) for x in (1,2)]+[int(not dummy and q not in (1,2))],device="cpu",dtype=torch.int32)
    dist.all_reduce(value,op=dist.ReduceOp.MAX,group=get_dp_group().cpu_group)
    if not dummy:return q
    a,b,other=value.tolist()
    if other or a and b:return None
    return 1 if a else 2 if b else q

def classify(runner,module,gate,out,state,q,dummy,agree=width):
    gate.inputs=None
    if not dummy and q is None and (rows:=plan(out,state)):
        flags=state.is_prefilling_np.copy()
        flags.fill(False)
        state=state._replace(is_prefilling_np=flags,has_prefill=False)
        q=module.get_uniform_decode_token_count(len(state.req_ids),state.num_tokens,
            int(state.num_scheduled_tokens.max()),state.has_prefill)
        if q!=1:raise ValueError("imported token width")
        gate.inputs=(out,rows)
    q=agree(dummy,q)
    runner.cudagraph_manager._bw_idle_width=q if dummy else None
    return state,q

def stage(runner,gate,out,state,desc,full):
    pending,gate.inputs=gate.inputs,None
    if not pending:return
    original,rows=pending
    if (original is not out or state.has_prefill or state.num_tokens!=len(state.req_ids) or
            full and (desc.uniform_token_count!=1 or desc.num_tokens!=desc.num_reqs)):
        raise ValueError("invalid imported input descriptor")
    for idx,token,tid in rows:runner.input_buffers.input_ids[idx].fill_(token)
    emit("draft_join",[tid for _,_,tid in rows],rank=gate.rank,graph=full,n=state.num_tokens,padded=desc.num_tokens)

def align(prior):
    @functools.wraps(prior)
    def choose(cudagraph_manager,num_reqs,num_tokens,uniform_token_count,dp_size,dp_rank,**kwargs):
        size=getattr(cudagraph_manager,"_bw_idle_width",None)
        if size is not None:
            cudagraph_manager._bw_idle_width=None
            if num_reqs!=1 or size not in (1,2) or dp_size!=4:raise ValueError("unexpected idle descriptor")
            num_tokens=uniform_token_count=size
            kwargs.update(max_query_len=size,uniform_decode=size==2)
        return prior(cudagraph_manager,num_reqs,num_tokens,uniform_token_count,dp_size,dp_rank,**kwargs)
    return choose

def install(module):
    root=Path(module.__file__).parent
    for name,digest in (("model_runner.py","5d6aa0b3dd567b0a3e5d6a32723ffeac5f331ee37b4e35804a7e011120212f48"),
            ("input_batch.py","59b91bba8afe8382b86de24bc6eb8e44dfc1c08db5f60804a40ef8f3e76db5ce"),
            ("dp_utils.py","36ad484fcfbee10976944fb56ccfcd111590c5a4e6d729f70461b6afbc5dfbce")):
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise RuntimeError("unsupported "+name)
    module.dispatch_cg_and_sync_dp=align(module.dispatch_cg_and_sync_dp)
    print("BW_NATIVE_MTP_INPUT",flush=True)
