from functools import wraps
from .handoff import emit

def candidate(request,count):
    p=request.kv_transfer_params or {}
    if getattr(getattr(request,"sampling_params",None),"prompt_logprobs",None) is not None:return None
    n=request.num_computed_tokens
    if not (count==1 and n>0 and n+1==request.num_prompt_tokens==request.num_tokens
            and p.get("bw_whole") and p.get("bw_join") and not p.get("bw_skip") and not p.get("bw_probe")
            and p.get("bw_size")==p.get("bw_cut")==n and p.get("bw_actual_local") is not None
            and request.prompt_token_ids[-1]==p.get("bw_first") and p.get("transfer_id")):return None
    return n,p["transfer_id"]

def selected(out,state):
    if not state or not state.has_prefill or out.scheduled_spec_decode_tokens or out.scheduled_encoder_inputs:return ()
    joins=getattr(out.kv_connector_metadata,"bw_joins",None)
    if not joins or state.num_tokens!=len(state.req_ids) or any(n!=1 for n in state.num_scheduled_tokens):return ()
    picked=[]
    for i,rid in enumerate(state.req_ids):
        if not state.is_prefilling_np[i]:continue
        row=joins.get(rid)
        if row is None:return ()
        n,tid=row
        if state.prefill_len_np[i]!=n+1 or state.num_computed_prefill_tokens_np[i]!=n:return ()
        picked.append(tid)
    return tuple(picked)

def install(module):
    runner=module.GPUModelRunner
    gather=runner.gather_batch_req_state
    prepare=runner.prepare_inputs
    if getattr(gather,"bw_join",False):raise RuntimeError("duplicate single-token graph hook")
    @wraps(gather)
    def collect(self,scheduler_output,dummy_run):
        state,uniform=gather(self,scheduler_output,dummy_run)
        if not dummy_run and uniform is None and self.decode_query_len==1 and selected(scheduler_output,state):
            return state,1
        return state,uniform
    @wraps(prepare)
    def inputs(self,scheduler_output,batch_req_state,batch_desc):
        batch=prepare(self,scheduler_output,batch_req_state,batch_desc)
        chosen=selected(scheduler_output,batch_req_state) if self.decode_query_len==1 else ()
        if chosen:
            graph=batch_desc.cg_mode==module.CUDAGraphMode.FULL
            if graph:
                if batch.num_tokens!=batch.num_reqs or batch.num_tokens_after_padding!=batch.num_reqs_after_padding:
                    raise ValueError("invalid single-token replay")
                batch.is_prefilling_np=batch.is_prefilling_np.copy()
                batch.is_prefilling_np.fill(False)
                batch.has_prefill=False
            emit("first_graph",list(chosen),graph=graph,n=batch.num_tokens,padded=batch.num_tokens_after_padding)
        return batch
    collect.bw_join=True
    runner.gather_batch_req_state=collect
    runner.prepare_inputs=inputs
    print("BW_FIRST_GRAPH",flush=True)
