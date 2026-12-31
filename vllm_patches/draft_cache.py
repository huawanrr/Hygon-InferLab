from functools import lru_cache
from hashlib import sha256
from pathlib import Path

@lru_cache(maxsize=1)
def check_revision():
    import vllm
    root=Path(vllm.__file__).resolve().parent
    required={
        "v1/worker/mamba_utils.py":"7382bcc8a7b070eaec44339379ebce485777fe23b97e05ee108088faa707c7e6",
        "v1/worker/gpu/model_states/mamba_hybrid.py":"573e130ac5587d4822fabf97adad1ad0fda02ff83c5e70df879a5bb175ae845c",
        "v1/core/sched/scheduler.py":"2573c51b6349314fba0b3a8cf15c942bc1b55ed550cdaa0f77ca6102a8d840be",
        "v1/worker/gpu/spec_decode/autoregressive/speculator.py":"97e6bfe9a50f4dd6455702e1fd0bfb4ae98edcd45ba812f9e0d3250916b28e3f",
        "models/qwen4_exp/amd/mtp.py":"4216bde1d9b7cac1d1dbd8ef114d401887edd727ff85252cc08bf8da576b6006",
        "models/qwen4_exp/amd/model.py":"e9ee63d7921d1fba937a3674320225a1f914e668d5a2f91dbde11dfc70e2214e",
        "models/qwen4_exp/amd/qsa.py":"5c1291609f9f7f8d1145c8b97439bfd3d1305278c258f1aa0ea1c1ac0a3b5ac8"}
    for name,h in required.items():
        if sha256((root/name).read_bytes()).hexdigest()!=h:raise RuntimeError("unsupported MTP cache projection "+name)

def canonicalize(state,batch):
    check_revision()
    n=batch.num_reqs
    ctx=state._mamba_ctx
    idx=batch.idx_mapping[:n]
    cols=state._mamba_state_idx_gpu
    if not state._align_mode or not ctx or not ctx.is_initialized or len(idx)!=n or n<=0:
        raise ValueError("MTP transition requires live aligned state")
    edges=(cols+1)*ctx.block_size
    ctx.run_fused_postprocess_align(n,state.num_accepted_tokens_gpu,cols,edges,idx)

def position_prefix(positions,n):
    if not 0<n<=positions.size(-1):raise ValueError("invalid draft position width")
    return positions[..., :n]

def project(model,tokens,positions,hidden,meta):
    if model.num_mtp_layers!=1 or len(model.layers)!=1:raise ValueError("requires one draft layer")
    layer=model.layers[0]
    if layer.ple is not None or layer.layer_type!="full_attention":raise ValueError("unsupported draft layer")
    attn=layer.self_attn
    main=meta[attn.layer_name]
    raw=meta[attn.indexer.raw_key_cache.prefix]
    if main.num_actual_tokens!=raw.num_actual_tokens or attn.kv_cache.numel()==0:raise ValueError("draft cache not ready")
    n=main.num_actual_tokens
    if not 0<n<=len(tokens) or n>positions.size(-1) or n>len(hidden) or n>len(main.slot_mapping):
        raise ValueError("inconsistent MTP projection extent")
    tokens=tokens[:n]
    positions=position_prefix(positions,n)
    hidden=hidden[:n]
    embed=model.fc_embedding(model.pre_fc_norm_embedding(model.embed_input_ids(tokens)))
    state=model.pre_fc_norm_hidden(hidden.view(n,model.hc_count,model.hidden_size).flatten(-2))
    fused=embed.unsqueeze(-2)+model.fc_hidden(state.view(n,model.hc_count,model.hidden_size))
    _,x,_=layer.attn_hyper_connection.mix(fused.flatten(-2))
    qkv,_=attn.qkv_proj(x)
    _,key,value,_=attn._project_qkv_gate(qkv,positions)
    shape=(n,attn.num_kv_heads,attn.head_dim)
    indexer=attn.indexer
    old=indexer.skip_topk
    try:
        indexer.skip_topk=True
        indexer(x,positions,attn.topk_indices_buffer[:main.num_actual_tokens])
    finally:indexer.skip_topk=old
    attn.impl.do_kv_cache_update(attn,key.view(shape),value.view(shape),attn.kv_cache,main.slot_mapping[:n])
    return n

def advance(spec,batch,call):
    from vllm.forward_context import BatchDescriptor,set_forward_context
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import prepare_prefill_inputs
    check_revision()
    if spec.num_speculative_steps!=1 or call.get("aux_hidden_states") or (call.get("mm_inputs") and call["mm_inputs"][0]):
        raise ValueError("requires text-only Qwen4 MTP1")
    sync=call.get("dp_sync")
    counts=getattr(sync,"num_tokens_across_dp",None)
    if counts is None:raise ValueError("KV projection needs the original DP sizes")
    num=batch.num_tokens_after_padding
    hidden=call["last_hidden_states"][:num]
    meta=call["attn_metadata"]
    if len(hidden)!=num or not isinstance(meta,dict):raise ValueError("missing MTP metadata")
    prepare_prefill_inputs(spec.last_token_indices,spec.current_draft_step,spec.input_buffers,batch,
        call["num_sampled"],call["num_rejected"],call["last_sampled"],call["next_prefill_tokens"],spec.max_num_reqs)
    with set_forward_context(meta,spec.vllm_config,num_tokens=num,num_tokens_across_dp=counts,
            slot_mapping=call["slot_mappings"],batch_descriptor=BatchDescriptor(num_tokens=num)):
        return project(spec.model.model,spec.input_buffers.input_ids[:num],position_prefix(spec.input_buffers.positions,num),hidden,meta)
