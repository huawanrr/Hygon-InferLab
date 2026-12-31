from hashlib import sha256
from pathlib import Path
import inspect
from .handoff import emit

def eligible(request,page):
    p=request.kv_transfer_params or {}
    return bool((p.get("bw_tail_one") or (p.get("bw_whole") and p.get("bw_size")==request.num_prompt_tokens-1))
        and p.get("do_remote_prefill") and not p.get("do_remote_decode")
        and p.get("transfer_id") and p.get("remote_engine_id") and p.get("remote_bootstrap_addr")
        and not p.get("bw_aligned") and not p.get("bw_probe") and not p.get("bw_skip")
        and (not p.get("bw_tier") or (p.get("bw_whole") and p.get("bw_tier") in ("seed","save","evict")))
        and request.num_tokens==request.num_prompt_tokens and request.num_prompt_tokens>page+1
        and (request.num_prompt_tokens-1)%page)

def lookup(manager,req,original,page,groups,trace=emit):
    if not eligible(req,page):return (*manager.get_computed_blocks(req),False)
    c=manager.coordinator
    if c.full_attention_group_id!=groups[0]:
        raise ValueError(("unrecognized attention group",c.full_attention_group_id,groups[0]))
    regular=manager.get_computed_blocks(req)
    result=original(manager,req)
    blocks,local,boundary,diverged=result
    prior=regular[1]
    if local<prior or local%page or local>=req.num_prompt_tokens-1 or (local>prior and not diverged):
        raise ValueError(("illegal hybrid lookup",prior,local,diverged))
    if local>prior:
        chain=blocks.blocks[groups[0]]
        if len(chain)*page!=local:raise ValueError("incomplete full attention coverage")
        for i,b in enumerate(chain):
            h=req.block_hashes[i]+groups[0].to_bytes(4,"big")
            if (b.is_null or b.block_hash!=h or b.block_hash_num_tokens!=(i+1)*page or
                not manager.block_pool.cached_block_hash_to_block.contain(h,b.block_id)):
                raise ValueError(("invalid physical page",i))
    trace("hybrid_hit",req.kv_transfer_params["transfer_id"],prior=prior,local=local,diverged=diverged,
          expected=req.num_prompt_tokens-1-local,page=page)
    if local==prior:return (*regular,False)
    return result

def check_allocation(params,blocks,groups,external,page,ids=None):
    if not (params.get("bw_tail_one") or params.get("bw_whole")) or not params.get("do_remote_prefill") or not external:return
    local=params["bw_actual_local"]
    if local%page or local+external!=params["bw_prompt"]-1:raise ValueError("mismatched incoming length")
    chain,state=groups
    if ids is None:ids=blocks.get_unhashed_block_ids_all_groups()
    if len(ids[chain])!=(external+page-1)//page:raise ValueError(("attention extent",external,len(ids[chain])))
    if any(len(ids[g])!=1 or ids[g][0]==0 for g in state):
        raise ValueError(("terminal state missing",list(map(len,ids))))
    emit("hybrid_alloc",params["transfer_id"],external=external,local=local,groups=list(map(len,ids)),page=page)

def install(page,groups,coverage=None):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    module=Path(inspect.getfile(KVCacheManager))
    files={"kv_cache_manager.py":"ef312a280a1746ca4adc8516d87a05b3c8b331a18015e20758513a33efc7421f",
           "kv_cache_coordinator.py":"9d0e9bc45269cab9b89cf62dfc50b507ccf3358a788fbedd24310dadc716bb27",
           "single_type_kv_cache_manager.py":"cef9121a4e20a0f6fdc179ed903ddc81f8f1b3ec18c2209dbadddb3419bcbcd1",
           "sched/scheduler.py":"2573c51b6349314fba0b3a8cf15c942bc1b55ed550cdaa0f77ca6102a8d840be"}
    for p,want in files.items():
        if sha256((module.parent/p).read_bytes()).hexdigest()!=want:raise ValueError(("unexpected vendor build",p))
    old=KVCacheManager.get_computed_blocks_for_connector
    if getattr(old,"bw_hybrid",False):raise RuntimeError("duplicate hybrid lookup hook")
    def guarded(m,r):
        result=lookup(m,r,old,page,groups)
        p=r.kv_transfer_params or {}
        if coverage and p.get("do_remote_prefill"):
            result=coverage.resident(m,r,result)
        if (coverage and p.get("do_remote_prefill") and result[1] and not coverage.contains(r,result[0],result[1])):
            emit("draft_prefix_reject",p.get("transfer_id"),local=result[1])
            return m.empty_kv_cache_blocks,0,0,False
        return result
    guarded.bw_hybrid=True
    KVCacheManager.get_computed_blocks_for_connector=guarded
    print("BW_HYBRID_LOOKUP",page,groups,flush=True)
