from vllm_patches.handoff import emit


def eligible(req,page):
    p=req.kv_transfer_params or {}
    n=req.num_prompt_tokens-1
    return bool(n>page and req.num_tokens==n+1 and not req.num_computed_tokens
                and p.get("bw_whole") and p.get("bw_join") and p.get("transfer_id")
                and p.get("do_remote_prefill") and not p.get("do_remote_decode")
                and p.get("bw_size")==p.get("bw_cut")==n and p.get("bw_prompt")==n+1
                and not p.get("bw_skip") and not p.get("bw_probe"))


def valid_chain(manager,req,blocks,group,local,page):
    chain=blocks.blocks[group]
    if len(chain)*page!=local or len(req.block_hashes)<len(chain):return False
    cached=manager.block_pool.cached_block_hash_to_block
    for i,b in enumerate(chain):
        expected=req.block_hashes[i]+group.to_bytes(4,"big")
        if (b.is_null or b.block_hash!=expected or b.block_hash_num_tokens!=(i+1)*page
                or not cached.contain(expected,b.block_id)):
            return False
    return True


def lookup(manager,req,page,group,trace=emit):
    tid=req.kv_transfer_params["transfer_id"]
    target=req.num_prompt_tokens-1
    if (manager.block_pool.hash_block_size!=page or manager.coordinator.full_attention_group_id!=group):
        raise ValueError("Unexpected decode cache geometry")
    blocks,local,boundary,diverged=manager.get_computed_blocks_for_connector(req)
    observed=local
    if not 0<=local<=target or local%page or not valid_chain(manager,req,blocks,group,local,page):
        trace("agent_invalid_page",tid,observed=observed)
        return manager.empty_kv_cache_blocks,0,0,False
    if diverged and local==target:
        common=manager.get_computed_blocks(req)
        if common[1]>=target-page:
            blocks,local,boundary=common
            diverged=False
        else:
            local=target-page
            blocks=manager.truncate_computed_blocks(blocks,local)
            boundary=0
    trace("hybrid_hit",tid,observed=observed,local=local,external=target-local,
          diverged=diverged,page=page)
    return blocks,local,boundary,diverged


def witnessed_suffix(manager,request,page,coverage,hit,trace=emit):
    from copy import copy
    from vllm_patches.mtp_pages import recognized
    p=request.kv_transfer_params or {}
    if not eligible(request,page) or not manager.prefix_cache_lookup_enabled(request):return hit
    target=request.num_prompt_tokens-1
    if target-1<hit[1]+page:return hit
    c=copy(manager.coordinator)
    if c.full_attention_group_id!=5 or not recognized(c) or manager.block_pool.hash_block_size!=page:return hit
    c.attention_groups=[g._replace(use_eagle=False) if g.use_eagle else g for g in c.attention_groups]
    rows,sizes=c.find_longest_cache_hit_per_group(request.block_hashes,target-1)
    if len(rows)!=6 or len(sizes)!=6:return hit
    local=sizes[5]
    if not hit[1]<local<target or local%page:return hit
    blocks=manager.create_kv_cache_blocks(([],[],[],[],[],rows[5]))
    if not valid_chain(manager,request,blocks,5,local,page) or not coverage.contains(request,blocks,local):return hit
    trace("witnessed_reuse",p["transfer_id"],previous=hit[1],local=local,external=target-local)
    return blocks,local,0,True


def verify_dest(p,ids,external,page,layout,trace=emit):
    attention,states,raw=layout
    local=p["bw_actual_local"]
    if not (0<external and local>=0 and local%page==0 and local+external==p["bw_cut"]==p["bw_prompt"]-1):
        raise ValueError("Unaccounted transfer extent")
    if len(ids[attention])!=(external+page-1)//page or any(len(ids[g])!=1 for g in (*states,*raw)):
        raise ValueError("Expected suffix pages, terminal states and scratch ring")
    flat=[i for row in ids for i in row]
    if min(flat)<=0 or len(flat)!=len(set(flat)):
        raise ValueError("Invalid or overlapping destination pages")
    trace("hybrid_alloc",p["transfer_id"],local=local,external=external,groups=list(map(len,ids)),page=page)

