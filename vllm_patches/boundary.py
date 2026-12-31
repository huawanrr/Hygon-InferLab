from .first_input import proof
from .handoff import emit

def choose(params,n,page):
    if not params.get("bw_whole") or params.get("bw_tier") not in ("seed","save"):return 0
    return n//page*page

def cap(request,width,local=0,external=0):
    boundary=(request.kv_transfer_params or {}).get("bw_boundary",0)
    start=request.num_computed_tokens+local+external
    if start<boundary<start+width:return boundary-start
    return width

def pin(pool,req,params):
    k=params.get("bw_boundary",0)
    if not k or k==req.num_prompt_tokens:return None,()
    if k%pool.hash_block_size or k>req.num_prompt_tokens:raise ValueError("invalid checkpoint")
    group=list(range(4))
    h=req.block_hashes[k//pool.hash_block_size-1]
    blocks=pool.get_cached_block(h,group)
    if not blocks or len(blocks)!=4 or not all(
            not b.is_null and b.block_hash_num_tokens==k and b.block_hash==h+g.to_bytes(4,"big")
            and pool.cached_block_hash_to_block.contain(b.block_hash,b.block_id)
            for g,b in zip(group,blocks)):
        emit("boundary_miss",params["transfer_id"],n=k,side="P")
        return None,()
    entry=dict(n=k,states=[b.block_id for b in blocks],proof=proof(req.prompt_token_ids[:k]))
    pool.touch(blocks)
    return entry,blocks

def accept(req,params,checkpoint,page):
    params.pop("bw_boundary",None)
    params.pop("bw_inserted",None)
    n=params["bw_size"]
    k=choose(params,n,page)
    if checkpoint:
        ids=checkpoint.get("states") or []
        if (not k or k>=n or checkpoint["n"]!=k or len(ids)!=4 or len(set(ids))!=4
            or not all(type(v) is int and v>0 for v in ids) or checkpoint["proof"]!=proof(req.prompt_token_ids[:k])):
            raise ValueError("invalid bridge checkpoint")
        params["bw_boundary"]=k
    elif k and k==n:params["bw_boundary"]=k

def attach(pool,request,blocks,params,page):
    k=params.get("bw_boundary",0)
    if not k or k==params["bw_size"]:return
    if k%page or not params["bw_actual_local"]<=k<params["bw_size"]:raise ValueError("invalid state position")
    if pool.hash_block_size!=page or k//page>len(request.block_hashes):raise ValueError("invalid checkpoint hash granularity")
    i=k//page-1
    rows=blocks.blocks[:4]
    if len(rows)!=4 or any(len(row)<=i+1 for row in rows):raise ValueError("incomplete state allocation")
    states=[row[i] for row in rows]
    if all(not b.is_null for b in states):
        h=request.block_hashes[i]
        if not all(b.block_hash==h+g.to_bytes(4,"big") and b.block_hash_num_tokens==k and b.ref_cnt>0
                   and pool.cached_block_hash_to_block.contain(b.block_hash,b.block_id) for g,b in enumerate(states)):
            raise ValueError("not a valid resident boundary")
        return
    if not all(b.is_null for b in states) or pool.get_num_free_blocks()<8:
        params.pop("bw_boundary",None)
        emit("boundary_miss",params["transfer_id"],n=k,side="D")
        return
    fresh=pool.get_new_blocks(4)
    for row,b in zip(rows,fresh):row[i]=b
    params["bw_inserted"]=[b.block_id for b in fresh]
    emit("boundary_alloc",params["transfer_id"],n=k,local=params["bw_actual_local"],dest=params["bw_inserted"])

def reopen(manager,request,page):
    params=request.kv_transfer_params or {}
    ids=params.pop("bw_inserted",None)
    if not ids:return
    k=params["bw_boundary"]
    slot=k//page-1
    rid=request.request_id
    if not (0<k<request.num_computed_tokens==params["bw_size"] and k%page==0 and len(ids)==4):
        raise ValueError("invalid received checkpoint")
    groups=manager.coordinator.single_type_managers[:4]
    if len(groups)!=4:raise ValueError("unexpected state group count")
    for group,expected in zip(groups,ids):
        b=group.req_to_blocks[rid][slot]
        if (b.block_id!=expected or b.is_null or b.ref_cnt!=1 or b.block_hash is not None
                or group.num_cached_block[rid]!=slot+1):
            raise ValueError("stale checkpoint slot")
    for group in groups:group.num_cached_block[rid]=slot
    emit("boundary_reopen",params["transfer_id"],n=k,slot=slot)

def install(connector):
    from vllm.v1.core.sched.scheduler import Scheduler
    prior=Scheduler._update_waiting_for_remote_kv
    if hasattr(prior,"bw_reopen"):raise RuntimeError("duplicate checkpoint hook")
    def finish(s,request):
        rid=request.request_id
        success=s.connector is connector and rid not in s.failed_recving_kv_req_ids
        if success:reopen(s.kv_cache_manager,request,connector.physical)
        outcome=prior(s,request)
        if success and connector.coverage and rid in connector.pending_imports:
            n,tid,local=connector.pending_imports[rid]
            if n==request.num_computed_tokens:
                count=connector.coverage.record(request,s.kv_cache_manager.get_blocks(rid),n)
                emit("draft_prefix",tid,pages=count,n=n,local=local)
            else:connector.pending_imports.pop(rid,None)
        return outcome
    finish.bw_reopen=True
    Scheduler._update_waiting_for_remote_kv=finish

def snapshot(allocated,params,page):
    k=params.get("bw_boundary",0)
    if not k or k%page or k>params["bw_size"]:raise ValueError("invalid archive boundary")
    i=k//page-1
    rows=allocated.blocks
    if len(rows)!=6 or any(len(row)<=i for row in (*rows[:4],rows[5])):raise ValueError("incomplete checkpoint")
    selected=[[row[i]] for row in rows[:4]]+[[],rows[5][:i+1]]
    source=[b for group in selected for b in group]
    if any(b.is_null or b.block_id<=0 or b.ref_cnt<=0 for b in source) or len(set(b.block_id for b in source))!=len(source):
        raise ValueError("invalid archive pages")
    return [[b.block_id for b in group] for group in selected],k
