import inspect
from hashlib import sha256
from pathlib import Path
from .handoff import emit

def blocks_used(groups):
    return frozenset(b for row in groups for b in row if b>0)

def exclusive_destination(blocks,dest,others):
    pages=[b for group in blocks.blocks for b in group if not b.is_null and b.block_hash is None]
    ids=blocks_used(dest)
    if not ids or len(ids)!=len(pages) or len(ids)!=sum(map(len,dest)):return False
    return all(b.block_id in ids and b.ref_cnt==1 for b in pages) and all(ids.isdisjoint(prior) for prior in others)

def failed_requests(loading,invalid):
    affected={rid for rid,ids in loading.items() if not ids.isdisjoint(invalid)}
    known=set().union(*(loading[rid] for rid in affected))
    if not invalid or not invalid<=known:raise ValueError("unowned HMA load failure")
    return affected

def fence_pending(meta,loading,unretired):
    if not meta.bw_private:return
    changed={rid for rid in meta.bw_private if rid not in loading or
             any(not pages.isdisjoint(loading[rid]) for pages in unretired)}
    meta.bw_private.difference_update(changed)
    if changed:emit("stream_guard",[],count=len(changed))

def install(connector):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus
    signature=sha256(Path(inspect.getfile(Scheduler)).read_bytes()).hexdigest()
    if signature!="2573c51b6349314fba0b3a8cf15c942bc1b55ed550cdaa0f77ca6102a8d840be":raise ValueError("unexpected HMA scheduler")
    prior=Scheduler._handle_invalid_blocks
    build=Scheduler._build_kv_connector_meta
    epochs={}
    def guarded(s,connector,scheduler_output):
        meta=build(s,connector,scheduler_output)
        if connector is not owner or not s.defer_block_free:return meta
        for seq in tuple(epochs):
            if seq<=s.processed_step_seq:epochs.pop(seq)
        if scheduler_output.total_num_scheduled_tokens>0:
            epochs[s.sched_step_seq+1]=frozenset(b.block_id for rid in scheduler_output.num_scheduled_tokens
                for row in s.kv_cache_manager.get_blocks(rid).blocks for b in row if not b.is_null)
        fence_pending(meta,owner.loading,epochs.values())
        return meta
    owner=connector
    Scheduler._build_kv_connector_meta=guarded
    def handle(s,invalid_block_ids,num_scheduled_tokens):
        if s.connector is not connector:return prior(s,invalid_block_ids,num_scheduled_tokens)
        affected=failed_requests(connector.loading,invalid_block_ids)
        connector.failed_loads.update(affected)
        active={rid for rid in affected if rid in s.requests and s.requests[rid].status==RequestStatus.WAITING_FOR_REMOTE_KVS}
        if s.recompute_kv_load_failures:
            for rid in active:
                s.requests[rid].num_computed_tokens=0
                s.failed_recving_kv_req_ids.add(rid)
        emit("load_failure",[],affected=len(affected),active=len(active),recompute=s.recompute_kv_load_failures)
        return set() if s.recompute_kv_load_failures else active
    Scheduler._handle_invalid_blocks=handle
    print("BW_HMA_ERRORS",signature,flush=True)
