import time

from vllm.v1.request import RequestStatus
from vllm_patches.handoff import emit
from vllm_patches.boundary import reopen,cap
from vllm_patches.prefill_priority import terminal_width
from vllm_patches.load_failure import failed_requests,fence_pending
from .retention import evict_parked
from .reuse import eligible,lookup,witnessed_suffix
from .scheduler import AgentDecodeScheduler,AgentScheduler


class Managed:
    def schedule(self,*args,**kwargs):
        if self.connector and self.connector.holds:self.connector.holds.sweep()
        return super().schedule(*args,**kwargs)

    def reset_prefix_cache(self,*args,**kwargs):
        if self.connector and self.connector.holds:self.connector.holds.sweep(reset=True)
        return super().reset_prefix_cache(*args,**kwargs)


class StackPrefillScheduler(Managed,AgentScheduler):
    def _mamba_block_aligned_split(self,request,num_new_tokens,num_new_local_computed_tokens=0,num_external_computed_tokens=0):
        local=num_new_local_computed_tokens
        external=num_external_computed_tokens
        limit=cap(request,num_new_tokens,local,external)
        width=super()._mamba_block_aligned_split(request,limit,local,external)
        if self.connector.mtp:width=terminal_width(request,width,self.connector.physical,local,external)
        return width


class StackDecodeScheduler(Managed,AgentDecodeScheduler):
    def __init__(self,*args,**kwargs):
        self.scheduled_pages={}
        self.decode_clock={}
        super().__init__(*args,**kwargs)

    def _mamba_block_aligned_split(self,request,num_new_tokens,num_new_local_computed_tokens=0,num_external_computed_tokens=0):
        local=num_new_local_computed_tokens
        external=num_external_computed_tokens
        width=super()._mamba_block_aligned_split(request,num_new_tokens,local,external)
        if self.connector.mtp:width=terminal_width(request,width,self.connector.physical,local,external)
        return width

    def _get_local_prefix_cache_hit(self,request):
        manager=self.kv_cache_manager
        p=request.kv_transfer_params or {}
        c=self.connector
        empty=manager.empty_kv_cache_blocks,0,0,False
        if not c or not p.get("do_remote_prefill"):
            return (*manager.get_computed_blocks(request),False)
        if p.get("bw_wait_pd") and not c.resumed(request,not self.running):return empty
        if p.get("bw_check"):
            busy=bool(self.running or len(self.requests)>1)
            pressure=1-c.pool.get_num_free_blocks()/len(c.pool.blocks)
            tpot=c.ppd.latency.get()
            budget=c.ppd.guarded_budget(p["bw_limit"],busy,0,pressure,tpot)
            if not budget:
                c.redirect(request,"busy" if busy else "pressure" if pressure>=.85 else "decode_latency",0)
                return empty
            hit=(*manager.get_computed_blocks(request),False)
            if c.coverage:
                p["bw_probe"]=True
                try:hit=c.coverage.resident(manager,request,hit)
                finally:p.pop("bw_probe",None)
                if hit[1] and not c.coverage.contains(request,hit[0],hit[1]):hit=empty
            k=hit[1]
            if c.ppd.locally_serviceable(k,request.num_prompt_tokens,budget):
                p["bw_selected"]=("ppd",k,None,False)
                return hit
            saved=c.snapshot(request,budget)
            if saved:
                origin,n,empty_ring=saved
                p["bw_selected"]=("restore",n,origin,empty_ring)
                return empty
            c.redirect(request,p.pop("bw_miss_reason",None) or ("suffix_limit" if k else "no_resident_prefix"),k)
            return empty
        if not p.get("do_remote_prefill"):return (*manager.get_computed_blocks(request),False)
        if eligible(request,c.physical):
            hit=lookup(manager,request,c.physical,c.layout[0])
        else:hit=(*manager.get_computed_blocks(request),False)
        if c.coverage:
            hit=c.coverage.resident(manager,request,hit)
            hit=witnessed_suffix(manager,request,c.physical,c.coverage,hit)
            if hit[1] and not c.coverage.contains(request,hit[0],hit[1]):
                emit("draft_prefix_reject",p["transfer_id"],local=hit[1])
                return empty
        if p.get("bw_tier")=="save" and hit[1]>=p.get("bw_cut",0):return empty
        return hit

    def _update_waiting_for_remote_kv(self,request):
        c=self.connector
        rid=request.request_id
        success=rid not in self.failed_recving_kv_req_ids
        if success:reopen(self.kv_cache_manager,request,c.physical)
        else:
            p=request.kv_transfer_params or {}
            p.pop("bw_inserted",None)
            p.update(bw_skip=True,bw_whole=False,bw_join=False,do_remote_prefill=False)
        result=super()._update_waiting_for_remote_kv(request)
        if success and c.coverage and rid in c.pending_imports:
            n,tid,local=c.pending_imports[rid]
            if n==request.num_computed_tokens:
                count=c.coverage.record(request,self.kv_cache_manager.get_blocks(rid),n)
                emit("draft_prefix",tid,pages=count,n=n,local=local)
            else:c.pending_imports.pop(rid,None)
        return result

    def _handle_invalid_blocks(self,invalid_block_ids,num_scheduled_tokens):
        c=self.connector
        affected=failed_requests(c.loading,invalid_block_ids)
        c.failed_loads.update(affected)
        active={rid for rid in affected if rid in self.requests and self.requests[rid].status==RequestStatus.WAITING_FOR_REMOTE_KVS}
        if self.recompute_kv_load_failures:
            for rid in active:
                self.requests[rid].num_computed_tokens=0
                self.failed_recving_kv_req_ids.add(rid)
        emit("load_failure",[],affected=len(affected),active=len(active),recompute=self.recompute_kv_load_failures)
        return set() if self.recompute_kv_load_failures else active

    def _build_kv_connector_meta(self,connector,scheduler_output):
        now=time.monotonic()
        for rid,count in scheduler_output.num_scheduled_tokens.items():
            req=self.requests.get(rid)
            if req and req.num_computed_tokens>=req.num_prompt_tokens-1:
                last=self.decode_clock.get(rid)
                if last:connector.ppd.latency.add(now-last)
                self.decode_clock[rid]=now
        meta=super()._build_kv_connector_meta(connector,scheduler_output)
        if self.defer_block_free:
            for seq in tuple(self.scheduled_pages):
                if seq<=self.processed_step_seq:self.scheduled_pages.pop(seq)
            if scheduler_output.total_num_scheduled_tokens>0:
                self.scheduled_pages[self.sched_step_seq+1]=frozenset(b.block_id for rid in scheduler_output.num_scheduled_tokens
                    for row in self.kv_cache_manager.get_blocks(rid).blocks for b in row if not b.is_null)
            fence_pending(meta,connector.loading,self.scheduled_pages.values())
        return meta

    def _free_blocks(self,request):
        self.decode_clock.pop(request.request_id,None)
        super()._free_blocks(request)
        c=self.connector
        if c and c.catalog:evict_parked(c.pool,request,c.catalog,c.rank)
