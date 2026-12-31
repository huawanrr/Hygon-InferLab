import json
import os
import time
import torch
from .hetero import HeteroConnector,path
from .handoff import emit,announce,eligible,should_stay
from .first_input import proof
from .tier import Catalog,WorkerArchive
from .keep import ActiveSet
from .pages import retain_layout
from .publication import publish
from .load_failure import blocks_used,exclusive_destination

def group_views(config,views):
    buf=next(iter(views.values()))
    backing=buf.untyped_storage()
    stride={v.stride(0)*v.element_size() for v in views.values()}
    if len(stride)!=1:raise ValueError("expected shared HMA pool")
    step=stride.pop()
    result=[]
    for group in config.kv_cache_groups:
        ranges=[]
        for name in group.layer_names:
            v=views[name]
            if v.shape[0]!=config.num_blocks or v.untyped_storage().data_ptr()!=backing.data_ptr():raise ValueError("unrecognized HMA backing")
            start=v.data_ptr()-backing.data_ptr()
            extent=v.element_size()*(1+sum((n-1)*s for n,s in zip(v.shape[1:],v.stride()[1:])))
            if not 0<=start<start+extent<=step:raise ValueError(name)
            ranges.append((start,start+extent))
        first=min(a for a,b in ranges)
        length=max(b for a,b in ranges)-first
        result.append(torch.empty(0,dtype=torch.uint8,device=buf.device).set_(backing,first,(config.num_blocks,length),(step,1)))
    if len(result)!=6:raise ValueError("wrong HMA groups")
    return result

from .prefill_steps import PrefillSteps

class HeteroCacheConnector(PrefillSteps,HeteroConnector):
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        self.rank=vllm_config.parallel_config.data_parallel_rank
        self.storing=os.getenv("BW_STORE")=="1" and not self.producer
        if self.storing and vllm_config.parallel_config.tensor_parallel_size!=1:raise ValueError("heterogeneous archive requires TP1 per DP rank")
        self.keeping=os.getenv("BW_KEEP")=="1"
        self.archive=None
        self.catalog=None
        self.active=None
        self.frontier_watch=None
        self.deferred={}
        self.awaiting={}
        self.loading={}
        self.pending_imports={}
        self.coverage=None
        self.invalid=set()
        self.copying={}
        self.map_probes=[]
        self.exclusive=set()
        self.failed_loads=set()
        self.retain_layout=retain_layout(kv_cache_config,self.physical)
        self.hybrid_reuse=not self.producer and os.getenv("BW_FIRST")=="1" and os.getenv("BW_HET_PROFILE") in ("core","balance","mtp")
        if self.mtp:
            from .mtp_pages import geometry
            geometry(self.retain_layout)

    @property
    def supports_divergent_local_hybrid_hits(self):
        return getattr(self,"hybrid_reuse",False)

    def bind_gpu_block_pool(self,gpu_block_pool):
        super().bind_gpu_block_pool(gpu_block_pool)
        self.pool=gpu_block_pool
        if not self.producer:
            from .load_failure import install
            install(self)
            self.catalog=Catalog(gpu_block_pool,self.physical,[self.rank],transactional=True,mtp=self.mtp)
        terminal=self.mtp and os.getenv("BW_PREFILL_ALIGN")=="1"
        if terminal or (self.producer and os.getenv("BW_HET_PROFILE") in ("core","balance","mtp") and os.getenv("BW_QOS")=="1"):
            from .prefill_priority import install as install_priority
            install_priority(self,terminal)
        if self.hybrid_reuse:
            from .tail_reuse import install as install_lookup
            if self.physical!=gpu_block_pool.hash_block_size:raise ValueError("first-token bridge requires physical hashes")
            if self.mtp:
                from .mtp_pages import Coverage
                self.coverage=Coverage(self.physical)
            install_lookup(self.physical,self.retain_layout[:2],self.coverage)
            from .boundary import install as install_boundary
            install_boundary(self)
        if self.keeping and self.producer and os.getenv("BW_FRONTIER_TRACK")=="1":
            if os.getenv("BW_FRONTIER_COST")!="1":raise ValueError("producer frontiers disabled")
            from .frontier_watch import install as install_watch
            self.frontier_watch=install_watch(gpu_block_pool)
        if self.keeping:
            self.active=ActiveSet(gpu_block_pool,self.physical,"P" if self.producer else "D",float(os.getenv("BW_TTL","90")),layout=self.retain_layout)
        print("BW_HET_POOL",self.producer,self.rank,self.physical,gpu_block_pool.hash_block_size,flush=True)

    def register_kv_caches(self,kv_caches):
        super().register_kv_caches(kv_caches)
        if self.receiver is not None:self.receiver.failure=self.failed_copy
        if not self.producer and os.getenv("BW_LAYER_CHECK")=="1":
            from .layer_audit import install
            install(self.root,self.rank)
        if self.storing:
            if self.rank!=self.cache.rank:raise ValueError(("bad DP rank",self.rank,self.cache.rank))
            self.archive=WorkerArchive(self.rank,group_views(self._kv_cache_config,kv_caches),single_writer=True)

    def on_new_request(self,request):
        p=request.kv_transfer_params or {}
        if self.catalog and not self.producer and p.get("bw_cancel_saved") and not p.get("do_remote_prefill"):
            sid,origin,tid=p["bw_cancel_saved"]
            self.catalog.cancel(sid,origin,tid)
        if not self.producer and p.get("bw_eplb_map") and not p.get("do_remote_prefill") and os.getenv("BW_EPLB")=="1":
            path(self.root,p["bw_eplb_map"])
            self.map_probes.append(p["bw_eplb_map"])
        if self.producer or not p.get("do_remote_prefill") or p.get("bw_skip"):
            return super().on_new_request(request)
        tid=p["transfer_id"]
        path(self.root,tid)
        n=request.num_prompt_tokens
        cut=((n-1)//self.physical)*self.physical
        if self.active and p.get("bw_active") and (p.get("bw_tier")=="restore" or p.get("bw_direct_first")):
            self.active.expire(time.monotonic())
            entry=self.active.sessions.get(p["bw_sid"])
            keep=False
            if entry:
                deadline,n0,slots=entry
                unit=self.active.pool.hash_block_size
                keep=(n0<=n and n0//unit<=len(request.block_hashes) and request.block_hashes[n0//unit-1]==slots[-1][1][:-4]
                      and all(self.active.valid(k) for k in slots))
                if keep and not p.get("bw_direct_first"):p["bw_tier"]="resident"
            emit("tier_active",tid,held=keep,dp_rank=self.rank,cut=cut)
        if self.catalog:self.catalog.prepare(request,p)
        if p.get("bw_direct_first"):
            k=p.get("bw_candidate",0)
            emit("wake_plan",tid,route="first",local=None,prefix=k,n=n-1,delta=n-1-k,
                estimated=p.get("bw_estimated_delta"),limit=p["bw_wake_limit"],rank=self.rank,direct=True)
        if not p.get("bw_probe"):return super().on_new_request(request)
        self.register_prompt(request)
        p["bw_cut"]=cut
        p["bw_key"]=proof(request.prompt_token_ids[:cut])
        emit("D_probe" if p.get("bw_wake_limit") else "D_in",tid,n=n,cut=cut,dp_rank=self.rank)

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        p=request.kv_transfer_params or {}
        if p.get("bw_redirect"):return None,False
        if self.active and p.get("bw_active"):self.active.status(request,p,num_computed_tokens)
        count,async_load=super().get_num_new_matched_tokens(request,num_computed_tokens)
        if self.producer or not p.get("do_remote_prefill"):return count,async_load
        p["bw_local"]=num_computed_tokens
        if p.get("bw_probe") and p.get("bw_wake_limit"):
            from .wake import choose,ordinary_limit
            tid=p["transfer_id"]
            n=request.num_prompt_tokens
            route,prefix=choose(p,n,num_computed_tokens)
            if p.get("bw_resolved")!=(route,prefix):
                emit("wake_plan",tid,route=route,local=num_computed_tokens,prefix=prefix,n=n,
                    delta=n-prefix,limit=p["bw_wake_limit"] if p.get("bw_tier") else ordinary_limit(p),rank=self.rank)
                p["bw_resolved"]=(route,prefix)
            if route=="first":
                p["bw_redirect"]=True
                if self.catalog:self.catalog.cleanup(p)
                announce(tid,num_computed_tokens,n,0,retry=True)
                return None,False
            if not p.get("bw_admitted"):
                p["bw_admitted"]=True
                emit("D_in",tid,n=n,cut=p["bw_cut"],dp_rank=self.rank)
            if route=="store":return prefix,True
            p.pop("bw_origin",None)
            if self.catalog:self.catalog.cleanup(p)
            return 0,False
        if p.get("bw_origin"):
            if p.get("bw_once") and not num_computed_tokens and 0<p["bw_restore_size"]<=count:
                return p["bw_restore_size"],True
            if num_computed_tokens or count!=p["bw_restore_size"]:p.pop("bw_origin")
        if p.get("bw_probe"):
            limit=p.get("bw_limit")
            if (eligible(num_computed_tokens,request.num_prompt_tokens) if limit is None else
                should_stay(num_computed_tokens,request.num_prompt_tokens,limit)):
                return 0,False
        return count,async_load

    def update_state_after_alloc(self,request,blocks,num_external_tokens):
        p=request.kv_transfer_params or {}
        if self.producer or not p.get("do_remote_prefill"):
            return super().update_state_after_alloc(request,blocks,num_external_tokens)
        if self.hybrid_reuse and p.get("bw_whole"):
            from .tail_reuse import check_allocation
            check_allocation(p,blocks,self.retain_layout[:2],num_external_tokens,self.physical,
                self.destination(blocks,p,num_external_tokens) if self.mtp and num_external_tokens else None)
            if num_external_tokens and p.get("bw_boundary"):
                from .boundary import attach
                attach(self.pool,request,blocks,p,self.physical)
        dest=self.destination(blocks,p,num_external_tokens)
        if num_external_tokens:
            if exclusive_destination(blocks,dest,self.loading.values()):self.exclusive.add(request.request_id)
            self.loading[request.request_id]=blocks_used(dest)
        if self.mtp:
            from .mtp_pages import prefix
            rid=request.request_id
            self.pending_imports.pop(rid,None)
            n=prefix(request,blocks,p,num_external_tokens,self.physical,self.pool,self.coverage)
            if n:self.pending_imports[rid]=(n,p["transfer_id"],n-num_external_tokens)
        tid=p["transfer_id"]
        use_store=False
        if self.catalog and p.get("bw_tier"):
            use_store=self.catalog.allocate(request,p,dest,num_external_tokens,blocks)
        if not p.pop("bw_probe",False):
            if use_store:raise ValueError("unexpected non-probe restoration")
            return super().update_state_after_alloc(request,blocks,num_external_tokens)
        emit("D_alloc",tid,external=num_external_tokens,n=request.num_prompt_tokens,dp_rank=self.rank)
        p["do_remote_prefill"]=False
        if num_external_tokens and not use_store:
            self.deferred[request.request_id]=(tid,dest,num_external_tokens,p["bw_cut"],p["bw_key"],time.monotonic()+110)
        announce(tid,p["bw_local"],request.num_prompt_tokens,num_external_tokens,use_store)

    def request_finished_all_groups(self,request,block_ids):
        p=request.kv_transfer_params or {}
        self.pending_imports.pop(request.request_id,None)
        if self.catalog:
            p.pop("bw_normal_finish",None)
            if request.status.name in ("FINISHED_LENGTH_CAPPED","FINISHED_STOPPED"):p["bw_normal_finish"]=True
            self.catalog.finish_request(request.request_id,p)
        if self.active and p.get("bw_active") and request.status.name in ("FINISHED_LENGTH_CAPPED","FINISHED_STOPPED"):
            self.active.observe(request,p)
        result=super().request_finished_all_groups(request,block_ids)
        if (result[0] and self.producer and self.active and p.get("bw_active") and
            (p.get("bw_once") or p.get("bw_whole")) and p.get("bw_tier")=="save"):
            try:
                entry=self.active.sessions.get(p["bw_sid"])
                if entry:
                    from pathlib import Path
                    out=Path(os.environ["BW_FEEDBACK"])/("pkeep-"+p["transfer_id"])
                    hint=dict(n=entry[1],sid=p["bw_sid"],at=time.monotonic())
                    if os.getenv("BW_FRONTIER_COST")=="1":
                        end=entry[1]+int(self.mtp)
                        tokens=request.prompt_token_ids
                        sig=proof(tokens[:end]) if len(tokens)>=end else None
                        hint.update(unit=self.physical,end=end,sig=sig)
                    if self.frontier_watch is None:publish(out,hint)
                    else:self.frontier_watch.offer(p["transfer_id"],out,entry,hint)
            except (OSError,KeyError,TypeError,ValueError,OverflowError) as error:
                emit("pkeep_skip",p["transfer_id"],reason=type(error).__name__)
        if p.get("bw_redirect"):
            from pathlib import Path
            tid=p["transfer_id"]
            address=Path(os.environ["BW_FEEDBACK"])/tid
            emit("probe_closed",tid,computed=request.num_computed_tokens,rank=self.rank)
            if address.exists():publish(Path(str(address)+".closed"),request.num_computed_tokens)
        return result

    def build_connector_meta(self,scheduler_output):
        joins={}
        if not self.producer and os.getenv("BW_FIRST_GRAPH")=="1" and self.pending_prompts:
            from .first_graph import candidate
            for rid,count in scheduler_output.num_scheduled_tokens.items():
                if rid in self.pending_prompts and (row:=candidate(self.pending_prompts[rid],count)):
                    joins[rid]=row
        imported={}
        direct={}
        if self.mtp and not self.producer:
            for rid in scheduler_output.num_scheduled_tokens:
                if rid not in self.pending_imports or rid in self.loading:continue
                record=self.pending_imports.pop(rid)
                request=self.pending_prompts.get(rid)
                if request is not None and request.num_computed_tokens==record[0] and rid not in self.failed_loads:
                    imported[rid]=record
                    if os.getenv("BW_MTP_JOIN")=="1":
                        from .mtp_join import receive
                        token=receive(scheduler_output,rid,request,record)
                        if token is not None:direct[rid]=token
        m=super().build_connector_meta(scheduler_output)
        if joins:m.bw_joins=joins
        if imported:m.bw_imported=imported
        if direct:m.bw_decode_inputs=direct
        if self.catalog:
            m.bw_tier_actions=self.catalog.actions
            self.catalog.actions={}
            m.bw_retire=self.catalog.retire
            self.catalog.retire=[]
        if self.map_probes:
            m.bw_map_probes=self.map_probes
            self.map_probes=[]
        m.bw_private=self.exclusive
        self.exclusive=set()
        m.deferred=self.deferred
        self.deferred={}
        return m

    def start_load_kv(self,forward_context,**kwargs):
        meta=self._get_connector_metadata()
        for tid in getattr(meta,"bw_map_probes",()):
            from .expert_map import sample
            sample(tid,self.rank)
        self.private.update(meta.bw_private)
        if self.mtp and not self.producer and meta.pulls:
            from .draft_gate import admission
            admission.begin(meta.pulls)
        if self.archive:self.archive.start(meta)
        super().start_load_kv(forward_context,**kwargs)
        self.awaiting.update(meta.deferred)

    def transfer(self,rid,tid,blocks,count,expected=None):
        if self.receiver is not None:self.copying[rid]=(tid,blocks)
        try:super().transfer(rid,tid,blocks,count,expected)
        except Exception:
            self.copying.pop(rid,None)
            raise

    def failed_copy(self,rid,exc):
        tid,dest=self.copying.pop(rid)
        self.fail(rid,tid,dest,type(exc).__name__)
        emit("transfer_error",tid,rank=self.rank,detail=str(exc)[:200])

    def build_connector_worker_meta(self):
        if self.archive and self.archive.copies:return self.archive.copies.take()
        return None

    def has_pending_push_work(self):
        return super().has_pending_push_work() or bool(self.catalog and self.catalog.detached)

    def update_connector_output(self,connector_output):
        if self.catalog:
            self.catalog.update(connector_output.finished_recving or (),self.failed_loads,
                getattr(connector_output,"kv_connector_worker_meta",None))
        for rid in connector_output.finished_recving or ():
            self.loading.pop(rid,None)
            if rid in self.failed_loads:self.pending_imports.pop(rid,None)
            self.failed_loads.discard(rid)
        return super().update_connector_output(connector_output)

    def shutdown(self):
        try:
            if self.receiver is not None:
                receiver,self.receiver=self.receiver,None
                receiver.close()
        finally:
            try:
                if self.archive is not None:
                    archive,self.archive=self.archive,None
                    archive.close()
            finally:
                prior=getattr(super(),"shutdown",None)
                if prior:prior()

    def get_block_ids_with_load_errors(self):
        bad=self.invalid
        self.invalid=set()
        return bad

    def fail(self,rid,tid,dest,why):
        from .draft_gate import admission
        admission.retire((rid,))
        self.invalid.update(blocks_used(dest))
        self.received.add(rid)
        if self.archive:self.archive.waiting.pop(rid,None)
        emit("load_invalid",tid,rank=self.rank,reason=why)

    def get_finished(self,finished_req_ids):
        for rid,(tid,dest,count,n,h,deadline) in list(self.awaiting.items()):
            entry=path(self.root,tid)
            cancel=entry.with_suffix(".cancel")
            if time.monotonic()>=deadline or cancel.exists():
                self.fail(rid,tid,dest,"cancel" if cancel.exists() else "timeout")
                cancel.unlink(missing_ok=True)
            elif not entry.exists():continue
            else:
                try:self.transfer(rid,tid,dest,count,(n,h))
                except BlockingIOError:continue
                except (OSError,ValueError,RuntimeError,KeyError) as exc:
                    self.fail(rid,tid,dest,type(exc).__name__)
            self.awaiting.pop(rid)
        sent,received=super().get_finished(finished_req_ids)
        for rid in received or ():self.copying.pop(rid,None)
        if self.archive:
            received=self.archive.finish(received)
            self.private.difference_update(received or ())
            self.invalid.update(self.archive.failures)
            self.archive.failures.clear()
        if self.mtp and not self.producer and finished_req_ids:
            from .draft_gate import admission
            admission.retire(finished_req_ids)
        return sent,received
