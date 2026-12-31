import os
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import MooncakeConnector

from .handoff import aligned,target,truncate,emit,track_batches
import math

def matched_tp():
    width=int(os.getenv("BW_MATCHED_TP","4"))
    if width not in (2,4):
        raise ValueError("Expected TP2 or TP4")
    return width

from .prefill_steps import PrefillSteps

class BWConnector(PrefillSteps,MooncakeConnector):
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        self.notifications=set()
        self.sender=None
        self.active=None
        self.catalog=None
        self.archive=None
        self.side="P" if vllm_config.kv_transfer_config.is_kv_producer else "D"
        self.physical=math.lcm(*(g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups))
        self.retain_layout=(5,(0,1,2,3))
        if os.getenv("BW_PAGE"):
            from .pages import validate_layout
            if self.physical!=int(os.environ["BW_PAGE"]) or os.getenv("BW_STORE")=="1":
                raise ValueError("experimental pages require matching physical pages without the store")
            self.retain_layout=validate_layout(kv_cache_config,self.physical)
            print("BW_PACKED_LAYOUT",self.side,self.physical,self.retain_layout,flush=True)
        self.alignment=int(os.getenv("BW_UNIT","0")) or self.physical
        if self.physical%self.alignment or self.alignment<4 or self.alignment%4:
            raise ValueError((self.alignment,self.physical))
        if self.alignment!=self.physical and vllm_config.cache_config.prefix_match_unit!=self.alignment:
            raise ValueError("handoff and hash boundary must agree")
        self.hybrid_reuse=self.side=="D" and os.getenv("BW_HYBRID_REUSE")=="1"
        if self.side=="D" and self.connector_scheduler and os.getenv("BW_D_CADENCE")=="1":
            if not self.trace_d or os.getenv("BW_STORE")=="1":raise ValueError("cadence requires TP4 D timing without store")
            from .cadence import install
            install(self)
        if self.hybrid_reuse and self.connector_scheduler:
            from .tail_reuse import install
            if self.physical!=self.alignment or os.getenv("BW_STORE")=="1" or not self.connector_scheduler._has_mamba:
                raise ValueError("hybrid lookup requires block-aligned Qwen4 without Store")
            install(self.physical,self.retain_layout)
        if self.connector_scheduler:
            print("BW_ALIGNMENT",self.alignment,self.connector_scheduler._has_mamba,"physical",self.physical,flush=True)

    @property
    def supports_divergent_local_hybrid_hits(self):
        return getattr(self,"hybrid_reuse",False)

    def bind_gpu_block_pool(self,gpu_block_pool):
        super().bind_gpu_block_pool(gpu_block_pool)
        if self.hybrid_reuse and gpu_block_pool.hash_block_size!=self.physical:
            raise ValueError("hybrid lookup needs matching block hashes")
        if os.getenv("BW_STORE")=="1" and self.side=="D":
            from .tier import Catalog
            self.catalog=Catalog(gpu_block_pool,self.physical,matched_tp())
        if os.getenv("BW_KEEP")=="1":
            from .keep import ActiveSet
            self.active=ActiveSet(gpu_block_pool,self.physical,self.side,float(os.getenv("BW_TTL","90")),layout=self.retain_layout)
            print("BW_GUARD",self.side,self.physical,gpu_block_pool.hash_block_size,flush=True)

    def build_connector_meta(self,scheduler_output):
        meta=super().build_connector_meta(scheduler_output)
        if self.catalog:
            meta.bw_tier_actions=self.catalog.actions
            self.catalog.actions={}
            meta.bw_retire=self.catalog.retire
            self.catalog.retire=[]
        return meta

    def start_load_kv(self,forward_context,**kwargs):
        if self.sender:self.sender.ready(self._connector_metadata.reqs_to_send)
        if self.archive:self.archive.start(self._connector_metadata)
        for pulls in self._connector_metadata.reqs_to_recv.values():
            for rid,meta in pulls.items():
                if not any(meta.local_block_ids):
                    self.notifications.add(rid)
        return super().start_load_kv(forward_context,**kwargs)

    def get_finished(self,finished_req_ids):
        sent,received=super().get_finished(finished_req_ids)
        if self.sender:self.sender.released(sent)
        if received and self.notifications:
            empty=received & self.notifications
            self.notifications.difference_update(empty)
            received=received-empty
        if self.archive:received=self.archive.finish(received)
        return sent,received or None

    def on_new_request(self,request):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        if tid:
            emit("P_in" if params.get("do_remote_decode") else "D_in",tid,n=request.num_prompt_tokens,aligned=aligned(params))
        if params.get("bw_whole") and params.get("do_remote_decode"):
            params["_p_side_truncated"]=True
        if aligned(params) and params.get("do_remote_decode") and request.num_prompt_tokens>1 and not params.get("_p_side_truncated"):
            truncate(request,target(request.num_prompt_tokens,self.alignment))
        if self.catalog:self.catalog.prepare(request,params)
        super().on_new_request(request)

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        params=request.kv_transfer_params or {}
        if params.get("transfer_id"):
            emit("P_hit" if params.get("do_remote_decode") else "D_hit",params["transfer_id"],local=num_computed_tokens,n=request.num_prompt_tokens)
        if self.active:self.active.status(request,params,num_computed_tokens)
        if params.get("do_remote_prefill") and params.get("bw_tail_one"):
            if not self.hybrid_reuse or aligned(params) or any(params.get(k) for k in ("bw_probe","bw_tier","bw_whole","bw_skip")):
                raise ValueError("incompatible hybrid handoff")
            params.update(bw_actual_local=num_computed_tokens,bw_prompt=request.num_prompt_tokens)
            count=request.num_prompt_tokens-1-num_computed_tokens
            return max(0,count),count>0
        if params.get("do_remote_prefill") and params.get("bw_skip"):
            return 0,False
        if params.get("do_remote_prefill") and params.get("bw_whole"):
            if params["bw_size"]+1!=request.num_prompt_tokens or request.prompt_token_ids[-1]!=params["bw_first"]:
                raise ValueError("Invalid first-token continuation")
            count=params["bw_size"]-num_computed_tokens
            return max(0,count),count>0
        if self.catalog and params.get("bw_origin") and params.get("do_remote_prefill"):
            if not num_computed_tokens:
                params["bw_local"]=0
                return params["bw_restore_size"],True
            params.pop("bw_origin")
        if params.get("do_remote_prefill") and params.get("bw_probe"):
            from .handoff import eligible,should_stay
            params["bw_local"]=num_computed_tokens
            limit=params.get("bw_limit")
            if (eligible(num_computed_tokens,request.num_prompt_tokens) if limit is None else
                    should_stay(num_computed_tokens,request.num_prompt_tokens,limit)):
                return 0,False
        if params.get("do_remote_prefill") and aligned(params):
            if request.num_prompt_tokens<=self.alignment:
                return 0,False
            count=target(request.num_prompt_tokens,self.alignment)-num_computed_tokens
            return max(0,count),count>0
        return super().get_num_new_matched_tokens(request,num_computed_tokens)

    def update_state_after_alloc(self,request,blocks,num_external_tokens):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        if tid:
            emit("P_alloc" if params.get("do_remote_decode") else "D_alloc",tid,external=num_external_tokens,n=request.num_prompt_tokens,
                 live=[sum(not b.is_null and b.block_hash is not None for b in group) for group in blocks.blocks],
                 fresh=list(map(len,blocks.get_unhashed_block_ids_all_groups())))
        if self.hybrid_reuse and params.get("bw_tail_one"):
            from .tail_reuse import check_allocation
            check_allocation(params,blocks,self.retain_layout,num_external_tokens,self.physical)
        if params.get("do_remote_prefill") and params.pop("bw_probe",False):
            from .handoff import announce
            use_store=False
            if self.catalog and params.get("bw_tier"):
                use_store=self.catalog.allocate(request,params,blocks.get_unhashed_block_ids_all_groups(),num_external_tokens)
            announce(tid,params.get("bw_local",0),request.num_prompt_tokens,num_external_tokens,use_store)
            if not num_external_tokens or use_store:
                params["do_remote_prefill"]=False
        return super().update_state_after_alloc(request,blocks,num_external_tokens)

    def request_finished_all_groups(self,request,block_ids):
        params=request.kv_transfer_params or {}
        if params.get("transfer_id"):
            emit("P_out" if params.get("do_remote_decode") else "D_out",params["transfer_id"],computed=request.num_computed_tokens)
        if self.active:self.active.observe(request,params)
        return super().request_finished_all_groups(request,block_ids)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        if vllm_config.parallel_config.tensor_parallel_size != matched_tp():
            raise ValueError("BWConnector requires matched TP2 or TP4")
        return "BLNHC"

    def register_kv_caches(self, kv_caches):
        w = self.connector_worker
        cfg = w.kv_cache_config
        tensors = cfg.kv_cache_tensors
        strides = {t.block_stride for t in tensors}
        if len(strides) != 1 or w.tp_size != matched_tp():
            raise ValueError(f"unsupported strides or ranks: {strides}")
        stride = strides.pop()
        buf = next(iter(kv_caches.values()))
        storage = buf.untyped_storage()
        if any(x.untyped_storage().data_ptr() != storage.data_ptr() for x in kv_caches.values()):
            raise ValueError("expected shared block backing")
        if stride*cfg.num_blocks > storage.nbytes():
            raise ValueError("invalid block stride")
        views = {}
        sizes = {}
        for group_index,group in enumerate(cfg.kv_cache_groups):
            names = set(group.layer_names)
            if not names.issubset(kv_caches):
                raise ValueError(f"missing cache layers {names-set(kv_caches)}")
            ranges = []
            for t in tensors:
                for i,name in enumerate(t.layers):
                    if name not in names:
                        continue
                    start = t.offset + i*t.layer_stride
                    stop = start + w._layer_specs[name].page_size_bytes
                    if not 0 <= start < stop <= stride:
                        raise ValueError(f"invalid page extent {name} {start} {stop} {stride}")
                    ranges.append((start,stop,name))
            if len(ranges) != len(names):
                raise ValueError("missing page mapping")
            start,_,name = min(ranges)
            length = max(r[1] for r in ranges)-start
            views[name] = torch.empty(0,device=buf.device,dtype=torch.uint8).set_(
                storage,start,(cfg.num_blocks,length),(stride,1))
            sizes[name] = length
            if w.tp_rank==0:
                print("BW_LAYOUT",group_index,group.kv_cache_spec.block_size,[(k,type(w._layer_specs[k]).__name__,getattr(w._layer_specs[k],"shapes",None),x,y) for x,y,k in ranges],flush=True)
            print("BW_GROUP",group_index,type(group.kv_cache_spec).__name__,len(names),start,length,stride,flush=True)
        w._physical_blocks_per_logical_kv_block = 1
        if os.getenv("BW_STORE")=="1" and self.side=="D":
            from .tier import WorkerArchive
            if len(views)!=6:raise ValueError("unrecognized cache groups")
            self.archive=WorkerArchive(w.tp_rank,list(views.values()))
        super().register_kv_caches(views)
        w.kv_block_len_per_layer[:] = [sizes[n] for n in w.registered_layer_names]
        ipc = None
        if os.getenv("BW_IPC_DIR"):
            from .local_ipc import LocalIPC
            ipc = LocalIPC(os.environ["BW_IPC_DIR"],w.tp_rank,storage,f"{w.hostname}:{w.rpc_port}",w.is_kv_consumer)
        if os.getenv("BW_BOUNDARY")=="1" and w.tp_rank==0:
            from .boundary import install
            install(self.side)
        if os.getenv("BW_PLE_TRACE") and w.tp_rank==0:
            from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
            original=Qwen4ExpModelState._prepare_ngram_context
            seen=set()
            def observe(state,input_batch,req_states):
                context=original(state,input_batch,req_states)
                for i,rid in enumerate(input_batch.req_ids):
                    if "bwdiag" in rid and rid not in seen:
                        seen.add(rid)
                        row=int(input_batch.idx_mapping_np[i])
                        end=int(req_states.num_computed_tokens.gpu[row].item())
                        expected=req_states.all_token_ids.gpu[row,max(0,end-2):end].tolist()
                        emit("ngram",rid,offset=end,observed=context[i].tolist(),expected=expected)
                return context
            Qwen4ExpModelState._prepare_ngram_context=observe
        self.sender=ipc if not w.is_kv_consumer else None
        track_batches(w,self.sender)
        send = w._send_blocks
        def checked_send(remote, sources, targets, lengths):
            base = storage.data_ptr()
            if any(n <= 0 or p < base or p+n > base+storage.nbytes() for p,n in zip(sources,lengths)):
                raise ValueError("transfer out of bounds")
            if ipc:
                ids=getattr(sources,"ids",[])
                asynchronous=ipc.async_enabled and bool(ids) and all(i.startswith("a") for i in ids)
                dt=ipc.complete(sources.ticket) if asynchronous else ipc.copy(remote,sources,targets,lengths,False)
                if any(i[1:2]=="v" for i in ids):
                    ipc.verify(list(zip(sources,targets,lengths)))
                    emit("digest",ids,rank=w.tp_rank,bytes=sum(lengths))
                emit("IPC",ids,rank=w.tp_rank,bytes=sum(lengths),descriptors=len(lengths),**ipc.local.timing)
                w.xfer_stats.record_transfer(duration_s=dt,total_bytes=sum(lengths),num_descs=len(sources))
                rc = 0
            else:
                rc = send(remote,sources,targets,lengths)
            print("BW_SEND",len(lengths),sum(lengths),rc,flush=True)
            return rc
        w._send_blocks = checked_send
