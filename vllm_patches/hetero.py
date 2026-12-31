import os
import re
import json
import math
import time
import fcntl
import torch
from pathlib import Path
from contextlib import contextmanager
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1,SupportsHMA,KVConnectorMetadata
from .handoff import truncate,emit
from .first_input import proof
from .hetero_copy import CacheMapping,publish

class BridgeMetadata(KVConnectorMetadata):
    def __init__(self,offered,pulls):
        self.offered=offered
        self.pulls=pulls

def path(root,tid):
    if not re.fullmatch("[as][0-9a-fv][0-9a-f]{31}",tid):raise ValueError("invalid bridge ticket")
    return root/tid

@contextmanager
def read_lease(root,tid,async_copy=False):
    entry=path(root,tid)
    with entry.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX | (fcntl.LOCK_NB if async_copy else 0))
        offer=json.load(f)
        flag=entry.with_suffix(".ack")
        if flag.exists() or time.monotonic()>=offer["until"]:raise RuntimeError("expired HMA handoff")
        if async_copy:
            yield offer
            flag.touch(mode=0o600,exist_ok=False)
        else:
            try:yield offer
            finally:
                if torch.cuda.is_initialized():torch.cuda.current_stream().synchronize()
                flag.touch(mode=0o600,exist_ok=False)

def released(root,tid,until):
    entry=path(root,tid)
    if entry.with_suffix(".ack").exists():return True
    if time.monotonic()<until:return False
    if not entry.is_file():return True
    with entry.open("rb") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True

class HeteroConnector(KVConnectorBase_V1,SupportsHMA):
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        self.producer=vllm_config.kv_transfer_config.is_kv_producer
        self.root=Path(os.environ["BW_BRIDGE"])
        st=self.root.stat()
        if st.st_uid!=os.getuid() or st.st_mode&0o077:raise PermissionError("private bridge directory required")
        self.physical=math.lcm(*(g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups))
        self.waiting={}
        self.pending={}
        self.pulls={}
        self.sent={}
        self.received=set()
        self.common=None
        self.mtp=os.getenv("BW_HET_PROFILE")=="mtp"
        if self.mtp and vllm_config.num_speculative_tokens!=1:raise ValueError("expected MTP1 layout")
        self.receiver=None
        self.private=set()
        self.checkpoint_refs={}
        self.pool=None
        if self.producer and self.physical!=528:raise ValueError(self.physical)
        if not self.producer and self.physical%528:raise ValueError(self.physical)
        print("BW_HET_INIT",self.producer,role,self.physical,flush=True)

    @classmethod
    def get_required_kvcache_layout(cls,vllm_config):
        return "BLNHC"

    def register_kv_caches(self,kv_caches):
        from vllm.distributed.parallel_state import get_dp_group,get_tensor_model_parallel_rank
        rank=get_tensor_model_parallel_rank() if self.producer else get_dp_group().rank_in_group
        self.cache=CacheMapping(self._kv_cache_config,kv_caches,self.producer,rank,self.root)
        if not self.producer and os.getenv("BW_BRIDGE_ASYNC")=="1":
            from .bridge_async import Receiver
            self.receiver=Receiver(self.cache)

    def on_new_request(self,request):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        if not tid:return
        entry=path(self.root,tid)
        n=request.num_prompt_tokens
        if not self.producer and params.get("bw_skip"):
            params.update(bw_cut=0,do_remote_prefill=False)
            published=False
            if entry.is_file():
                try:
                    with read_lease(self.root,tid,True):published=True
                except (FileNotFoundError,BlockingIOError,RuntimeError):pass
            emit("D_fallback",tid,published=published)
            emit("D_in",tid,n=n,cut=0)
            return
        whole=bool(params.get("bw_whole"))
        if whole and not (os.getenv("BW_FIRST")=="1" and os.getenv("BW_BRIDGE_ASYNC")=="1" and os.getenv("BW_HET_PROFILE") in ("core","balance","mtp")
                          and not params.get("bw_probe") and params.get("bw_tier") in (None,"seed","save","evict")):
            raise ValueError("unsupported complete-prompt bridge")
        if self.producer and params.get("do_remote_decode"):
            if not self.common:
                sizes=[json.loads((self.root/f"d{i}.layout").read_bytes())["block"] for i in range(4)]
                if len(set(sizes))!=1 or sizes[0]%self.physical:raise ValueError(sizes)
                self.common=sizes[0]
            if whole:
                from .boundary import choose
                params["bw_boundary"]=choose(params,n,self.common)
            cut=n if whole else ((n-1)//self.common)*self.common
            if cut:
                if not whole:truncate(request,cut)
                params["bw_cut"]=cut
            emit("P_in",tid,n=n,cut=cut,priority=request.priority,trial=params.get("bw_trial"))
        elif not self.producer and params.get("do_remote_prefill"):
            cut=((n-1)//self.physical)*self.physical
            if whole:
                cut=n-1
                if cut<=0 or cut!=params["bw_size"] or params["bw_first"]!=request.prompt_token_ids[-1]:
                    raise ValueError("first token mismatch")
                params["bw_prompt"]=n
            if cut:
                try:
                    offer=json.loads(entry.read_bytes())
                    if entry.with_suffix(".ack").exists() or offer["until"]<=time.monotonic():raise TimeoutError("stale lease")
                except (FileNotFoundError,TimeoutError) as exc:
                    params.update(bw_cut=0,do_remote_prefill=False)
                    emit("D_recompute",tid,n=n,reason=type(exc).__name__)
                    emit("D_in",tid,n=n,cut=0)
                    return
                extent=cut
                if (offer["n"]!=extent or bool(offer.get("whole"))!=whole or
                    offer["proof"]!=proof(request.prompt_token_ids[:extent])):raise ValueError("P/D mismatch")
                if whole:
                    from .boundary import accept
                    accept(request,params,offer.get("checkpoint"),self.physical)
            params["bw_cut"]=cut
            emit("D_in",tid,n=n,cut=cut)

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        if tid:
            emit("P_hit" if self.producer else "D_hit",tid,local=num_computed_tokens,n=request.num_prompt_tokens)
        if self.producer or not params.get("do_remote_prefill"):return 0,False
        n=params["bw_cut"]-num_computed_tokens
        if params.get("bw_whole"):
            params["bw_actual_local"]=num_computed_tokens
            if num_computed_tokens%self.physical:raise ValueError("unexpected partial local hit")
        elif n>0 and n%self.physical:raise ValueError(("subblock not supported",n))
        return max(0,n),n>0

    def destination(self,blocks,params,count):
        if count and self.mtp:
            from .mtp_pages import destination
            return destination(blocks,params,count,self.physical,self.retain_layout)
        return blocks.get_unhashed_block_ids_all_groups()

    def update_state_after_alloc(self,request,blocks,num_external_tokens):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        if tid:
            emit("P_alloc" if self.producer else "D_alloc",tid,n=request.num_prompt_tokens,external=num_external_tokens,trial=params.get("bw_trial"))
        if self.producer or not params.get("do_remote_prefill"):return
        params["do_remote_prefill"]=False
        if num_external_tokens:
            self.pulls[request.request_id]=(tid,self.destination(blocks,params,num_external_tokens),num_external_tokens)
        elif params["bw_cut"] or params.get("bw_whole"):
            with read_lease(self.root,tid):pass

    def request_finished_all_groups(self,request,block_ids):
        params=request.kv_transfer_params or {}
        tid=params.get("transfer_id")
        valid=bool(self.producer and params.get("do_remote_decode") and params.get("bw_cut")
            and request.status.name=="FINISHED_LENGTH_CAPPED" and request.num_computed_tokens==params["bw_cut"])
        if tid and not params.get("bw_redirect"):emit("P_out" if self.producer else "D_out",tid,computed=request.num_computed_tokens,published=valid)
        if not valid:return False,None
        deadline=time.monotonic()+120
        if self.mtp:
            from .mtp_pages import source
            block_ids=source(block_ids,params["bw_cut"],self.physical,self.retain_layout)
        checkpoint,refs=None,()
        if params.get("bw_boundary"):
            from .boundary import pin
            checkpoint,refs=pin(self.pool,request,params)
        try:
            publish(path(self.root,tid),dict(until=deadline,n=params["bw_cut"],blocks=block_ids,checkpoint=checkpoint,
                proof=proof(request.prompt_token_ids),verify=tid[1]=="v",whole=bool(params.get("bw_whole"))))
        except BaseException:
            if refs:self.pool.free_blocks(refs)
            raise
        if refs:self.checkpoint_refs[request.request_id]=refs
        self.waiting[request.request_id]=(tid,deadline)
        self.pending[request.request_id]=(tid,deadline)
        return True,None

    def build_connector_meta(self,scheduler_output):
        m=BridgeMetadata(self.pending,self.pulls)
        self.pending={}
        self.pulls={}
        return m

    def has_pending_push_work(self):
        return bool(self.waiting)

    def update_connector_output(self,connector_output):
        for rid in connector_output.finished_sending or ():
            info=self.waiting.pop(rid,None)
            if info:
                refs=self.checkpoint_refs.pop(rid,())
                if refs:self.pool.free_blocks(refs)
                entry=path(self.root,info[0])
                ack=entry.with_suffix(".ack")
                if not ack.exists() and os.getenv("BW_FEEDBACK"):
                    (Path(os.environ["BW_FEEDBACK"])/("pkeep-"+info[0])).unlink(missing_ok=True)
                emit("release",info[0],expired=not ack.exists())
                entry.unlink(missing_ok=True)
                ack.unlink(missing_ok=True)
                entry.with_suffix(".cancel").unlink(missing_ok=True)

    def start_load_kv(self,forward_context,**kwargs):
        m=self._get_connector_metadata()
        self.sent.update(m.offered)
        for rid,(tid,blocks,count) in m.pulls.items():
            self.transfer(rid,tid,blocks,count)

    def transfer(self,rid,tid,blocks,count,expected=None):
        def validate(offer):
            if expected is not None and (offer["n"],offer["proof"])!=expected:
                raise ValueError("deferred prefix mismatch")
        if self.receiver is not None:
            def submit(offer):
                validate(offer)
                return self.receiver.queue_copy(tid,offer,blocks,count,rid in self.private)
            self.receiver.enqueue(rid,read_lease(self.root,tid,True),submit)
            return
        with read_lease(self.root,tid) as offer:
            validate(offer)
            self.cache.receive(tid,offer,blocks,count)
        self.received.add(rid)

    def get_finished(self,finished_req_ids):
        if self.receiver is not None:self.received.update(self.receiver.completed())
        self.private.difference_update(self.received)
        done={rid for rid,(tid,until) in self.sent.items() if released(self.root,tid,until)}
        for rid in done:self.sent.pop(rid)
        received=self.received
        self.received=set()
        return done or None,received or None

    def wait_for_layer_load(self,layer_name):pass
    def wait_for_save(self):pass
    def save_kv_layer(self,*args,**kwargs):pass
