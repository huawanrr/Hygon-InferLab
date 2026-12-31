import os
import time

from control_plane.router_ppd import OnlinePPD
from vllm_patches.hetero import HeteroConnector
from vllm_patches.hetero_plus import HeteroCacheConnector
from vllm_patches.tier import marker,archive_bytes
from .archive import AgentCatalog
from vllm_patches.mtp_pages import Coverage,prefix
from vllm_patches.load_failure import blocks_used,exclusive_destination
from vllm_patches.handoff import emit
from vllm_patches.publication import publish

from .protocol import prompt_matches
from .connector import TicketOwner
from .retention import ProtectedPrefixes
from .tickets import Ticket


class StackConnector(TicketOwner,HeteroCacheConnector):
    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        if self.physical!=(528 if self.producer else 1056):raise ValueError("Unsupported hybrid page size")
        self.layout=self.retain_layout
        self.holds=None
        self.ppd=OnlinePPD()
        self.restoring={}
        self.plan_dir=self.root/"plans"
        self.plan_dir.mkdir(exist_ok=True,mode=0o700)
        print("STACK_CONNECTOR",self.producer,self.rank,self.physical,self.mtp,flush=True)

    def bind_gpu_block_pool(self,gpu_block_pool):
        HeteroConnector.bind_gpu_block_pool(self,gpu_block_pool)
        self.pool=gpu_block_pool
        if self.physical!=self.pool.hash_block_size:raise ValueError("Unexpected hash granularity")
        if not self.producer:
            self.catalog=AgentCatalog(self.pool,self.physical,self.rank,self.mtp,int(os.environ["BW_STORE_MIB"])<<20)
            if self.mtp:self.coverage=Coverage(self.physical)
        self.holds=ProtectedPrefixes(self.pool,self.physical,self.layout,"P" if self.producer else "D")

    def register_kv_caches(self,kv_caches):
        super().register_kv_caches(kv_caches)
        if self.archive is not None:
            from .readiness import attest
            backend=self.archive.backend
            node=self.archive.packets.node
            if not os.readlink(f"/proc/self/fd/{backend.fd}").split(" ")[0].endswith(f"bw-store-node{node}"):
                raise ValueError("Unknown Mooncake memory placement")
            attest("store",self.rank,node=node,mib=os.fstat(backend.fd).st_size>>20,
                   segments=len(backend.segment_ids),async_lane=self.archive.lane is not None,
                   verify=os.getenv("BW_STORE_VERIFY")=="1")

    def on_new_request(self,request):
        p=request.kv_transfer_params or {}
        if self.catalog and p.get("transfer_id"):self.catalog.sweep(p["transfer_id"])
        if self.holds and p.get("bw_active"):
            self.holds.sweep()
            self.holds.unpark(request,p)
        if not self.producer and p.get("bw_check"):
            Ticket(self.root,p["transfer_id"])
            self.register_prompt(request)
            n=request.num_prompt_tokens
            p.update(bw_prompt=n,bw_cut=(n-1)//self.physical*self.physical)
            if not prompt_matches(p,request.prompt_token_ids,False):
                self.redirect(request,"render_changed",0)
            return
        return super().on_new_request(request)

    def decide(self,req,route,reason,local):
        p=req.kv_transfer_params
        tid=p["transfer_id"]
        result=dict(route=route,reason=reason,n=req.num_prompt_tokens,rank=self.rank,local=local)
        publish(self.plan_dir/tid,dict(tid=tid,**result))
        emit("agent_decision",tid,**result)

    def redirect(self,req,why,observed):
        p=req.kv_transfer_params
        p.update(bw_check=False,bw_wait_pd=time.monotonic()+90,bw_join=True,bw_whole=True)
        p.pop("bw_probe",None)
        p.pop("bw_selected",None)
        self.decide(req,"pd",why,observed)

    def resumed(self,req,idle):
        p=req.kv_transfer_params
        tid=p["transfer_id"]
        if time.monotonic()<p["bw_wait_pd"] and not Ticket(self.root,tid).entry.is_file():
            if idle:time.sleep(.001)
            return False
        p.pop("bw_wait_pd")
        super().on_new_request(req)
        return True

    def snapshot(self,request,budget):
        p=request.kv_transfer_params
        sid=p["bw_sid"]
        entry=self.catalog.saved.get(sid)
        if not entry or sid in self.catalog.latest or sid in self.catalog.claims:return
        origin,n,expected,rows=entry
        if not self.ppd.locally_serviceable(n,request.num_prompt_tokens,budget):
            p["bw_miss_reason"]="archive_suffix"
            return
        if self.catalog.identity(request,n)!=expected:
            p["bw_miss_reason"]="archive_prefix"
            return
        if origin not in self.catalog.stored or not archive_bytes(marker(origin,self.rank)):
            p["bw_miss_reason"]="archive_unavailable"
            return
        return origin,n,not rows[4]

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        p=request.kv_transfer_params or {}
        if p.get("bw_wait_pd"):return None,False
        if p.get("bw_check"):
            p["bw_local"]=num_computed_tokens
            if p["bw_selected"][0]=="restore":return p["bw_selected"][1],True
            return 0,False
        if not self.producer and p.get("do_remote_prefill"):p["bw_local"]=num_computed_tokens
        return HeteroConnector.get_num_new_matched_tokens(self,request,num_computed_tokens)

    def update_state_after_alloc(self,request,blocks,num_external_tokens):
        p=request.kv_transfer_params or {}
        if not p.get("bw_check"):return super().update_state_after_alloc(request,blocks,num_external_tokens)
        route,k,origin,empty_ring=p.pop("bw_selected")
        if k!=num_external_tokens+p["bw_local"]:raise ValueError("Changed bypass extent")
        tid=p["transfer_id"]
        rid=request.request_id
        p.update(bw_admitted=True,bw_probe=True)
        if route=="restore":
            p.update(bw_tier="restore",bw_origin=origin,bw_restore_size=k,bw_empty_ring=empty_ring,bw_copy="packet")
            dest=self.destination(blocks,p,k)
            if exclusive_destination(blocks,dest,self.loading.values()):self.exclusive.add(rid)
            self.loading[rid]=blocks_used(dest)
            if not self.catalog.allocate(request,p,dest,k,blocks):raise ValueError("Snapshot changed at allocation")
            self.catalog.protected.add(origin)
            self.catalog.claims[p["bw_sid"]]=(tid,origin)
            self.restoring[rid]=(p["bw_sid"],tid,origin)
        if self.coverage:
            n=prefix(request,blocks,p,num_external_tokens,self.physical,self.pool,self.coverage)
            if n:self.pending_imports[rid]=(n,tid,n-num_external_tokens)
        p.update(do_remote_prefill=False,bw_check=False)
        p.pop("bw_probe",None)
        emit("D_in",tid,n=request.num_prompt_tokens,cut=k,dp_rank=self.rank)
        emit("D_alloc",tid,n=request.num_prompt_tokens,external=num_external_tokens,dp_rank=self.rank)
        self.decide(request,route,"archive" if origin else "resident",k)

    def update_connector_output(self,connector_output):
        for rid in connector_output.finished_recving or ():
            record=self.restoring.pop(rid,None)
            if record:
                sid,tid,origin=record
                self.catalog.protected.discard(origin)
                if self.catalog.claims.get(sid)==(tid,origin):del self.catalog.claims[sid]
                if (self.catalog.saved.get(sid) or (None,))[0]==origin:self.catalog.saved.pop(sid)
                self.catalog.discard(tid,origin)
                emit("agent_restore",tid,rank=self.rank,origin=origin,ok=rid not in self.failed_loads)
        return super().update_connector_output(connector_output)

    def request_finished_all_groups(self,request,block_ids):
        p=request.kv_transfer_params or {}
        if self.mtp and self.producer and p.get("do_remote_decode") and request.status.name=="FINISHED_LENGTH_CAPPED":
            ids=request.output_token_ids
            verified=len(ids)==1 and ids[0]==p.get("bw_expected_tail")
            emit("draft_witness",p["transfer_id"],ok=verified)
            if not verified:p["do_remote_decode"]=False
        if p.get("bw_active") and request.status.name in ("FINISHED_LENGTH_CAPPED","FINISHED_STOPPED"):
            self.holds.protect(request,p)
        return super().request_finished_all_groups(request,block_ids)

    def shutdown(self):
        if self.holds:self.holds.sweep(reset=True)
        super().shutdown()
