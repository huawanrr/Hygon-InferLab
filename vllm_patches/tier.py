import os
import json
import time
from pathlib import Path
from hashlib import blake2b
from collections import OrderedDict
from .handoff import emit
from .first_input import proof
from .publication import publish
from .archive_lane import modes,ArchiveLane
from control_plane.online import SnapshotLedger

def digest(buf):
    return blake2b(buf,digest_size=16).digest()

def marker(tid,rank):
    return Path(os.environ["BW_FEEDBACK"])/f"saved-{tid}-{rank}"

def archive_bytes(file):
    try:
        size=int(file.read_text())
        if size>0:return size
    except (OSError,ValueError):pass
    return 0

class Catalog:
    def __init__(self,pool,block,ranks,transactional=False,mtp=False):
        self.mtp=mtp
        self.pool=pool
        self.transactional=transactional
        self.in_progress={}
        self.aborted=set()
        self.latest={}
        self.block=block
        self.ranks=tuple(range(ranks)) if isinstance(ranks,int) else tuple(ranks)
        if not self.ranks:raise ValueError("empty rank set")
        self.actions={}
        self.claims={}
        self.protected=set()
        self.retire=[]
        self.detached=set()
        self.stored=set()
        self.saved=OrderedDict()
        self.cost=None
        if os.getenv("BW_COST_PROFILE"):
            self.cost=json.loads(Path(os.environ["BW_COST_PROFILE"]).read_text())

    def identity(self,request,n):
        end=n+int(self.mtp)
        if len(request.prompt_token_ids)<end:raise ValueError("missing snapshot token witness")
        return proof(request.prompt_token_ids[:end])

    def cancel(self,sid,origin,tid):
        if sid in self.claims:return False
        if self.latest.get(sid)==origin:
            del self.latest[sid]
            old=self.saved.pop(sid,None)
            if old:self.discard(tid,old[0])
            emit("tier_cancel",tid,origin=origin,pending=True)
            return True
        entry=self.saved.get(sid)
        if not entry or entry[0]!=origin:return False
        self.saved.pop(sid)
        self.discard(tid,origin)
        emit("tier_cancel",tid,origin=origin,pending=False)
        return True

    def prepare(self,request,params):
        if params.get("bw_tier") not in ("restore","evict","resident"):return
        sid=params["bw_sid"]
        if sid in self.claims:
            emit("tier_busy",params["transfer_id"],origin=self.claims[sid][1])
            return
        target=params.get("bw_expected")
        current=self.latest.get(sid) or (self.saved.get(sid) or (None,))[0]
        if target and current!=target:
            emit("tier_superseded",params["transfer_id"],origin=target)
            return
        try:
            self._prepare(request,params)
        except BaseException:
            self.cleanup(params)
            raise
        if "bw_claim" in params and not params.get("bw_origin"):self.cleanup(params)

    def _prepare(self,request,params):
        policy=params.get("bw_tier")
        if policy not in ("restore","evict","resident"):return
        sid=params["bw_sid"]
        if sid in self.latest and (params.get("bw_once") or params.get("bw_consume")):
            current=self.latest.pop(sid)
            old=self.saved.pop(sid,None)
            if old:self.discard(params["transfer_id"],old[0])
            emit("save_pending",params["transfer_id"],origin=current)
            return
        entry=self.saved.get(sid)
        if not entry:return
        origin,n,expected,blocks=entry
        total=request.num_prompt_tokens-int(bool(params.get("bw_whole")))
        limit=params.get("bw_wake_limit")
        guarded=bool(limit and self.transactional)
        if guarded and (type(limit) is not int or not 0<limit<=1024):raise ValueError("bad wake threshold")
        if params.get("bw_once") or params.get("bw_consume"):
            if guarded:
                self.claims[sid]=(params["transfer_id"],origin)
                self.protected.add(origin)
                params["bw_claim"]=origin
            else:
                self.consume(sid,origin,params)
        if n>=total or self.identity(request,n)!=expected:
            emit("tier_miss",params["transfer_id"],reason="different prefix")
            return
        if guarded:params["bw_candidate"]=n
        if policy=="resident":return
        sizes=[archive_bytes(marker(origin,r)) for r in self.ranks]
        ready=all(sizes)
        large=bool(guarded and total-n>limit)
        direct=bool(params.get("bw_direct_first"))
        if ready and (policy=="restore" or direct) and params.get("bw_cost") and self.cost:
            from control_plane.cost_model import RestoreVsRecomputeCostModel
            size=max(sizes)
            model=RestoreVsRecomputeCostModel(bw_dram_GBps=self.cost["read_GBps"],prefill_ms_per_1k_tok=self.cost["P_ms_1k"],
                prefill_quad_ms_per_1k_sq=0,kv_bytes_per_token=0,deltanet_state_bytes=size,prefill_base_ms=0,unpack_ms_per_gb=0)
            waiting=sum(1 for t in self.actions.values() if t[0]=="restore")
            prediction=model.decide(n,"DRAM",queue_bytes=size*waiting)
            decision=dict(restore=prediction.should_restore,direct_ms=prediction.t_recompute_ms,load_ms=prediction.t_restore_ms)
            if params.get("bw_once") and "p_waiter_ms" in self.cost:
                from .idle_store import estimate,warm_frontier
                path=Path(os.environ["BW_FEEDBACK"])/("pkeep-"+origin)
                try:prev=json.loads(path.read_text()) if path.exists() else {}
                except (ValueError,OSError):prev={}
                if not isinstance(prev,dict):prev={}
                warm=(prev.get("n")==n and prev.get("sid")==params["bw_sid"] and params.get("bw_growing",False))
                frontier=None
                if guarded and os.getenv("BW_FRONTIER_COST")=="1":
                    frontier=warm_frontier(prev,params,request.prompt_token_ids,n,total,self.block,self.mtp)
                    warm=bool(frontier)
                decision=estimate(self.cost,model,params,self.block,n,total,size,waiting,warm,frontier,mtp=self.mtp)
            if guarded:
                decision.update(prediction=decision["restore"],delta=total-n,limit=limit)
                if large or direct:decision["restore"]=False
            ready=decision["restore"]
            emit("tier_cost",params["transfer_id"],n=n,bytes=size,waiting=waiting,**decision)
        if guarded and (direct or (policy=="restore" and (large or not ready))):
            reason="direct" if direct else "delta" if large else "cost_or_missing"
            emit("tier_preserve",params["transfer_id"],n=n,delta=total-n,limit=limit,reason=reason)
            return
        if not blocks[4]:params["bw_empty_ring"]=True
        matched=set()
        for group,ids in enumerate(blocks):
            for bid in ids:
                b=self.pool.blocks[bid]
                if (b.ref_cnt!=0 or b.is_null or b.block_hash is None
                    or self.pool.cached_block_hashes_by_block.get(bid)):continue
                length=b.block_hash_num_tokens or 0
                if not 0<length<=n or length%self.pool.hash_block_size:continue
                h=request.block_hashes[length//self.pool.hash_block_size-1]+group.to_bytes(4,"big")
                if h==b.block_hash and self.pool.cached_block_hash_to_block.contain(h,bid):
                    matched.add(bid)
        if matched:self.pool.evict_blocks(matched)
        emit("tier_evict",params["transfer_id"],removed=len(matched),ready=ready,n=n,origin=origin,policy=policy)
        if ready and policy=="restore":
            params["bw_origin"]=origin
            params["bw_restore_size"]=n

    def consume(self,sid,origin,params):
        entry=self.saved.get(sid)
        if entry and entry[0]==origin:self.saved.pop(sid)
        if origin in self.stored:
            self.stored.remove(origin)
            size=archive_bytes(marker(origin,self.ranks[0]))
            params["bw_cleanup"]=(origin,size)

    def cleanup(self,params):
        if "bw_claim" in params:
            origin=params.pop("bw_claim")
            sid=params["bw_sid"]
            if self.claims.get(sid)==(params["transfer_id"],origin):
                del self.claims[sid]
                self.protected.discard(origin)
                self.consume(sid,origin,params)
        if params.get("bw_cleanup"):
            origin,size=params.pop("bw_cleanup")
            self.retire.append((params["transfer_id"],origin,bool(params.get("bw_active")),size))

    def finish_request(self,rid,params):
        self.cleanup(params)
        if rid in self.in_progress:
            if rid in self.detached and params.get("bw_normal_finish"):return
            sid,entry,policy=self.in_progress[rid]
            if self.latest.get(sid)==entry[0]:
                self.latest.pop(sid)
                for key,(other,prior,_) in reversed(self.in_progress.items()):
                    if other==sid and key!=rid and key not in self.aborted:
                        self.latest[sid]=prior[0]
                        break
            self.aborted.add(rid)
        elif (params.get("bw_tier")=="save" or params.get("bw_skip")) and params.get("transfer_id"):
            tid=params["transfer_id"]
            if tid not in self.stored:self.drop_hint(tid)

    def drop_hint(self,tid):
        (Path(os.environ["BW_FEEDBACK"])/("pkeep-"+tid)).unlink(missing_ok=True)

    def allocate(self,request,params,blocks,count,all_blocks=None):
        self.cleanup(params)
        if not count:
            if params.get("bw_tier") in ("save","seed"):
                emit("tier_no_snapshot",params["transfer_id"],n=request.num_prompt_tokens,policy=params["bw_tier"],reason="resident")
            return False
        tid=params["transfer_id"]
        policy=params.get("bw_tier")
        if policy in ("seed","save") and (params.get("bw_local",0)==0 or params.get("bw_once") or params.get("bw_whole")):
            origin=tid
            if params.get("bw_whole"):
                from .boundary import snapshot
                if not params.get("bw_boundary"):
                    emit("tier_no_snapshot",tid,n=params["bw_size"],policy=policy)
                    return False
                blocks,count=snapshot(all_blocks,params,self.block)
                emit("tier_seed",tid,n=count,local=params.get("bw_local",0),groups=[len(b) for b in blocks],policy=policy,whole=True)
            elif params.get("bw_once"):
                from .idle_store import full_snapshot
                local=params.get("bw_local",0)
                blocks=full_snapshot(blocks,all_blocks,local,count,self.block)
                count+=local
                emit("tier_seed",tid,n=count,local=local,groups=[len(b) for b in blocks],policy=policy)
            if self.mtp and count>=len(request.prompt_token_ids):
                emit("tier_no_snapshot",tid,n=count,policy=policy,reason="missing_mtp_witness")
                return False
            proof_id=self.identity(request,count)
            sid=params["bw_sid"]
            entry=(tid,count,proof_id,blocks)
            if self.transactional:
                self.in_progress[request.request_id]=(sid,entry,policy)
                self.latest[sid]=tid
            else:self.commit(sid,entry,policy)
            if policy=="seed":return False
        elif policy=="restore" and params.get("bw_origin") and params.get("bw_local")==0:
            if count!=params["bw_restore_size"]:raise ValueError("restore length changed")
            origin=params["bw_origin"]
        else:return False
        empty_ring=None
        if policy=="restore" and params.get("bw_empty_ring"):
            if count%self.block or len(blocks[4])!=1 or not blocks[4][0]:raise ValueError("invalid raw restore")
            empty_ring=blocks[4][0]
            blocks=[*blocks[:4],[],blocks[5]]
        self.actions[request.request_id]=(policy,tid,origin,count,blocks,params.get("bw_copy","default"),bool(params.get("bw_hint")),params.get("bw_archive","default"),empty_ring)
        return policy=="restore"

    def commit(self,sid,entry,policy):
        tid=entry[0]
        old=self.saved.pop(sid,None)
        if old:self.discard(tid,old[0])
        self.saved[sid]=entry
        while len(self.saved)>128:self.discard(tid,self.saved.popitem(last=False)[1][0])
        if policy=="save":self.stored.add(tid)

    def update(self,received,failed,notice):
        self.aborted.update(self.in_progress.keys() & set(failed))
        if notice:
            if len(self.ranks)!=1:raise ValueError("detached archive requires one writer per catalog")
            self.detached.update(notice.started)
            for rid in notice.completed:
                self.detached.discard(rid)
                self.settle(rid,rid in failed)
        for rid in received:
            if rid not in self.detached:self.settle(rid,rid in failed)

    def settle(self,rid,failed=False):
        value=self.in_progress.pop(rid,None)
        if value is None:return
        sid,entry,policy=value
        tid=entry[0]
        current=self.latest.get(sid)==tid
        if current:self.latest.pop(sid)
        failed=failed or rid in self.aborted
        self.aborted.discard(rid)
        published=[marker(tid,r) for r in self.ranks] if policy=="save" else []
        success=not failed and (policy=="seed" or bool(published) and all(archive_bytes(p) for p in published))
        if current and success:self.commit(sid,entry,policy)
        else:
            self.drop_hint(tid)
            if any(p.is_file() for p in published):self.retire.append((tid,tid,True,0))
        emit("tier_commit",tid,policy=policy,success=success,current=current)

    def discard(self,tid,origin):
        if origin in self.stored and origin not in self.protected:
            self.stored.remove(origin)
            self.retire.append((tid,origin,True,0))

class WorkerArchive:
    def __init__(self,rank,groups,*,single_writer=False):
        from mooncake.store import MooncakeDistributedStore
        self.rank=rank
        self.views=groups
        self.waiting={}
        self.completed=set()
        self.objects={}
        self.failures=set()
        self.ledger=SnapshotLedger(rank)
        self.backend=MooncakeDistributedStore()
        from .packet_store import placement,pin_node,Packets,numa_usage
        before=numa_usage()
        node=pin_node(rank)
        capacity=int(os.getenv("BW_STORE_MIB","1536"))
        if not 128<=capacity<=16384:raise ValueError("unsafe capacity")
        if os.getenv("BW_NUMA","").startswith("bind:"):
            from .numa_store import BoundStore
            self.backend=BoundStore(self.backend,node,capacity)
            print("BW_STORE_BOUND",self.rank,node,capacity,len(self.backend.segment_ids),flush=True)
        else:
            with placement(node):
                rc=self.backend.setup("127.0.0.1","http://127.0.0.1:19088/metadata",capacity<<20,128<<20,"tcp","","127.0.0.1:19089")
            if rc!=0:raise RuntimeError(("Mooncake setup",rc))
        self.lane=None
        self.prefetch=None
        self.copies=None
        try:
            self.packets=Packets(self.backend,rank,groups) if os.getenv("BW_PACK")=="1" else None
            from .prewarm import Prewarm
            self.prefetch=Prewarm(self.backend,self.rank)
            from .idle_store import Reclaimer
            self.reclaimer=Reclaimer(self)
            delta={k:v-before.get(k,0) for k,v in numa_usage().items()}
            self.lane=ArchiveLane(self) if os.getenv("BW_STORE_ASYNC")=="1" else None
            if self.lane and single_writer and os.getenv("BW_EARLY_SAVE")=="1":
                from .snapshot_lane import Copies
                self.copies=Copies(groups,2048<<20)
            print("BW_STORE_READY",self.rank,capacity,node,delta,"async",bool(self.lane),"verify",os.getenv("BW_STORE_VERIFY","1"),flush=True)
        except BaseException:
            self.close()
            raise

    def execute(self,task):
        if task[0]=="save":return self.save(task)
        self.ledger.begin(task[2],task[3])
        try:self.load(task)
        finally:self.ledger.end(task[2])

    def committed(self,tid,n,keys,size,hint):
        self.ledger.publish(tid,n)
        if hint and self.ledger.can_prefetch(tid):self.prefetch.arm(tid,keys,size)
        publish(marker(tid,self.rank),size)

    def save(self,task):
        import torch
        name,tid,origin,n,blocks,method,hint=task[:7]
        views=task[9] if len(task)==10 else self.views
        verify=modes(task)[1]
        start=time.monotonic()
        if self.packets and method!="simple":
            info=self.packets.run(task,True,verify=verify,source_views=views)
            self.committed(tid,n,self.packets.buffers[tid],info["bytes"],hint)
            emit("store_put",tid,rank=self.rank,n=n,seconds=time.monotonic()-start,**info)
            return
        size=0
        timing=dict(pack=0.,storage=0.,hash=0.,verify=0.)
        saved=[]
        try:
            for g,bids in enumerate(blocks):
                view=views[g]
                if any(i<=0 or i>=len(view) for i in bids):raise IndexError("invalid store source")
                for off in range(0,len(bids),4):
                    ids=bids[off:off+4]
                    key=f"bw-{tid}-{self.rank}-{g}-{off}"
                    t=time.monotonic()
                    indices=torch.tensor(ids,device=view.device,dtype=torch.long)
                    raw=view.index_select(0,indices).cpu().numpy().tobytes()
                    timing["pack"]+=time.monotonic()-t
                    check=None
                    if verify:
                        t=time.monotonic()
                        check=digest(raw)
                        timing["hash"]+=time.monotonic()-t
                    t=time.monotonic()
                    rc=self.backend.put(key,raw)
                    timing["storage"]+=time.monotonic()-t
                    if rc!=0:raise RuntimeError(("store failed",rc))
                    size+=len(raw)
                    saved.append((key,g,off,len(ids),check))
        except Exception:
            if saved:self.backend.batch_remove([s[0] for s in saved])
            raise
        self.objects[tid]=(n,[len(xs) for xs in blocks],saved)
        self.committed(tid,n,[x[0] for x in saved],size,hint)
        emit("store_put",tid,rank=self.rank,bytes=size,n=n,objects=len(saved),seconds=time.monotonic()-start,
            groups=[len(xs) for xs in blocks],verified=verify,timing=timing)

    def load(self,task):
        import torch
        _,tid,origin,n,blocks,method,hint=task[:7]
        verify=modes(task)[1]
        start=time.monotonic()
        if len(task)>8 and task[8] is not None:
            if not 0<task[8]<len(self.views[4]):raise ValueError("invalid raw slot")
            self.views[4][task[8]].zero_()
        warm=self.prefetch.take(origin)
        if warm:emit("prefetch_hit",tid,rank=self.rank,origin=origin)
        if self.packets and origin in self.packets.objects:
            info=self.packets.run(task,False,warm,verify=verify)
            emit("store_get",tid,origin=origin,rank=self.rank,n=n,seconds=time.monotonic()-start,**info)
            return
        expected,shape,saved=self.objects[origin]
        if n!=expected or shape!=[len(xs) for xs in blocks]:
            raise RuntimeError(("invalid restore layout",expected,n,shape,[len(xs) for xs in blocks]))
        size=0
        timing=dict(pack=0.,storage=0.,hash=0.,verify=0.)
        for key,g,off,count,h in saved:
            view=self.views[g]
            bids=blocks[g][off:off+count]
            if any(i<=0 or i>=len(view) for i in bids):raise IndexError("invalid restore destination")
            t=time.monotonic()
            raw=warm[key] if warm else self.backend.get(key)
            timing["storage"]+=time.monotonic()-t
            if raw is None or len(raw)!=count*view.shape[1]:raise RuntimeError("cold data length mismatch")
            if verify:
                t=time.monotonic()
                if digest(raw)!=h:raise RuntimeError("cold data mismatch")
                timing["hash"]+=time.monotonic()-t
            size+=len(raw)
            t=time.monotonic()
            matrix=torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(count,-1).to(view.device)
            indices=torch.tensor(bids,device=view.device,dtype=torch.long)
            view.index_copy_(0,indices,matrix)
            timing["pack"]+=time.monotonic()-t
            if verify:
                t=time.monotonic()
                if digest(view.index_select(0,indices).cpu().numpy().tobytes())!=h:raise RuntimeError("restored HBM digest mismatch")
                timing["verify"]+=time.monotonic()-t
        t=time.monotonic()
        torch.cuda.current_stream(view.device).synchronize()
        timing["pack"]+=time.monotonic()-t
        emit("store_get",tid,origin=origin,rank=self.rank,bytes=size,n=n,objects=len(saved),seconds=time.monotonic()-start,
            verified=verify,timing=timing)

    def close(self):
        try:
            if self.lane:self.lane.close()
        finally:
            try:
                if self.prefetch:self.prefetch.close()
            finally:
                if self.backend is not None:
                    backend,self.backend=self.backend,None
                    backend.close()

    def start(self,metadata):
        for rid,task in getattr(metadata,"bw_tier_actions",{}).items():
            if task[0]=="save":self.waiting[rid]=task
            elif self.lane:self.lane.post(rid,task,private=rid in getattr(metadata,"bw_private",()))
            else:
                self.execute(task)
                self.completed.add(rid)
        retire=getattr(metadata,"bw_retire",())
        if self.lane:self.lane.retire(retire)
        else:
            for job in retire:self.reclaimer.schedule(*job)
            if self.reclaimer.pending:self.reclaimer.poll()

    def finish(self,received):
        unlocked=set(received or ())
        for rid in received or ():
            task=self.waiting.pop(rid,None)
            if not task:continue
            if self.lane:
                copies=getattr(self,"copies",None)
                snapshot=copies.freeze(rid,task) if copies and modes(task)[0] else None
                if snapshot is None:
                    unlocked.discard(rid)
                    if copies and modes(task)[0]:emit("save_backpressure",task[1],rank=self.rank)
                self.lane.post(rid,snapshot or task)
            else:self.execute(task)
        if self.lane:
            ready=self.lane.poll()
            copies=getattr(self,"copies",None)
            unlocked.update(copies.acknowledge(ready) if copies else ready)
        unlocked.update(self.completed)
        self.completed=set()
        return unlocked or None
