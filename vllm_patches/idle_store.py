from collections import Counter
import os
import time
from .handoff import emit

def full_snapshot(fresh,blocks,local,count,block):
    if min(local,count)<0 or count==0 or local%block or count%block or len(fresh)!=6:
        raise ValueError("not a full hybrid boundary")
    if any(len(g)!=1 for g in fresh[:5]) or len(fresh[5])!=count//block:
        raise ValueError("unexpected state group length")
    if local:
        chain=[b.block_id for b in blocks.blocks[5] if not b.is_null]
    else:chain=fresh[5]
    if len(chain)!=(count+local)//block or chain[local//block:]!=fresh[5]:
        raise ValueError("missing prefix pages")
    ids=[list(x) for x in fresh[:5]]+[list(chain)]
    seen=[i for row in ids for i in row]
    if len(set(seen))!=len(seen) or min(seen)<=0:raise ValueError("duplicate or null page")
    return ids

def warm_frontier(prev,params,tokens,n,total,block,mtp):
    from .first_input import proof
    k=prev.get("n")
    unit=prev.get("unit")
    if not (params.get("bw_growing") and prev.get("sid")==params["bw_sid"] and type(k) is int
        and type(unit) is int and unit>0 and block%unit==0 and k%unit==0 and n<=k<n+block and k<total):
        return 0
    end=k+int(mtp)
    if prev.get("end")!=end or len(tokens)<end or prev.get("sig")!=proof(tokens[:end]):return 0
    if mtp and block!=2*unit:return 0
    return k-unit if mtp else k

def estimate(profile,model,params,block,n,total,size,waiting,warm,frontier=None,mtp=False):
    lo=n-block//2 if mtp else n
    hi=n+block//2 if mtp else n+block
    if frontier is not None and (type(frontier) is not int or bool(frontier)!=warm or
            frontier and not lo<=frontier<min(total,hi) or total<=n
            or mtp and (block%2 or block<2 or frontier%(block//2))):
        raise ValueError("invalid warm estimate")
    extra=(total-1)//block*block-n if frontier is None else total-n
    if extra<0:raise ValueError("restore beyond the last handoff")
    pw=params.get("bw_waiters",0)
    dw=params.get("bw_inflight",0)
    p_extra=extra+(0 if warm and extra else n)
    if frontier is not None:p_extra=total-frontier
    service=model.estimate_prefill_ms(p_extra)
    queue=profile["p_waiter_ms"]*pw
    read=model.estimate_restore_ms(size,"DRAM",queue_bytes=size*waiting)
    tail=profile["d_extra_ms_1k"]*(extra/1000)*(1+min(8,dw)/16)
    direct_ms=service+queue
    load_ms=read+tail
    return dict(restore=direct_ms>model.safety_alpha*load_ms,direct_ms=direct_ms,load_ms=load_ms,
        extra=extra,read_ms=read,predicted_warm=warm,p_frontier=frontier,p_tokens=p_extra,p_queue_ms=queue,d_extra_ms=tail,p_queue=pw,d_inflight=dw)

class Reclaimer:
    def __init__(self,archive):
        self.archive=archive
        self.pending={}
        self.after=0.

    def schedule(self,tid,origin,early,size):
        if origin in self.pending:raise RuntimeError("duplicate archive retirement")
        now=time.monotonic()
        self.pending[origin]=(tid,now if early else now+8,0,size,now)

    def poll(self):
        now=time.monotonic()
        if not self.pending or now<self.after:return
        self.after=now+.1
        for origin,(tid,when,attempt,size,created) in list(self.pending.items()):
            if when>now:continue
            a=self.archive
            if not a.prefetch.cancel(origin):continue
            if getattr(a,"ledger",None):
                if origin not in a.ledger.index.blocks:
                    if now-created>120:
                        self.pending.pop(origin)
                        emit("tier_gc_absent",tid,origin=origin,rank=a.rank)
                    continue
                if not a.ledger.retire(origin):continue
            packed=a.packets and origin in a.packets.objects
            if packed:
                keys=a.packets.buffers[origin]
                prefix=f"p-{origin}-{a.rank}-"
            else:
                keys=[s[0] for s in a.objects[origin][2]]
                prefix=f"bw-{origin}-{a.rank}-"
            if not keys or len(set(keys))!=len(keys) or not all(k.startswith(prefix) for k in keys):
                raise ValueError("archive ownership")
            codes=list(a.backend.batch_remove(keys))
            if len(codes)!=len(keys):raise ValueError("incomplete batch_remove")
            live=list(a.backend.batch_is_exist(keys)) if all(v in (0,-704) for v in codes) else []
            gone=len(live)==len(keys) and all(x==0 for x in live)
            if gone:
                if packed:
                    a.packets.objects.pop(origin)
                    a.packets.buffers.pop(origin)
                else:a.objects.pop(origin)
                self.pending.pop(origin)
                if getattr(a,"ledger",None):a.ledger.forget(origin)
                from .tier import marker,archive_bytes
                saved=marker(origin,a.rank)
                if not size:size=archive_bytes(saved)
                saved.unlink(missing_ok=True)
                for prefix in ("hint-","pkeep-"):
                    (saved.parent/(prefix+origin)).unlink(missing_ok=True)
                emit("tier_gc",tid,origin=origin,rank=a.rank,count=len(keys),bytes=size,attempt=attempt+1,
                    elapsed=time.monotonic()-created,remaining=0)
            else:
                if attempt in (0,5,25,100):emit("tier_gc_retry",tid,origin=origin,rank=a.rank,attempt=attempt+1,
                    codes=dict(Counter(codes)),live=dict(Counter(live)))
                self.pending[origin]=(tid,now+min(5.,.2*(1+attempt)),attempt+1,size,created)
