import time
from collections import Counter,OrderedDict
from .handoff import emit

def joint(pool,request,block,layout=(5,(0,1,2,3))):
    chain,state=layout[:2]
    rings=layout[2] if len(layout)>2 else ()
    unit=pool.hash_block_size
    if block%unit:raise ValueError((block,unit))
    n=min(request.num_computed_tokens,request.num_prompt_tokens,len(request.block_hashes)*unit)
    full=[]
    selected=()
    boundary=0
    def valid(b,h,g,t):
        return (not b.is_null and b.block_hash_num_tokens==t and b.block_hash==h+g.to_bytes(4,"big")
            and pool.cached_block_hash_to_block.contain(b.block_hash,b.block_id))
    for t in range(block,n+1,block):
        h=request.block_hashes[t//unit-1]
        hit=pool.get_cached_block(h,[chain])
        if not hit or not valid(hit[0],h,chain,t):break
        full.append(hit[0])
        tail=pool.get_cached_block(h,list(state))
        if tail and len(tail)==len(state) and all(valid(b,h,i,t) for i,b in zip(state,tail)):
            raw=[]
            for i in rings:
                ring=pool.get_cached_block(h,[i])
                if ring and valid(ring[0],h,i,t):raw.append(ring[0])
            selected=(*full,*tail,*raw)
            boundary=t
    return boundary,tuple((b.block_id,b.block_hash,b.block_hash_num_tokens) for b in selected)

class ActiveSet:
    def __init__(self,pool,block,role,ttl=90,cap=.25,layout=(5,(0,1,2,3))):
        from control_plane.kv_hint_engine import ActiveKVHintEngine
        from control_plane.session_indexer import SessionPrefixIndexer
        from collections import deque
        self.index=SessionPrefixIndexer()
        self.hints=ActiveKVHintEngine(self.index,pin_wait_max_s=ttl)
        self.hints.hint_log=deque(maxlen=128)
        self.layout=layout
        self.pool=pool
        self.role=role
        self.block=block
        self.ttl=ttl
        self.budget=int(len(pool.blocks)*cap)
        self.sessions=OrderedDict()
        self.live=Counter()
        self.retired=OrderedDict()
        self.stats=Counter()
        self.prior=pool.get_new_blocks
        pool.get_new_blocks=self.allocate

    def release(self,sid):
        if sid not in self.sessions:return
        _,_,slots=self.sessions.pop(sid)
        for item in self.hints.on_close(sid):
            for page in item.block_ids:
                if item.action=="AUTO_REMOVE":
                    self.index.blocks.pop(page,None)
                    self.index.block_to_sessions.pop(page,None)
        for k in slots:
            self.live[k]-=1
            if not self.live[k]:
                del self.live[k]
                self.retired[k]=None
        while len(self.retired)>self.budget:self.retired.popitem(last=False)

    def expire(self,now):
        while self.sessions:
            key=next(iter(self.sessions))
            if self.sessions[key][0]>now:break
            self.release(key)
            self.stats["expired"]+=1

    def observe(self,request,params):
        sid=params.get("bw_sid")
        if not sid:return
        now=time.monotonic()
        self.expire(now)
        self.release(sid)
        n,slots=joint(self.pool,request,self.block,self.layout)
        if n and len(slots)<=self.budget:
            bid,h,_=slots[-1]
            token=f"{self.role}-{bid}-{h.hex()}"
            self.index.register_block(token,None,n,"HBM",self.role,layer_type="hybrid",deltanet_ckpt_id=token)
            if not self.index.bind_session_frontier(sid,self.role,"HBM",token):raise RuntimeError("stale HBM anchor")
            hint=self.hints.on_tool_wait(sid,self.ttl)
            if not hint or hint[0].action!="PIN":raise RuntimeError("invalid retention decision")
            for k in slots:self.retired.pop(k,None)
            self.live.update(slots)
            self.sessions[sid]=(now+self.ttl,n,slots)
            while len(self.live)>self.budget:self.release(next(iter(self.sessions)))
        self.stats["joint" if n else "miss"]+=1
        emit("keep",params["transfer_id"],role=self.role,boundary=n,slots=len(slots),
            sessions=len(self.sessions),live=len(self.live),counters=dict(self.stats),
            groups=sorted({int.from_bytes(k[1][-4:],"big") for k in slots}),
            free=self.pool.get_num_free_blocks(),capacity=len(self.pool.blocks))

    def status(self,request,params,local):
        if not params.get("bw_sid"):return
        self.expire(time.monotonic())
        entry=self.sessions.get(params["bw_sid"])
        if not entry:return
        _,n,slots=entry
        complete=all(self.valid(k) for k in slots)
        shared=n//self.pool.hash_block_size<=len(request.block_hashes) and request.block_hashes[n//self.pool.hash_block_size-1]==slots[-1][1][:-4]
        emit("return",params["transfer_id"],role=self.role,boundary=n,complete=complete,shared=shared,local=local)

    def valid(self,k):
        bid,h,n=k
        b=self.pool.blocks[bid]
        return (h is not None and not b.is_null and b.block_hash==h and b.block_hash_num_tokens==n
            and self.pool.cached_block_hash_to_block.contain(h,bid))

    def allocate(self,num_blocks):
        if self.sessions and 0<num_blocks<=self.pool.get_num_free_blocks():
            self.expire(time.monotonic())
            self.priority(num_blocks)
        return self.prior(num_blocks)

    def priority(self,n):
        q=self.pool.free_block_queue
        head=q.fake_free_list_head.next_free_block
        victims=[]
        for _ in range(n):
            if head is None or head is q.fake_free_list_tail:return
            key=(head.block_id,head.block_hash,head.block_hash_num_tokens)
            if key in self.live and self.valid(key):
                if head.ref_cnt!=0:return
                victims.append(head)
            head=head.next_free_block
        if not victims:return
        for sid,(_,_,bundle) in list(self.sessions.items()):
            if not all(self.valid(k) for k in bundle):
                self.release(sid)
                self.stats["invalidated"]+=1
        victims=[b for b in victims if (b.block_id,b.block_hash,b.block_hash_num_tokens) in self.live]
        if not victims:return
        self.stats["at_risk"]+=len(victims)
        safe=[]
        for _ in range(min(256,q.num_free_blocks-n)):
            if head is None or head is q.fake_free_list_tail:break
            key=(head.block_id,head.block_hash,head.block_hash_num_tokens)
            if (head.ref_cnt==0 and not head.is_null and key not in self.live and
                not self.pool.cached_block_hashes_by_block.get(head.block_id) and
                (head.block_hash is None or self.valid(key))):
                safe.append(head)
                if len(safe)==len(victims):break
            head=head.next_free_block
        if not safe:return
        prev=q.num_free_blocks
        saved=victims[:len(safe)]
        for b in (*safe,*saved):q.remove(b)
        q.prepend_n(safe)
        q.append_n(saved)
        if q.num_free_blocks!=prev:raise RuntimeError("free-list accounting")
        self.stats["ordinary_lru"]+=sum(b.block_hash is not None and
            (b.block_id,b.block_hash,b.block_hash_num_tokens) not in self.retired for b in safe)
        self.stats["reclaimed"]+=sum(b.block_hash is not None for b in safe)
        self.stats["protected"]+=len(saved)
