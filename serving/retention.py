import time
from collections import OrderedDict
from vllm_patches.keep import joint
from vllm_patches.handoff import emit


class ProtectedPrefixes:
    def __init__(self,pool,page,layout,side,ttl=90,portion=.1,clock=time.monotonic):
        self.pool=pool
        self.page=page
        self.layout=layout
        self.side=side
        self.ttl=ttl
        self.clock=clock
        self.cap=int(len(pool.blocks)*portion)
        self.reserve=max(8,int(len(pool.blocks)*.2))
        self.entries=OrderedDict()
        self.used=0

    def release(self,sid,reason):
        entry=self.entries.pop(sid,None)
        if not entry:return
        expiry,tid,n,pages=entry
        self.pool.free_blocks(pages)
        self.used-=len(pages)
        emit("protect_release",tid,side=self.side,n=n,pages=len(pages),reason=reason,used=self.used)

    def sweep(self,needed=0,reset=False):
        now=self.clock()
        while self.entries:
            sid=next(iter(self.entries))
            if reset:why="reset"
            elif self.entries[sid][0]<=now:why="ttl"
            elif self.used+needed>self.cap:why="budget"
            elif self.pool.get_num_free_blocks()-needed<=self.reserve:why="pressure"
            else:break
            self.release(sid,why)

    def protect(self,req,p):
        sid,tid=p["bw_sid"],p["transfer_id"]
        self.release(sid,"replace")
        if p.get("bw_park"):return
        k,slots=joint(self.pool,req,self.page,self.layout)
        pages=[self.pool.blocks[v[0]] for v in slots]
        n=k
        group=self.layout[0]
        end=min(req.num_computed_tokens,req.num_prompt_tokens,len(req.block_hashes)*self.pool.hash_block_size)
        if self.side=="D":
            for length in range(k+self.page,end+1,self.page):
                h=req.block_hashes[length//self.pool.hash_block_size-1]
                hit=self.pool.get_cached_block(h,[group])
                if not hit:break
                b=hit[0]
                if (b.is_null or b.block_hash_num_tokens!=length or b.block_hash!=h+group.to_bytes(4,"big")
                        or not self.pool.cached_block_hash_to_block.contain(b.block_hash,b.block_id)):break
                pages.append(b)
                n=length
        count=len(pages)
        if not count or count>self.cap or count!=len({b.block_id for b in pages}):return
        self.sweep(count)
        if self.pool.get_num_free_blocks()-count<=self.reserve:return
        self.pool.touch(pages)
        self.entries[sid]=(self.clock()+self.ttl,tid,n,pages)
        self.used+=count
        emit("protect",tid,side=self.side,n=n,joint=k,pages=count,used=self.used,cap=self.cap)

    def unpark(self,req,p):
        sid=p.get("bw_sid")
        if sid and sid in self.entries:
            _,origin,n,pages=self.entries[sid]
            matched=sum(1 for b in pages if b.block_hash_num_tokens and
                b.block_hash_num_tokens//self.pool.hash_block_size<=len(req.block_hashes)
                and b.block_hash[:-4]==req.block_hashes[b.block_hash_num_tokens//self.pool.hash_block_size-1])
            emit("protected_return",p["transfer_id"],side=self.side,origin=origin,n=n,pages=len(pages),matched=matched)
            self.release(sid,"return")


def evict_parked(pool,req,catalog,rank):
    from vllm_patches.tier import marker,archive_bytes
    p=req.kv_transfer_params or {}
    tid=p.get("transfer_id")
    if not (p.get("bw_park") and p.get("bw_normal_finish")):return
    entry=catalog.saved.get(p["bw_sid"])
    if not entry or entry[0]!=tid or not archive_bytes(marker(tid,rank)):return
    _,n,expected,rows=entry
    if catalog.identity(req,n)!=expected:return
    evict=set()
    for group,row in enumerate(rows):
        for i in row:
            b=pool.blocks[i]
            if b.is_null or b.ref_cnt or b.block_hash is None or pool.cached_block_hashes_by_block.get(i):continue
            length=b.block_hash_num_tokens or 0
            if not 0<length<=n or length%pool.hash_block_size:continue
            h=req.block_hashes[length//pool.hash_block_size-1]+group.to_bytes(4,"big")
            if h==b.block_hash and pool.cached_block_hash_to_block.contain(h,i):evict.add(i)
    if evict:pool.evict_blocks(evict)
    emit("agent_park",tid,removed=len(evict),rank=rank,n=n)
