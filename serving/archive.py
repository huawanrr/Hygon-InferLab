import time

from vllm_patches.handoff import emit
from vllm_patches.tier import Catalog,marker,archive_bytes


class AgentCatalog(Catalog):
    def __init__(self,pool,page,rank,mtp,capacity,clock=time.monotonic,ttl=1800):
        super().__init__(pool,page,[rank],transactional=True,mtp=mtp)
        self.rank=rank
        self.cap=capacity*4//5
        self.clock=clock
        self.ttl=ttl
        self.charges={}

    def discard(self,tid,origin):
        super().discard(tid,origin)
        if origin not in self.stored:self.charges.pop(origin,None)

    def commit(self,sid,entry,policy):
        super().commit(sid,entry,policy)
        if policy=="save":
            origin=entry[0]
            self.charges[origin]=(archive_bytes(marker(origin,self.rank)),self.clock()+self.ttl)
            self.sweep(origin)

    def sweep(self,tid):
        total=sum(size for size,_ in self.charges.values())
        now=self.clock()
        for sid,(origin,*_) in list(self.saved.items()):
            if origin not in self.charges or origin in self.protected or sid in self.latest:continue
            size,end=self.charges[origin]
            if end>now and (total<=self.cap or origin==tid):continue
            self.saved.pop(sid)
            self.discard(tid,origin)
            total-=size
            emit("archive_retire",tid,rank=self.rank,origin=origin,bytes=size,reason="ttl" if end<=now else "capacity")
