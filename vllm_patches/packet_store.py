import ctypes as c
from contextlib import contextmanager
import os
import time
from pathlib import Path

@contextmanager
def placement(node):
    if node is None:
        yield
        return
    numa=c.CDLL("libnuma.so.1",use_errno=True)
    prior=c.c_int()
    mask=(c.c_ulong*2)()
    if not 0<=node<64:raise ValueError(node)
    def check(rc):
        if rc:raise OSError(c.get_errno(),"NUMA memory policy")
    check(numa.get_mempolicy(c.byref(prior),c.byref(mask),65,None,0))
    value=(c.c_ulong*2)(1<<node,0)
    check(numa.set_mempolicy(2,c.byref(value),65))
    try:yield
    finally:check(numa.set_mempolicy(prior.value,c.byref(mask) if any(mask) else None,65))

def numa_usage():
    result={}
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        if "anon=" not in line and "bw-store-node" not in line:continue
        for field in line.split():
            if field.startswith("N") and "=" in field:
                node,pages=field.split("=")
                if node[1:].isdigit():result[node]=result.get(node,0)+int(pages)
    return result

def pin_node(rank):
    src=os.getenv("BW_NUMA","")
    if not src:return None
    nodes=list(map(int,src.removeprefix("bind:").split(",")))
    if len(nodes)!=4:raise ValueError(src)
    return nodes[rank]

def chunk_plan(views,groups,capacity,chunk=262144):
    if capacity%chunk or chunk%4 or len(views)!=len(groups):raise ValueError("bad staging shape")
    ranges=[]
    size=0
    seen=set()
    for g,blocks in enumerate(groups):
        view=views[g]
        if not (view.ndim==2 and view.stride(1)==1 and view.element_size()==1 and view.shape[1]%4==0 and view.stride(0)>=view.shape[1]):raise ValueError("bad KV view")
        for b in blocks:
            if b<=0 or b>=len(view) or (g,b) in seen:raise ValueError(("bad KV row",g,b))
            seen.add((g,b))
            base=view.data_ptr()+b*view.stride(0)
            n=view.shape[1]
            if base%4 or n==0:raise ValueError("misaligned KV view")
            for byte in range(0,n,chunk):
                count=min(n-byte,chunk)
                if size+count>capacity:
                    yield ranges,size
                    size=0
                    ranges=[]
                ranges.append((base+byte,size//4,count//4))
                size+=count
    if size:yield ranges,size

class NodePacer:
    def __init__(self,node,root,rate=24e9):
        if rate<=0:raise ValueError("invalid node cap")
        self.rate=rate
        self.path=Path(root)/f"copy-slot-{node}"

    def reserve(self,size):
        import fcntl
        import struct
        if not 0<size<=1<<30:raise ValueError("packet size")
        with self.path.open("a+b") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.seek(0)
            raw=f.read()
            now=time.monotonic()
            due=struct.unpack("d",raw)[0] if len(raw)==8 else now
            due=max(now,min(due,now+.1))
            f.truncate(0)
            f.write(struct.pack("d",due+size/self.rate))
            f.flush()
        pause=due-time.monotonic()
        if pause>0:time.sleep(pause)
        return max(0.,pause)

class Packets:
    def __init__(self,store,rank,views):
        import torch
        from .packet_triton import transfer
        self.transfer=transfer
        self.views=views
        self.rank=rank
        self.store=store
        self.capacity=int(os.getenv("BW_STAGING_MIB","192"))<<20
        self.fragment=16<<20
        self.node=pin_node(rank)
        self.pacer=NodePacer(self.node,os.environ["BW_FEEDBACK"]) if self.node is not None and os.getenv("BW_FEEDBACK") else None
        self.objects={}
        self.buffers={}
        self.gpu=torch.empty(self.capacity,dtype=torch.uint8,device=views[0].device)
        with placement(self.node):
            self.cpu=torch.empty(self.capacity,dtype=torch.uint8,pin_memory=True)
            self.cpu.zero_()
        self.base=self.cpu.data_ptr()
        self.buf=memoryview(self.cpu.numpy())
        if self.store.register_buffer(self.base,self.capacity)!=0:raise RuntimeError("store registration failed")

    def run(self,task,save,prefetched=None,verify=True,source_views=None):
        import torch
        if verify:from blake3 import blake3
        _,tid,origin,n,blocks=task[:5]
        shape=[len(group) for group in blocks]
        saved=[]
        if not save:
            expected,layout,previous=self.objects[origin]
            if expected!=n or layout!=shape:raise RuntimeError("stale store layout")
        total=0
        objects=0
        all_keys=[]
        timing=dict(pack=0.,storage=0.,hash=0.,verify=0.,spacing=0.)
        if source_views is not None and not save:raise ValueError("read-only snapshots")
        for step,(items,size) in enumerate(chunk_plan(source_views if source_views is not None else self.views,blocks,self.capacity)):
            if save and self.pacer:timing["spacing"]+=self.pacer.reserve(size)
            start=time.monotonic()
            desc=torch.tensor(items,dtype=torch.int64,device=self.gpu.device)
            stage=self.gpu.narrow(0,0,size)
            host=self.cpu.narrow(0,0,size)
            if save:
                self.transfer(desc,stage,False)
                host.copy_(stage)
            timing["pack"]+=time.monotonic()-start
            addr=[self.base+i for i in range(0,size,self.fragment)]
            sizes=[min(size-i,self.fragment) for i in range(0,size,self.fragment)]
            keys=[f"p-{origin}-{self.rank}-{step}-{k}" for k in range(len(addr))]
            t=time.monotonic()
            all_keys.extend(keys)
            if save:rc=self.store.batch_put_from(keys,addr,sizes)
            elif prefetched:
                for key,address,length in zip(keys,addr,sizes):
                    raw=prefetched[key]
                    if len(raw)!=length:raise ValueError("bad prefetched length")
                    c.memmove(address,raw,length)
                rc=sizes
            else:rc=self.store.batch_get_into(keys,addr,sizes)
            timing["storage"]+=time.monotonic()-t
            if list(rc)!=([0]*len(sizes) if save else sizes):
                raise RuntimeError(("bad store completion",rc,sizes))
            digest=None
            if verify:
                t=time.monotonic()
                digest=blake3(self.buf[:size]).digest()
                timing["hash"]+=time.monotonic()-t
            if save:saved.append((size,digest))
            else:
                if previous[step][0]!=size or verify and previous[step][1]!=digest:raise ValueError("packet digest mismatch")
                if self.pacer:timing["spacing"]+=self.pacer.reserve(size)
                t=time.monotonic()
                stage.copy_(host,non_blocking=True)
                self.transfer(desc,stage,True)
                torch.cuda.current_stream(stage.device).synchronize()
                timing["pack"]+=time.monotonic()-t
                if verify:
                    t=time.monotonic()
                    stage.zero_()
                    self.transfer(desc,stage,False)
                    host.copy_(stage)
                    if blake3(self.buf[:size]).digest()!=digest:raise ValueError("HBM restore mismatch")
                    timing["verify"]+=time.monotonic()-t
            total+=size
            objects+=len(sizes)
        if not total:raise ValueError("empty packet")
        if save:
            self.objects[tid]=(n,shape,saved)
            self.buffers[tid]=all_keys
        elif len(previous)!=step+1:raise ValueError("missing packet")
        return dict(bytes=total,objects=objects,packets=step+1,groups=shape,timing=timing,numa=self.node,verified=verify,node_budget_GBps=self.pacer.rate/1e9 if self.pacer else None)
