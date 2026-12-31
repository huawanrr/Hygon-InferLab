import os
import json
import time
import ctypes as c
from pathlib import Path
import torch
import triton
import triton.language as tl
from .local_ipc import Handle,check,validate_extent
from .hetero_layout import describe,compile_plan
from .handoff import emit

@triton.jit
def _segments(ptrs,width:tl.constexpr,rows:tl.constexpr,ss:tl.constexpr,ds:tl.constexpr,
              check_only:tl.constexpr,errors,block:tl.constexpr):
    _segment_body(ptrs,width,rows,ss,ds,check_only,errors,block)

@triton.jit(do_not_specialize=["rows"])
def _partial(ptrs,width:tl.constexpr,rows,ss:tl.constexpr,ds:tl.constexpr,
             check_only:tl.constexpr,errors,block:tl.constexpr):
    _segment_body(ptrs,width,rows,ss,ds,check_only,errors,block)

@triton.jit
def _segment_body(ptrs,width:tl.constexpr,rows,ss:tl.constexpr,ds:tl.constexpr,
                  check_only:tl.constexpr,errors,block:tl.constexpr):
    group=tl.program_id(1)
    idx=tl.program_id(0)*block+tl.arange(0,block)
    valid=idx<width*rows
    row=idx//width
    col=idx%width
    src=tl.load(ptrs+group*2).to(tl.pointer_type(tl.int32))
    dst=tl.load(ptrs+group*2+1).to(tl.pointer_type(tl.int32))
    payload=tl.load(src+row*ss+col,mask=valid,other=0)
    if check_only:
        copied=tl.load(dst+row*ds+col,mask=valid,other=0)
        bad=tl.sum((payload!=copied).to(tl.int32),0)
        if bad>0:tl.atomic_add(errors,bad)
    else:
        tl.store(dst+row*ds+col,payload,mask=valid)

from .publication import publish

class CacheMapping:
    def __init__(self,config,views,producer,rank,directory):
        self.layout,self.storage=describe(config,views)
        self.rank=rank
        self.root=directory
        self.hip=c.CDLL("/opt/dtk/lib/libamdhip64.so")
        self.base=self.storage.data_ptr()
        self.mapped=[]
        self.exporters=[]
        self.checked=False
        for k in ("gdn","ple","kv","raw","index"):
            print("BW_SHAPE",rank,k,next(x for x in self.layout["layer"].values() if x["kind"]==k),flush=True)
        print("BW_HET_LAYOUT",rank,self.layout["blocks"],self.layout["capacity"],flush=True)
        if producer:
            address=c.c_void_p()
            length=c.c_size_t()
            check(self.hip.hipMemGetAddressRange(c.byref(address),c.byref(length),c.c_void_p(self.base)))
            validate_extent(self.base,self.storage.nbytes(),address.value,length.value)
            handle=Handle()
            check(self.hip.hipIpcGetMemHandle(c.byref(handle),address))
            publish(directory/f"p{rank}.region",dict(layout=self.layout,blob=bytes(handle).hex(),
                shift=self.base-address.value,pid=os.getpid()))
        else:
            publish(directory/f"d{rank}.layout",dict(block=self.layout["block"],pid=os.getpid()))

    def connect(self):
        for rank in range(4):
            data=json.loads((self.root/f"p{rank}.region").read_bytes())
            if rank==0:self.source=data["layout"]
            elif self.source!=data["layout"]:raise ValueError("different producer layouts")
            p=c.c_void_p()
            check(self.hip.hipIpcOpenMemHandle(c.byref(p),Handle.from_buffer_copy(bytes.fromhex(data["blob"])),1))
            self.mapped.append(p.value+data["shift"])
            self.exporters.append(data["pid"])
        print("BW_HET_MAPPED",self.rank,len(self.mapped),flush=True)

    def receive(self,tid,lease,dest,count):
        if not self.mapped:self.connect()
        if len(self.mapped)!=4:raise RuntimeError("missing producer rank")
        for pid in self.exporters:os.kill(pid,0)
        start=time.monotonic()
        ops,total=compile_plan(self.source,self.layout,lease["blocks"],dest,lease["n"],count)
        device=self.storage.device
        errors=torch.zeros(1,device=device,dtype=torch.int32)
        verify=not self.checked or lease.get("verify")
        ready=[(k,torch.tensor([(self.mapped[r]+s,self.base+d) for r,s,d in items],
                        device=device,dtype=torch.int64)) for k,items in ops.items()]
        packed=time.monotonic()
        for test in ([False,True] if verify else [False]):
            for (w,n,ss,ds),ptrs in ready:
                _segments[(triton.cdiv(w*n,1024),ptrs.shape[0])](ptrs,w//4,n,ss//4,ds//4,test,errors,256,
                    num_warps=4,num_stages=1)
        torch.cuda.current_stream().synchronize()
        if verify and int(errors.item()):raise RuntimeError("heterogeneous IPC verification failed")
        self.checked=True
        stop=time.monotonic()
        emit("hetero",tid,dp_rank=self.rank,n=lease["n"],external=count,groups=[len(g) for g in dest],
             bytes=total,segments=sum(map(len,ops.values())),plans=len(ops),pack=packed-start,move=stop-packed,verified=bool(verify))
