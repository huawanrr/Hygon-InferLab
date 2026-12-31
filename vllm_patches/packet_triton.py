import triton
import triton.language as tl

@triton.jit
def _packet(desc,payload,scatter:tl.constexpr,block:tl.constexpr):
    row=tl.program_id(1)
    ix=tl.program_id(0)*block+tl.arange(0,block)
    limit=tl.load(desc+row*3+2).to(tl.int32)
    ptr=tl.load(desc+row*3).to(tl.pointer_type(tl.int32))
    start=tl.load(desc+row*3+1)
    if scatter:
        x=tl.load(payload+start+ix,mask=ix<limit,other=0)
        tl.store(ptr+ix,x,mask=ix<limit)
    else:
        x=tl.load(ptr+ix,mask=ix<limit,other=0)
        tl.store(payload+start+ix,x,mask=ix<limit)

def transfer(desc,stage,scatter):
    import torch
    if stage.numel()%4 or not stage.is_contiguous():raise ValueError("misaligned packet")
    _packet[(64,len(desc))](desc,stage.view(torch.int32),scatter,1024,num_warps=4,num_stages=1)
