import triton
import triton.language as tl

@triton.jit
def _choose(x,visible,idx,stride:tl.constexpr,k:tl.constexpr,tile:tl.constexpr):
    row=tl.program_id(0)
    length=tl.load(visible+row)
    slot=tl.arange(0,k)
    ptr=idx+row*k
    if length<=k:
        tl.store(ptr+slot,tl.where(slot<length,slot,-1))
    else:
        chosen=tl.load(ptr+slot)
        values=tl.load(x+row*stride+chosen)
        cutoff=tl.min(values,0)
        needed=tl.sum((values==cutoff).to(tl.int32),0)
        count=0
        for start in range(0,length,tile):
            offset=start+tl.arange(0,tile)
            scores=tl.load(x+row*stride+offset,mask=offset<length,other=-float("inf"))
            ties=(scores==cutoff).to(tl.int32)
            chosen_ties=tl.cumsum(ties,0)<=needed
            take=(offset<length)&((scores>cutoff)|((scores==cutoff)&chosen_ties))
            order=tl.cumsum(take.to(tl.int32),0)+count-1
            tl.store(ptr+order,offset,mask=take&(order<k))
            needed-=tl.sum(ties,0)
            count+=tl.sum(take.to(tl.int32),0)

def canonical(x,length,out):
    rows,k=out.shape
    if k!=512 or not out.is_contiguous() or x.stride(1)!=1 or not length.is_contiguous():raise ValueError("unsupported QSA shape")
    if rows:_choose[(rows,)](x,length,out,x.stride(0),k,1024,num_warps=4,num_stages=1)
