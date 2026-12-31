import ctypes as c
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from .local_ipc import check,Handle,validate_extent

@triton.jit
def _gather(ids,ptrs,out,n,rows:tl.constexpr,part:tl.constexpr,dim:tl.constexpr,step:tl.constexpr):
    rr=tl.program_id(0)*step+tl.arange(0,step)
    cc=tl.arange(0,dim)
    rid=tl.load(ids+rr,mask=rr<n,other=0).to(tl.int64)
    valid=(rr<n)&(rid>=0)&(rid<rows)
    rid=tl.where(valid,rid,0)
    src=rid//part
    off=rid-src*part
    addresses=tl.load(ptrs+src).to(tl.pointer_type(tl.bfloat16))
    values=tl.load(addresses[:,None]+off[:,None]*dim+cc[None,:],mask=valid[:,None],other=0.)
    tl.store(out+rr[:,None]*dim+cc[None,:],values,mask=(rr<n)[:,None])

class Peers:
    def __init__(self,weight,rows,part,group):
        self.weight=weight
        self.rank=dist.get_rank(group)
        self.size=dist.get_world_size(group)
        self.dim=weight.shape[1]
        self.rows=rows
        self.part=part
        self.ptr=weight.data_ptr()
        if not (self.size==4 and part*3<rows<=part*4 and self.dim==128 and weight.shape[0]>=part
                and weight.is_contiguous() and weight.is_cuda and weight.dtype==torch.bfloat16):
            raise ValueError("Expected four contiguous BF16 shards with row width 128")
        hip=c.CDLL("/opt/dtk/lib/libamdhip64.so")
        base=c.c_void_p()
        length=c.c_size_t()
        check(hip.hipMemGetAddressRange(c.byref(base),c.byref(length),c.c_void_p(self.ptr)))
        size=weight.numel()*weight.element_size()
        validate_extent(self.ptr,size,base.value,length.value)
        h=Handle()
        check(hip.hipIpcGetMemHandle(c.byref(h),base))
        own=(bytes(h),self.ptr-base.value,size,self.rows,self.part,self.dim,self.rank)
        records=[None]*self.size
        torch.cuda.synchronize(weight.device)
        dist.all_gather_object(records,own,group=group)
        table=[]
        self.imports=[]
        for idx,(blob,off,extent,count,stride,width,rank) in enumerate(records):
            if (extent,count,stride,width,rank)!=(size,rows,part,self.dim,idx):raise ValueError("Incompatible PLE region")
            if idx==self.rank:
                table.append(self.ptr)
            else:
                other=c.c_void_p()
                check(hip.hipIpcOpenMemHandle(c.byref(other),Handle.from_buffer_copy(blob),1))
                self.imports.append(other)
                table.append(other.value+off)
        self.ptrs=torch.tensor(table,dtype=torch.int64,device=weight.device)
        dist.barrier(group=group)

    def __call__(self,ids):
        if ids.device!=self.weight.device or ids.dtype not in (torch.long,torch.int32) or self.ptr!=self.weight.data_ptr():
            raise RuntimeError("Invalid PLE placement")
        values=torch.empty((*ids.shape,self.dim),device=ids.device,dtype=self.weight.dtype)
        n=ids.numel()
        if n:
            _gather[(triton.cdiv(n,8),)](ids.contiguous(),self.ptrs,values,n,self.rows,self.part,self.dim,8,num_warps=4)
        return values

def install(module):
    from vllm.distributed.parallel_state import get_dp_group
    cls=module.PLEVocabParallelEmbedding
    original=cls.__init__
    def init_shard(self,num_embeddings,embedding_dim,*args,**kwargs):
        group=get_dp_group()
        if group.world_size!=4 or num_embeddings%512 or embedding_dim!=128:
            raise ValueError(("Unsupported PLE table",group.world_size,num_embeddings,embedding_dim))
        part=num_embeddings//4
        original(self,part,embedding_dim,*args,**kwargs)
        if self.tp_size!=1 or self.params_dtype!=torch.bfloat16 or self.weight.shape[0]<part:
            raise ValueError("Expected TP1 with BF16 weights")
        self.org_vocab_size=num_embeddings
        self.bw_part=part
        self.bw_rank=group.rank_in_group
        self.bw_group=group.cpu_group
        self.bw_seen={}
        self.bw_rows=0
        self.bw_ready=None
        print("BW_PLE_PART",self.bw_rank,num_embeddings,part,self.weight.numel()*self.weight.element_size(),flush=True)

    def load_shard(self,param,loaded_weight,checkpoint_start=None):
        piece=self.org_vocab_size//128
        if (checkpoint_start is None or not 0<=checkpoint_start<self.org_vocab_size or checkpoint_start%piece
            or loaded_weight.shape!=(piece,self.embedding_dim) or checkpoint_start in self.bw_seen):
            raise ValueError(("Unexpected PLE checkpoint",checkpoint_start,loaded_weight.shape,piece))
        lo=self.bw_rank*self.bw_part
        self.bw_rows+=module.copy_ple_embedding_shard_(param,loaded_weight,
            checkpoint_start=checkpoint_start,tp_start=lo,tp_end=lo+self.bw_part)
        samples=[0,piece//2,piece-1]
        self.bw_seen[checkpoint_start]=loaded_weight[samples].to(device="cpu",dtype=param.dtype).clone()
        if len(self.bw_seen)==128:
            if self.bw_rows!=self.bw_part:raise ValueError(("missing PLE rows",self.bw_rows,self.bw_part))
            self.bw_ready=Peers(param,self.org_vocab_size,self.bw_part,self.bw_group)
            ids=[start+j for start in self.bw_seen for j in samples]
            expected=torch.cat(list(self.bw_seen.values()),dim=0)
            actual=self.bw_ready(torch.tensor(ids,device=param.device)).cpu()
            if not torch.equal(actual.view(torch.int16),expected.view(torch.int16)):raise ValueError("PLE peer verification failed")
            print("BW_PLE_PEERS_OK",self.bw_rank,self.bw_rows,len(ids),len(self.bw_ready.imports),flush=True)

    def forward(self,input_):
        if self.bw_ready is None:raise RuntimeError("Incomplete sharded PLE table")
        return self.bw_ready(input_)

    cls.__init__=init_shard
    cls.weight_loader=load_shard
    cls.forward=forward
