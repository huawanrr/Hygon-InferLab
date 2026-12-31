import os,time,json
import torch
import torch.distributed as dist
from vllm_patches.kv_connector_gs.gather_scatter import Qwen4HybridCacheLayout,pack_hybrid_kv_triton,unpack_hybrid_kv_triton,chunk_copy_p2p

rank=int(os.environ["RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl")
src=f"cuda:{rank}"
dst=f"cuda:{rank+4}"
torch.manual_seed(325+rank)
layout=Qwen4HybridCacheLayout()
n=512
q=torch.randn((layout.num_qsa_layers,n,layout.qsa_block_numel),dtype=layout.dtype,device=src)
d=torch.randn((layout.num_deltanet_layers,1,layout.dn_state_numel),dtype=layout.dtype,device=src)
q2=torch.empty_like(q,device=dst)
d2=torch.empty_like(d,device=dst)
ids=torch.arange(n,device=src,dtype=torch.int64)
zero=torch.zeros(1,device=src,dtype=torch.int64)
ids2=ids.to(dst)
zero2=zero.to(dst)
send=torch.empty(layout.total_transfer_numel(n,1),device=src,dtype=layout.dtype)
recv=torch.empty_like(send,device=dst)
x=torch.full((4,8*1024*1024),float(rank),dtype=torch.bfloat16,device=src)
y=torch.empty_like(x)
stream=torch.cuda.Stream(device=src)

def stage(mode):
    dist.barrier()
    torch.cuda.synchronize(src)
    torch.cuda.synchronize(dst)
    start=time.perf_counter()
    pack_hybrid_kv_triton(q,d,ids,zero,send)
    torch.cuda.synchronize(src)
    work=dist.all_to_all_single(y,x,async_op=True)
    if mode=="serial":
        work.wait()
        torch.cuda.synchronize(src)
    with torch.cuda.stream(stream):
        chunk_copy_p2p(recv,send,chunk_bytes=8<<20)
    stream.synchronize()
    torch.cuda.synchronize(dst)
    with torch.cuda.device(dst):
        unpack_hybrid_kv_triton(recv,q2,d2,ids2,zero2)
    work.wait()
    torch.cuda.synchronize(src)
    torch.cuda.synchronize(dst)
    dt=(time.perf_counter()-start)*1000
    if rank==0: print(json.dumps(dict(mode=mode,ms=dt)),flush=True)

stage("warmup")
for i in range(5):
    for mode in (["serial","overlap"] if i%2==0 else ["overlap","serial"]):
        stage(mode)
        time.sleep(.04)
assert torch.equal(q.cpu(),q2.cpu()) and torch.equal(d.cpu(),d2.cpu())
assert all(torch.all(y[i]==i) for i in range(4))
dist.barrier()
print("verified",rank,flush=True)
dist.destroy_process_group()
