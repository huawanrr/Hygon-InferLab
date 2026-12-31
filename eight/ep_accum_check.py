import json
import os
import sys
import tempfile
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

CASES=((1,1,1,1),(2,2,2,2),(1,3,2,4))

def tensors(torch,sizes,offset):
    rows=sum(sizes)
    col=torch.arange(rows*2048,dtype=torch.int32).reshape(rows,2048)
    base=torch.tensor([256,1,-256,1],dtype=torch.int32)
    src=[(base[(col+j+offset)%4]+((col//2048)*7+offset*5+col%3)*(j==1)).bfloat16() for j in range(4)]
    return src,torch.stack(src).float().sum(0).bfloat16()

def run_shape(torch,manager,rank,sizes,device):
    class Context:
        def _get_comm_group(self,parallel):
            return manager
        def _get_sizes(self,n,group):
            return list(sizes)
    context=Context()
    start=sum(sizes[:rank])
    x=torch.empty((sum(sizes),2048),device=device,dtype=torch.bfloat16)
    def feed(i):
        data,expected=tensors(torch,sizes,i)
        x.copy_(data[rank])
        return expected.narrow(0,start,sizes[rank])
    def check(y,expected):
        if y.dtype!=torch.bfloat16 or y.device!=device or y.shape!=expected.shape:
            raise AssertionError((y.dtype,y.device,y.shape,expected.shape))
        bad=int((y.cpu()!=expected).sum().item())
        if bad:raise AssertionError((rank,sizes,bad))
        return bad
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        first=feed(0)
        for _ in range(2):
            eager=AgRsAll2AllManager.combine(context,x)
            checked=check(eager,first)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            captured=AgRsAll2AllManager.combine(context,x)
        replay=[]
        for step in (1,2):
            expected=feed(step)
            if torch.equal(first,expected):raise AssertionError("replay did not change reference")
            graph.replay()
            replay.append(check(captured,expected))
        stream.synchronize()
        del graph
    return dict(sizes=list(sizes),rows=sizes[rank],eager_mismatches=checked,replay_mismatches=replay)

def run(rank,folder):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    from vllm.distributed.device_communicators import all2all
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm_patches.ep_accum import install
    install(all2all)
    root=Path(folder)
    dist.init_process_group("gloo",init_method=(root/"group").as_uri(),rank=rank,world_size=4,timeout=timedelta(seconds=90))
    comm=None
    try:
        comm=PyNcclCommunicator(dist.group.WORLD,device)
        if comm.disabled:raise RuntimeError("device communicator disabled")
        class Link:
            world_size=4
            rank_in_group=rank
            pynccl_comm=comm
            reduce_scatterv=CudaCommunicator.reduce_scatterv
        results=[run_shape(torch,Link(),rank,s,device) for s in CASES]
        torch.cuda.synchronize(device)
        dist.barrier()
        row=dict(rank=rank,device=torch.cuda.get_device_name(device),version=comm.nccl_version,torch=torch.__version__,cases=results)
        (root/f"{rank}.json").write_text(json.dumps(row,allow_nan=False))
    finally:
        if comm is not None:comm.destroy()
        dist.destroy_process_group()

def main(dest):
    import torch
    import torch.multiprocessing as mp
    if dest.exists():raise FileExistsError(dest)
    if torch.cuda.device_count()!=4:raise RuntimeError("select the four decoder devices")
    with tempfile.TemporaryDirectory(prefix="bw-ep-") as tmp:
        mp.spawn(run,args=(tmp,),nprocs=4,join=True)
        ranks=[json.loads((Path(tmp)/f"{i}.json").read_bytes()) for i in range(4)]
    if [r["rank"] for r in ranks]!=list(range(4)):raise ValueError("missing rank")
    files=[Path(__file__).resolve(),Path(__file__).resolve().parents[1]/"vllm_patches"/"ep_accum.py"]
    evidence=dict(devices=os.getenv("HIP_VISIBLE_DEVICES"),bootstrap="gloo",collective="PyNcclCommunicator",
                  context="fixed sizes and group",hidden=2048,ranks=ranks,
                  sha256={p.relative_to(files[0].parents[1]).as_posix():sha256(p.read_bytes()).hexdigest() for p in files})
    with dest.open("x") as out:json.dump(evidence,out,indent=1,allow_nan=False)
    print("EP_ACCUM_CHECK",len(ranks),len(CASES),flush=True)

if __name__=="__main__":main(Path(sys.argv[1]))
