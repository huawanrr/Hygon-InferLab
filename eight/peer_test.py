import time
import socket
import os
import json
import sys
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm_patches.shard_ple import Peers

def exercise(rank,folder,url):
    torch.cuda.set_device(rank)
    root=Path(folder)
    print("PEER_DEVICE",rank,torch.cuda.get_device_properties(rank),flush=True)
    dist.init_process_group("gloo",init_method=url,rank=rank,world_size=4,timeout=timedelta(seconds=180))
    try:
        part=65536
        device=torch.device("cuda",rank)
        table=torch.arange(part*128,device=device).remainder_(127).add_(rank*128).view(part,128).to(torch.bfloat16)
        lookup=Peers(table,part*4,part,dist.group.WORLD)
        report=[]
        for batch in (1,16,128,4096):
            gen=torch.Generator(device="cpu").manual_seed(10+rank)
            ids=torch.randint(0,4*part,(batch,16),generator=gen)
            ids[0]=torch.tensor([-1,4*part,0,part-1,part,part+1,part*2-1,part*2,part*3-1,part*3,part*4-1,0,2,3,7,12])
            ref=((ids.remainder(part)[:,:,None]*128+torch.arange(128))%127+(ids//part)[:,:,None]*128)
            ref=ref.masked_fill((ids.lt(0)|ids.ge(part*4))[:,:,None],0).to(torch.bfloat16)
            x=ids.to(device)
            y=lookup(x).cpu()
            mismatches=(y.view(torch.int16)!=ref.view(torch.int16)).sum().item()
            if mismatches:raise RuntimeError((rank,batch,mismatches))
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    output=lookup(x)
                graph.replay()
                stream.synchronize()
                start=time.perf_counter()
                for i in range(100):graph.replay()
                stream.synchronize()
                latency=1e4*(time.perf_counter()-start)
                if not torch.equal(output.cpu(),ref):raise RuntimeError("graph mismatch")
                x.copy_(ids.flip(1))
                graph.replay()
                stream.synchronize()
                if not torch.equal(output.cpu(),ref.flip(1)):raise RuntimeError("graph input reuse")
                begin=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(100):graph.replay()
                end.record()
                end.synchronize()
                gpu_us=begin.elapsed_time(end)*10

            report.append(dict(rank=rank,batch=batch,rows=x.numel(),mismatches=mismatches,us=latency,gpu_us=gpu_us))
        (root/f"peer{rank}.json").write_text(json.dumps(report,indent=2))
        dist.barrier()
        print("PEER_OK",rank,report,flush=True)
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    folder=Path(sys.argv[1])
    folder.mkdir()
    os.environ["GLOO_SOCKET_IFNAME"]="lo"
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        url=f"tcp://127.0.0.1:{s.getsockname()[1]}"
    mp.spawn(exercise,args=(str(folder),url),nprocs=4,join=True)
    assert len(list(folder.glob("peer*.json")))==4
    (folder/"done").touch()
