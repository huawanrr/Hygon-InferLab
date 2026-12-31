import json
import os
import sys
import time
from pathlib import Path
from vllm_patches.packet_store import Packets,placement,pin_node,numa_usage
from mooncake.store import MooncakeDistributedStore
from uuid import uuid4

def run(path,rank,mode):
    store=MooncakeDistributedStore()
    before=numa_usage()
    with placement(pin_node(rank)):
        assert store.setup("127.0.0.1","http://127.0.0.1:19088/metadata",384<<20,96<<20,"tcp","","127.0.0.1:19089")==0
        import ctypes as c
        raw=c.create_string_buffer(10<<20)
        ptr=c.addressof(raw)
        assert store.register_buffer(ptr,len(raw))==0
        parts=[1<<20,2<<20,7<<20]
        addr=[ptr,ptr+parts[0],ptr+parts[0]+parts[1]]
        keys=[uuid4().hex for _ in parts]
        for i,(p,s) in enumerate(zip(addr,parts)):c.memset(p,33+i,s)
        write=store.batch_put_from(keys,addr,parts)
        c.memset(ptr,0,len(raw))
        read=store.batch_get_into(keys,addr,parts)
        print("direct",write,read,flush=True)
        assert all(c.string_at(p,s)==bytes([33+i])*s for i,(p,s) in enumerate(zip(addr,parts)))
        assert store.unregister_buffer(ptr)==0
    sample=numa_usage()
    stats={k:v-before.get(k,0) for k,v in sample.items()}
    print("NUMA",pin_node(rank),stats,flush=True)
    report=dict(rank=rank,node=pin_node(rank),pages=stats,write=write,read=read,packets=[])
    if mode=="gpu":
        import torch
        torch.manual_seed(120)
        groups=[[2],[6],[3],[1],[4],list(range(2,16))]
        restored=[[5],[5],[4],[2],[3],list(range(1,15))]
        views={i:torch.randint(0,256,(20,width+64),dtype=torch.uint8,device="cuda")[:,:width] for i,width in enumerate([184320,163840,524288,2048,4096,5154304])}
        pack=Packets(store,rank,views)
        for rep in range(3):
            tid=uuid4().hex
            diagnostic=rep==0
            original=[views[k][group].clone() for k,group in enumerate(groups)]
            torch.cuda.synchronize()
            start=time.monotonic()
            res=pack.run(("save",tid,tid,7392,groups),True,verify=diagnostic)
            t=time.monotonic()
            for k in views:views[k].zero_()
            torch.cuda.synchronize()
            t2=time.monotonic()
            get=pack.run(("restore",uuid4().hex,tid,7392,restored),False,verify=diagnostic)
            stop=time.monotonic()
            for k,group in enumerate(restored):
                assert torch.equal(original[k],views[k][group]) and not views[k][0].count_nonzero()
                views[k].random_(0,256)
            if not diagnostic:assert all(item["timing"]["verify"]==item["timing"]["hash"]==0. for item in (res,get))
            report["packets"].append(dict(saved=res,loaded=get,put_s=t-start,get_s=stop-t2,postcheck=True))
            print("packet",rep,res["bytes"],res["packets"],t-start,stop-t2,flush=True)
        store.unregister_buffer(pack.base)
    store.close()
    path.write_text(json.dumps(report,indent=2))
    print("packet verified",flush=True)
if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
