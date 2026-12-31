import multiprocessing as mp
import time, json, sys, socket

def probe(rank, pipe, protocol, hint, isolated):
    if isolated:
        import os
        os.environ["HIP_VISIBLE_DEVICES"]="0,1,2,3" if not rank else "4,5,6,7"
    import torch
    from mooncake.engine import TransferEngine
    torch.cuda.set_device(0 if isolated else rank*4)
    host=socket.gethostbyname(socket.gethostname())
    e=TransferEngine()
    assert e.initialize(host,"P2PHANDSHAKE",protocol,"")==0
    n=16*1024*1024
    expected=torch.randint(256,(n,),generator=torch.Generator().manual_seed(91),dtype=torch.uint8)
    x=expected.cuda() if rank==0 else torch.zeros_like(expected,device='cuda')
    torch.cuda.synchronize()
    assert e.register_memory(x.data_ptr(),n)==0
    if rank:
        pipe.send((f"{host}:{e.get_rpc_port()}",x.data_ptr()))
        pipe.recv()
        ok=torch.equal(x.cpu(),expected)
        pipe.send(ok)
        pipe.recv()
    else:
        addr,ptr=pipe.recv()
        times=[]
        for _ in range(6):
            start=time.monotonic()
            rc=e.transfer_sync_write(addr,x.data_ptr(),ptr,n,hint)
            assert rc==0,rc
            times.append(time.monotonic()-start)
        pipe.send(True)
        ok=pipe.recv()
        pipe.send(True)
        print(json.dumps(dict(protocol=protocol,hint=hint,isolated=isolated,bytes=n,equal=ok,seconds=times,GBps=5*n/sum(times[1:])/1e9)),flush=True)
        assert ok
    e.unregister_memory(x.data_ptr())

if __name__=="__main__":
    ctx=mp.get_context('spawn')
    ps=[ctx.Process(target=probe,args=(rank,pipe,sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '',len(sys.argv)>3)) for rank,pipe in enumerate(ctx.Pipe())]
    for p in ps: p.start()
    for p in ps: p.join(45)
    for p in ps:
        if p.is_alive(): p.kill()
    sys.exit(int(any(p.exitcode!=0 for p in ps)))
