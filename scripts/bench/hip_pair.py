import ctypes as c
import os, sys, json, multiprocessing as mp, time

class Handle(c.Structure):
    _fields_=[("data",c.c_byte*64)]

def check(code):
    if code: raise RuntimeError(f"HIP status {code}")

def peer(role, pipe, split):
    os.environ["HIP_VISIBLE_DEVICES"]=("4,5,6,7" if role else "0,1,2,3") if split else "0,1,2,3,4,5,6,7"
    hip=c.CDLL("/opt/dtk/lib/libamdhip64.so")
    check(hip.hipSetDevice(0 if split else role*4))
    size=16<<20
    dev=c.c_void_p()
    check(hip.hipMalloc(c.byref(dev),size))
    if role:
        check(hip.hipMemset(dev,0,size))
        check(hip.hipDeviceSynchronize())
        handle=Handle()
        check(hip.hipIpcGetMemHandle(c.byref(handle),dev))
        pipe.send_bytes(bytes(handle))
        for i in range(7):
            if not pipe.poll(20): raise TimeoutError
            pipe.recv()
            buf=c.create_string_buffer(size)
            check(hip.hipMemcpy(buf,dev,size,2))
            pipe.send(buf.raw==bytes([i+1])*size)
    else:
        if not pipe.poll(20): raise TimeoutError
        handle=Handle.from_buffer_copy(pipe.recv_bytes())
        dst=c.c_void_p()
        check(hip.hipIpcOpenMemHandle(c.byref(dst),handle,1))
        elapsed=[]
        for i in range(7):
            check(hip.hipMemset(dev,i+1,size))
            check(hip.hipDeviceSynchronize())
            start=time.perf_counter()
            check(hip.hipMemcpy(dst,dev,size,3))
            check(hip.hipDeviceSynchronize())
            elapsed.append(time.perf_counter()-start)
            if i==6: check(hip.hipIpcCloseMemHandle(dst))
            pipe.send(True)
            assert pipe.recv()
        print(json.dumps(dict(split=split,verified=7,bytes=size,seconds=elapsed,GBps=size*6/sum(elapsed[1:])/1e9)),flush=True)
    check(hip.hipFree(dev))

if __name__=="__main__":
    ctx=mp.get_context("spawn")
    ps=[ctx.Process(target=peer,args=(i,p,len(sys.argv)>1)) for i,p in enumerate(ctx.Pipe())]
    for p in ps:p.start()
    for p in ps:p.join(30)
    for p in ps:
        if p.is_alive():p.kill()
    sys.exit(int(any(p.exitcode!=0 for p in ps)))
