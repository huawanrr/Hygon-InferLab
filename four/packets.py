import random
import ctypes as c, multiprocessing as mp, os, tempfile
from vllm_patches.local_ipc import LocalIPC,check

class Buffer:
    def __init__(self,lib,n):
        self.ptr=c.c_void_p()
        check(lib.hipMalloc(c.byref(self.ptr),n+4096))
        self.n=n
    def data_ptr(self): return self.ptr.value+4096
    def nbytes(self): return self.n

def worker(rank,path,pipe):
    os.environ["HIP_VISIBLE_DEVICES"]="2,3" if rank else "0,1"
    hip=c.CDLL("/opt/dtk/lib/libamdhip64.so")
    check(hip.hipSetDevice(int(os.environ["BW_LANE"])))
    n=8<<20
    buf=Buffer(hip,n)
    ipc=LocalIPC(path,0,buf,"local",bool(rank))
    p=buf.data_ptr()
    rng=random.Random(803)
    chunks=[(rng.randrange(n//4096)*4096,i*8192,4096) for i in range(512)]
    if rank:
        check(hip.hipMemset(c.c_void_p(p),0,n))
        check(hip.hipDeviceSynchronize())
        pipe.send(p)
        for j in (41,93):
            if not pipe.poll(15): raise TimeoutError
            assert pipe.recv()==j
            dest=c.create_string_buffer(n)
            check(hip.hipMemcpy(dest,c.c_void_p(p),n,2))
            assert dest.raw==bytes([j])*(n//2)+bytes(n//4)+bytes([j])*(n//4)
            pipe.send(True)
        assert pipe.poll(15) and pipe.recv()
        dest=c.create_string_buffer(n)
        check(hip.hipMemcpy(dest,c.c_void_p(p),n,2))
        expected=bytearray(bytes([93])*(n//2)+bytes(n//4)+bytes([93])*(n//4))
        x=rng.randbytes(n)
        for a,b,m in chunks: expected[b:b+m]=x[a:a+m]
        assert dest.raw==expected
        pipe.send(True)
        assert pipe.poll(15) and pipe.recv()
        x=rng.randbytes(n)
        for a,b,m in chunks: expected[b:b+m]=x[a:a+m]
        check(hip.hipMemcpy(dest,c.c_void_p(p),n,2))
        assert dest.raw==expected
        pipe.send(True)
    else:
        if not pipe.poll(15): raise TimeoutError
        dest=pipe.recv()
        for j in (41,93):
            check(hip.hipMemset(c.c_void_p(p),j,n))
            check(hip.hipDeviceSynchronize())
            ipc.copy("local",[p,p+n//4,p+n//2],[dest,dest+n//4,dest+3*n//4],[n//4]*3)
            pipe.send(j)
            assert pipe.poll(15) and pipe.recv()
        x=c.create_string_buffer(rng.randbytes(n))
        check(hip.hipMemcpy(c.c_void_p(p),x,n,1))
        ipc.copy("local",[p+a for a,b,m in chunks],[dest+b for a,b,m in chunks],[m for a,b,m in chunks])
        pipe.send(True)
        assert pipe.poll(15) and pipe.recv()
        from concurrent.futures import ThreadPoolExecutor
        def batch(i):
            part=chunks[i::4]
            ipc.copy("local",[p+a for a,b,m in part],[dest+b for a,b,m in part],[m for a,b,m in part])
        x=c.create_string_buffer(rng.randbytes(n))
        check(hip.hipMemcpy(c.c_void_p(p),x,n,1))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(batch,range(4)))
        pipe.send(True)
        assert pipe.poll(15) and pipe.recv()
        print("PACKET_PASS",flush=True)

if __name__=="__main__":
    ctx=mp.get_context("spawn")
    path=tempfile.mkdtemp(dir="/dev/shm")
    ps=[ctx.Process(target=worker,args=(i,path,pipe)) for i,pipe in enumerate(ctx.Pipe())]
    for p in ps:p.start()
    for p in ps:p.join(30)
    assert all(p.exitcode==0 for p in ps)
