import os
import ctypes as c
import mmap
from .packet_store import placement

def bind_file(fd,size,node):
    if not (type(node) is int and 0<=node<64 and size>0 and size%4096==0 and os.fstat(fd).st_size==size):
        raise ValueError("invalid shared segment")
    lib=c.CDLL("libnuma.so.1",use_errno=True)
    with mmap.mmap(fd,size,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE) as view:
        addr=c.addressof(c.c_char.from_buffer(view))
        nodes=(c.c_ulong*2)(1<<node,0)
        if lib.mbind(c.c_void_p(addr),c.c_ulong(size),2,c.byref(nodes),c.c_ulong(65),0):
            raise OSError(c.get_errno(),"NUMA memory binding")

class BoundStore:
    def __init__(self,store,node,capacity,metadata=19088,master=19089):
        from mooncake.store import ReplicateConfig
        if not (128<=capacity<=16384 and type(node) is int and 0<=node<64):
            raise ValueError("invalid DRAM location")
        size=capacity<<20
        fd=os.memfd_create(f"bw-store-node{node}",os.MFD_CLOEXEC)
        setup=False
        try:
            os.ftruncate(fd,size)
            bind_file(fd,size,node)
            with placement(node):
                rc=store.setup("127.0.0.1",f"http://127.0.0.1:{metadata}/metadata",0,128<<20,"tcp","",f"127.0.0.1:{master}")
                if rc:raise RuntimeError(("setup",rc))
                setup=True
                info=store.mount_segment(f"/proc/self/fd/{fd}",size,0,"tcp","")
            if info.get("ret")!=0 or not info.get("segment_ids"):raise RuntimeError("NUMA segment creation failed")
            self.segment_ids=info["segment_ids"]
            self.store=store
            self.config=ReplicateConfig()
            self.config.preferred_segment=store.get_hostname()
            self.fd=fd
        except BaseException:
            try:
                if setup:store.close()
            except Exception:pass
            finally:os.close(fd)
            raise

    def put(self,key,data):
        return self.store.put(key,data,self.config)

    def batch_put_from(self,keys,addr,sizes):
        return self.store.batch_put_from(keys,addr,sizes,self.config)

    def __getattr__(self,name):
        if name.startswith("_") or name=="store":raise AttributeError(name)
        return getattr(self.store,name)

    def close(self):
        fd,self.fd=self.fd,None
        if fd is not None:
            try:return self.store.close()
            finally:os.close(fd)

