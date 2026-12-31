import ctypes as c
import os
import hashlib
import json
import socket
import struct
import threading
import time
from pathlib import Path

class Handle(c.Structure):
    _fields_=[("data",c.c_byte*64)]

def check(rc):
    if rc:
        raise RuntimeError(f"HIP IPC status {rc}")

def validate_extent(address,length,base,limit):
    if length<=0 or address<base or address+length>base+limit:
        raise ValueError("invalid KV extent")

def packet(items):
    out=[]
    for source,target,size in items:
        if out and out[-1][0]+out[-1][2]==source and out[-1][1]+out[-1][2]==target:
            a,b,n=out[-1]
            out[-1]=(a,b,n+size)
        else:
            out.append((source,target,size))
    return out

class LocalIPC:
    def __init__(self,directory,rank,storage,session,receiver):
        d=Path(directory)
        info=d.stat()
        if info.st_uid!=os.getuid() or info.st_mode&0o077:
            raise PermissionError("IPC requires an owner-only directory")
        self.path=str(d/f"rank{rank}")
        self.hip=c.CDLL("/opt/dtk/lib/libamdhip64.so")
        self.lock=threading.Lock()
        self.storage=storage
        self.base=storage.data_ptr()
        self.size=storage.nbytes()
        self.session=session
        self.mapped=None
        self.local=threading.local()
        self.rank=rank
        self.async_enabled=os.environ.get("BW_ASYNC","0")=="1"
        self.device=c.c_int()
        check(self.hip.hipGetDevice(c.byref(self.device)))
        self.verified=False
        self.fences={}
        self.sent={}
        if receiver:
            self.device=c.c_int()
            check(self.hip.hipGetDevice(c.byref(self.device)))
            address=c.c_void_p()
            length=c.c_size_t()
            check(self.hip.hipMemGetAddressRange(c.byref(address),c.byref(length),c.c_void_p(self.base)))
            validate_extent(self.base,self.size,address.value,length.value)
            h=Handle()
            check(self.hip.hipIpcGetMemHandle(c.byref(h),address))
            self.meta=struct.pack("!QQQ64s",self.base,self.size,self.base-address.value,bytes(h))+session.encode()
            self.server=socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET)
            self.server.bind(self.path)
            self.server.listen(2)
            threading.Thread(target=self.publish,daemon=True).start()

    def digest(self,regions):
        digest=hashlib.sha256()
        for a,n in regions:
            validate_extent(a,n,self.base,self.size)
            for k in range(0,n,4194304):
                m=min(n-k,4194304)
                x=c.create_string_buffer(m)
                check(self.hip.hipMemcpy(x,c.c_void_p(a+k),c.c_size_t(m),2))
                digest.update(x.raw)
        return digest.digest()

    def publish(self):
        check(self.hip.hipSetDevice(self.device.value))
        while True:
            conn,_=self.server.accept()
            with conn:
                if struct.unpack("3i",conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]==os.getuid():
                    try:
                        conn.settimeout(10)
                        msg=conn.recv(65536)
                        if msg==b"hello":
                            conn.sendall(self.meta)
                        elif msg.startswith(b"verify "):
                            conn.sendall(self.digest(json.loads(msg[7:])))
                    except (OSError,ValueError,RuntimeError): pass

    def connect(self,session):
        with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as sock:
            sock.settimeout(5)
            sock.connect(self.path)
            sock.sendall(b"hello")
            data=sock.recv(512)
        if data[88:].decode()!=session:
            raise ValueError("mismatched Mooncake session")
        self.remote,self.capacity,offset,handle=struct.unpack("!QQQ64s",data[:88])
        ptr=c.c_void_p()
        check(self.hip.hipIpcOpenMemHandle(c.byref(ptr),Handle.from_buffer_copy(handle),1))
        self.peer=session
        self.mapped=ptr.value+offset

    def ready(self,requests):
        items=[(rid,tid) for rid,(tid,blocks) in requests.items() if blocks and tid.startswith("a")]
        if not items or not self.async_enabled:return
        import torch
        fence=torch.cuda.Event()
        fence.record(torch.cuda.current_stream(self.device.value))
        for rid,tid in items:
            self.sent[rid]=tid
            self.fences[tid]=fence

    def released(self,requests):
        for rid in requests or ():
            tid=self.sent.pop(rid,None)
            if tid:self.fences.pop(tid,None)

    def enqueue(self,merged,fences):
        import torch
        if not fences:raise ValueError("producer dependency required")
        if not hasattr(self.local,"stream"):
            self.local.stream=torch.cuda.Stream(device=self.device.value)
        stream=self.local.stream
        try:
            for event in fences:stream.wait_event(event)
            begin=torch.cuda.Event(enable_timing=True)
            done=torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            for a,b,n in merged:
                check(self.hip.hipMemcpyAsync(c.c_void_p(self.mapped+b-self.remote),c.c_void_p(a),c.c_size_t(n),3,c.c_void_p(stream.cuda_stream)))
            done.record(stream)
            return begin,done
        except BaseException:
            stream.synchronize()
            raise

    def stage(self,session,sources,targets,lengths):
        start=time.monotonic()
        check(self.hip.hipSetDevice(self.device.value))
        if self.mapped is None:
            with self.lock:
                if self.mapped is None:self.connect(session)
        ready=time.monotonic()
        if session!=self.peer or not len(sources)==len(targets)==len(lengths):raise ValueError("invalid IPC stage")
        for a,b,n in zip(sources,targets,lengths):
            validate_extent(a,n,self.base,self.size)
            validate_extent(b,n,self.remote,self.capacity)
        merged=packet(zip(sources,targets,lengths))
        launch=time.monotonic()
        fences=[self.fences[k] for k in sources.ids]
        begin,done=self.enqueue(merged,fences)
        return done,(start,ready,launch,merged,begin,done,fences)

    def complete(self,payload):
        start,ready,launch,merged,begin,done,fences=payload
        if not done.query():raise RuntimeError("premature HIP acknowledgment")
        stop=time.monotonic()
        if not self.verified:
            with self.lock:
                if not self.verified:
                    self.verify(merged)
                    print("IPC_VERIFIED",sum(n for _,_,n in merged),flush=True)
        self.local.timing=dict(begin=start,lock=ready-start,copy=stop-launch,end=time.monotonic(),
            async_mode=True,device_ms=begin.elapsed_time(done),fences=len(fences))
        return stop-launch

    def execute(self,merged,asynchronous):
        if asynchronous:
            import torch
            producer=torch.cuda.current_stream(self.device.value).record_event()
            _,done=self.enqueue(merged,[producer])
            done.synchronize()
        else:
            for a,b,n in merged:
                check(self.hip.hipMemcpy(c.c_void_p(self.mapped+b-self.remote),c.c_void_p(a),c.c_size_t(n),3))
            check(self.hip.hipStreamSynchronize(c.c_void_p()))

    def verify(self,merged):
        expected=self.digest([(a,n) for a,b,n in merged])
        with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as sock:
            sock.settimeout(30)
            sock.connect(self.path)
            sock.sendall(b"verify "+json.dumps([(b,n) for a,b,n in merged]).encode())
            if sock.recv(64)!=expected:
                raise RuntimeError("IPC integrity failure")
        self.verified=True

    def copy(self,session,sources,targets,lengths,asynchronous=None):
        start=time.monotonic()
        check(self.hip.hipSetDevice(self.device.value))
        if asynchronous is None: asynchronous=self.async_enabled
        held=False
        if not asynchronous or not self.verified:
            self.lock.acquire()
            held=True
        acquired=time.monotonic()
        try:
            if self.mapped is None:
                self.connect(session)
            if self.peer!=session or not len(sources)==len(targets)==len(lengths):
                raise ValueError("invalid IPC batch")
            for a,b,n in zip(sources,targets,lengths):
                validate_extent(a,n,self.base,self.size)
                validate_extent(b,n,self.remote,self.capacity)
            merged=packet(zip(sources,targets,lengths))
            launch=time.monotonic()
            self.execute(merged,asynchronous)
            stop=time.monotonic()
            if not self.verified and merged:
                self.verify(merged)
                print("IPC_VERIFIED",sum(lengths),flush=True)
        finally:
            if held:self.lock.release()
        self.local.timing=dict(begin=start,lock=acquired-start,copy=stop-launch,end=time.monotonic(),async_mode=asynchronous)
        dt=stop-launch
        print("IPC_COPY",len(sources),len(merged),sum(lengths),dt,flush=True)
        return dt
