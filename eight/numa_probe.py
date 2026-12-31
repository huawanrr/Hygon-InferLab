import json
import os
import sys
import time
import uuid
import subprocess
import re
import ctypes as c
from pathlib import Path
from master import args,up
from mooncake.store import MooncakeDistributedStore
from vllm_patches.numa_store import BoundStore

def usage(node):
    pages={}
    for row in Path("/proc/self/numa_maps").read_text().splitlines():
        if f"bw-store-node{node}" not in row:continue
        for name,count in re.findall(r" (N[0-9]+)=([0-9]+)",row):
            pages[name]=pages.get(name,0)+int(count)
    return pages

def probe(backend,node):
    key="bwprobe-"+uuid.uuid4().hex
    keys=[key+"-0",key+"-1",key+"-2"]
    val=uuid.uuid4().bytes*(1<<19)
    buf=c.create_string_buffer(val,len(val))
    ptr=c.addressof(buf)
    if backend.register_buffer(ptr,len(val)):raise ValueError("cannot register")
    try:
        rc=backend.put(keys[0],val)
        if rc or backend.get(keys[0])!=val:raise ValueError(("simple",rc))
        rc=backend.batch_put_from(keys[1:],[ptr,ptr+len(val)//2],[len(val)//2]*2)
        if list(rc)!=[0,0] or b"".join(backend.get(k) for k in keys[1:])!=val:raise ValueError(("batch",rc))
        pages=usage(node)
        print(node,pages,flush=True)
        if set(pages)!={"N"+str(node)} or sum(pages.values())*4096<2*len(val):
            raise ValueError("incorrect physical allocation")
        endpoints=[]
        for k in keys:
            desc=backend.get_replica_desc(k)
            if len(desc)!=1 or not desc[0].is_memory_replica():raise AssertionError("missing DRAM residence")
            endpoints.append(desc[0].get_memory_descriptor().buffer_descriptor.transport_endpoint==backend.get_hostname())
        print("local",endpoints,flush=True)
        if not all(endpoints):raise ValueError("wrong segment")
        if not all(backend.remove(k,force=True)==0 for k in keys) or any(backend.batch_is_exist(keys)):
            raise ValueError("probe retirement")
        return dict(node=node,pages=pages,matched=True,local=endpoints,bytes=2*len(val),removed=len(keys))
    finally:backend.unregister_buffer(ptr)

def examine():
    stores={}
    try:
        for node in (2,5):stores[node]=BoundStore(MooncakeDistributedStore(),node,256,19488,19489)
        return [probe(stores[node],node) for node in (5,2)]
    finally:
        for v in stores.values():v.close()

def main(folder):
    folder.mkdir()
    ports=[19487,19488,19489]
    cmd=[v.replace("1908","1948") for v in args]
    if any(up(p) for p in ports):raise RuntimeError("private test ports occupied")
    with (folder/"master.log").open("xb") as output:
        proc=subprocess.Popen(cmd,start_new_session=True,stdin=subprocess.DEVNULL,stdout=output,stderr=output)
    try:
        for _ in range(40):
            if proc.poll() is not None:raise ValueError("private master exited")
            if all(up(p) for p in ports[1:]):break
            time.sleep(.25)
        else:raise TimeoutError("master")
        result=examine()
        (folder/"check.json").write_text(json.dumps(result,indent=1))
    finally:
        if proc.poll() is None:proc.terminate()
        proc.wait(timeout=30)

if __name__=="__main__":main(Path(sys.argv[1]))
