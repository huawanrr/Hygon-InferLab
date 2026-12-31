import sys, json, time, statistics, subprocess, os, pathlib, uuid
from mooncake.store import MooncakeDistributedStore

def worker(node,root):
    other=4-node
    store=MooncakeDistributedStore()
    rc=store.setup("127.0.0.1","http://127.0.0.1:19088/metadata",256<<20,64<<20,"tcp","","127.0.0.1:19089")
    assert rc==0,rc
    values=[bytes([node+i])*1048576 for i in range(16)]
    def sync(label):
        (root/(label+str(node))).touch()
        for _ in range(300):
            if (root/(label+str(other))).exists(): return
            time.sleep(.05)
        raise TimeoutError(label)
    sync("init")
    for i,v in enumerate(values):
        assert store.put(f"{node}-{i}",v)==0
    sync("put")
    times=[]
    for i in range(16):
        start=time.perf_counter()
        value=store.get(f"{other}-{i}")
        times.append(time.perf_counter()-start)
        assert value==bytes([other+i])*1048576
    sync("done")
    report=dict(node=node,peer=other,matched=16,get_ms_median=statistics.median(times)*1000,
                GBps=16*1048576/sum(times)/1e9,placement=[x.strip() for x in open('/proc/self/numa_maps') if 'bind:' in x and 'anon=' in x][:2])
    (root/f"{node}.json").write_text(json.dumps(report))
    store.close()

if __name__=="__main__":
    if len(sys.argv)>1:
        worker(int(sys.argv[1]),pathlib.Path(sys.argv[2]))
    else:
        root=pathlib.Path('/tmp')/('numa-'+uuid.uuid4().hex)
        root.mkdir()
        master=subprocess.Popen(['/tmp/bwmoon/mooncake/mooncake_master','--rpc_address=127.0.0.1','--rpc_port=19089','--enable_http_metadata_server=true','--http_metadata_server_host=127.0.0.1','--http_metadata_server_port=19088','--metrics_host=127.0.0.1','--metrics_port=19087'])
        try:
            time.sleep(2)
            assert master.poll() is None
            ps=[subprocess.Popen(['numactl',f'--cpunodebind={n}',f'--membind={n}',sys.executable,__file__,str(n),str(root)]) for n in (0,4)]
            try:
                codes=[p.wait(50) for p in ps]
                assert codes==[0,0],codes
                print(json.dumps([json.loads((root/f"{n}.json").read_text()) for n in (0,4)]))
            finally:
                for p in ps:
                    if p.poll() is None: p.terminate()
        finally:
            master.terminate()
            master.wait(10)
