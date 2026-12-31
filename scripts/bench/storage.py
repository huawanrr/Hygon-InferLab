import json, os, statistics, time, uuid, concurrent.futures
from cold_store import Store
from control_plane.kv_hint_engine import BlockTag, ActiveKVHintEngine
from control_plane.session_indexer import SessionPrefixIndexer

class Autofit:
    def __init__(self,budget):
        self.budget=budget
        self.policy=ActiveKVHintEngine(SessionPrefixIndexer())

    def tune(self, written, elapsed, unread, count):
        current=self.policy.min_deltanet_spill_tokens
        if written/elapsed>self.budget or unread>count*.5:
            current=min(32768,current*2)
        elif written/elapsed<self.budget*.7 and unread<count*.1:
            current=max(2048,current//2)
        self.policy.min_deltanet_spill_tokens=current
        return current

def main():
    file="/tmp/bw-l3-"+uuid.uuid4().hex
    block=1048576
    store=Store(file,block,128)
    pages=[os.urandom(block) for i in range(64)]
    start=time.perf_counter()
    for i,x in enumerate(pages[:32]):
        store.put(i,x)
    write=time.perf_counter()-start
    ids=[11,21,2,13,6,5,23,4]*4
    times=[]
    def writer():
        for i in range(32,64): store.put(i,pages[i])
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        f=pool.submit(writer)
        for _ in range(16):
            t=time.perf_counter()
            data,count=store.batch_prefetch(ids)
            times.append(time.perf_counter()-t)
            assert count==8 and all(x==pages[i] for i,x in zip(ids,data))
        f.result()
    for i in (0,32):
        assert store.batch_prefetch(list(range(i,i+32)))[0]==pages[i:i+32]
    for op in (lambda:store.put(0,pages[0]),lambda:store.batch_prefetch([99]),lambda:store.put(66,b"bad")):
        try: op()
        except (IndexError,ValueError): pass
        else: raise AssertionError
    a=Autofit(1024**2)
    history=[]
    for n in [0,40,50,2,0]:
        history.append(a.tune(n*block,30,n,64))
    assert history==[2048,4096,8192,4096,2048]
    assert not a.policy.should_admit_to_ssd(BlockTag("DeltaNet_State",1024,0))[0]
    assert not a.policy.should_admit_to_ssd(BlockTag("DeltaNet_State",16384,1))[0]
    print(json.dumps(dict(file=file,equal=True,block=block,verified=64,requests=len(ids),reads=count,
                          write_GBps=32*block/write/1e9,batch_p50_ms=statistics.median(times)*1000,
                          read_GBps=count*block/statistics.median(times)/1e9,synthetic_thresholds=history)))

if __name__=="__main__":
    main()
