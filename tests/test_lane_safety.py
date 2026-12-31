import os
import pytest
from types import SimpleNamespace as S
from threading import Event
from vllm_patches.load_failure import exclusive_destination
from vllm_patches.bridge_async import ReadyWatch
from vllm_patches.archive_lane import ArchiveLane
from vllm_patches.numa_store import BoundStore

def test_destination_ownership():
    def page(i,refs=1,h=None):return S(block_id=i,ref_cnt=refs,block_hash=h,is_null=i==0)
    a,b=page(1),page(2)
    groups=S(blocks=[[page(0),page(9,2,b"cached"),a],[b]])
    assert exclusive_destination(groups,[[1],[2]],[{4}])
    for dest in ([[1],[1]],[[1],[]],[[1],[9]]):
        assert not exclusive_destination(groups,dest,[])
    assert not exclusive_destination(groups,[[1],[2]],[{2}])
    b.ref_cnt=2
    assert not exclusive_destination(groups,[[1],[2]],[])
    b.ref_cnt=1
    b.block_hash=b"bad"
    assert not exclusive_destination(groups,[[1],[2]],[])

def test_ready_monitor_avoids_head_of_line():
    monitor=ReadyWatch()
    first=Event()
    later=Event()
    order=[]
    def receive(t):return lambda *args:(order.append(t),later.set())
    try:
        monitor.submit(S(query=first.is_set),receive(1))
        monitor.submit(S(query=lambda:True),receive(2))
        assert later.wait(2)
        assert order==[2]
    finally:
        first.set()
        monitor.close()
    assert order==[2,1] and not monitor.thread.is_alive()

def test_closed_fd_exactly_once():
    bound=object.__new__(BoundStore)
    r,w=os.pipe()
    os.close(w)
    calls=[]
    class Store:
        def close(self):
            calls.append(1)
            raise IOError("test backend")
    bound.fd=r
    bound.store=Store()
    with pytest.raises(IOError):bound.close()
    with pytest.raises(OSError):os.fstat(r)
    bound.close()
    assert calls==[1]

def test_lane_dead_worker_does_not_hang():
    lane=object.__new__(ArchiveLane)
    lane.dead=OSError("worker")
    with pytest.raises(RuntimeError,match="archive worker failed"):lane.poll()
    with pytest.raises(RuntimeError,match="archive worker failed"):lane.retire([])

def receiver():
    from vllm_patches.bridge_async import Receiver
    p=object.__new__(Receiver)
    p.failure=None
    p.entries={}
    p.quarantined={}
    p.backlog=set()
    p.monitor=S(close=lambda:None)
    p.stream=S(synchronize=lambda:None)
    p.pool=S(shutdown=lambda **kwargs:None)
    return p

def fault():
    raise ValueError("fault")

@pytest.mark.parametrize("phase",["submit","check","handler","release","synchronize"])
def test_drain_lease_once(phase):
    p=receiver()
    log=[]
    def exit_lease(*args):
        log.append("release")
        if phase=="release":fault()
    event=S(query=fault if phase=="submit" else lambda:True)
    p.entries[7]=(event,fault if phase!="release" else lambda:None,S(__exit__=exit_lease))
    p.entries[8]=(S(query=lambda:True),lambda:None,S(__exit__=lambda *a:log.append("good")))
    if phase=="handler":p.failure=lambda rid,exc:fault()
    if phase=="synchronize":p.stream.synchronize=fault
    with pytest.raises(ValueError):p.completed()
    assert not p.entries and log.count("good")==1 and 8 in p.backlog
    if phase=="synchronize":
        assert 7 in p.quarantined and "release" not in log
        with pytest.raises(RuntimeError):p.enqueue(7,None,None)
        with pytest.raises(RuntimeError):p.completed()
        p.stream.synchronize=lambda:None
    p.close()
    assert not p.quarantined and log.count("release")==1

def test_confirm_failure_before_reuse():
    p=receiver()
    events=[]
    p.stream.synchronize=lambda:events.append("fence")
    p.failure=lambda rid,exc:events.append("failed")
    p.entries["a"]=(S(query=lambda:True),fault,S(__exit__=lambda *x:events.append("released")))
    assert p.completed()=={"a"}
    assert events==["fence","released","failed"]

def test_bad_task_does_not_lock_id(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"torch",S())
    worker=object.__new__(ArchiveLane)
    worker.active=set()
    worker.check=lambda:None
    with pytest.raises(ValueError):worker.post("r",("restore",None,None,None,None,None,None,"broken"),private=True)
    assert not worker.active

def test_fence_unretired_target():
    from vllm_patches.load_failure import fence_pending
    meta=S(bw_private={"a","b","c"})
    fence_pending(meta,{"a":{1,3},"b":{7}},[{2,4},{3}])
    assert meta.bw_private=={"b"}

def test_cancel_during_read(monkeypatch,tmp_path):
    from vllm_patches.prewarm import Prewarm
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    started=Event()
    resume=Event()
    def read(k):
        started.set()
        resume.wait(2)
        return b"byte"
    warm=Prewarm(S(get=read),1)
    (tmp_path/"hint-x").touch()
    warm.arm("x",["k"],4)
    assert started.wait(2)
    assert not warm.cancel("x")
    resume.set()
    warm.close()
    warm.arm("y",["k"],4)
    assert not warm.ready and not warm.entries and not warm.loading
    assert not warm.worker or not warm.worker.is_alive()

def test_archive_initialization_error(monkeypatch):
    from vllm_patches import numa_store,packet_store,tier
    import sys
    import types
    module=types.ModuleType("mooncake.store")
    module.MooncakeDistributedStore=lambda:object()
    monkeypatch.setitem(sys.modules,"mooncake.store",module)
    monkeypatch.setitem(sys.modules,"mooncake",S(store=module))
    monkeypatch.setattr(packet_store,"numa_usage",lambda:{})
    seen=[]
    monkeypatch.setattr(numa_store,"BoundStore",lambda *a:S(close=lambda:seen.append(1),segment_ids=[2]))
    monkeypatch.setenv("BW_NUMA","bind:2,2,5,5")
    monkeypatch.delenv("BW_FEEDBACK",raising=False)
    monkeypatch.delenv("BW_PACK",raising=False)
    with pytest.raises(KeyError):tier.WorkerArchive(0,[])
    assert seen==[1]
