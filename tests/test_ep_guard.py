from types import SimpleNamespace as S
import pytest
from vllm_patches import ep_guard

@pytest.mark.parametrize("slots",[256,260])
def test_physical_width(slots):
    other=516-slots
    ep_guard.check_width(slots,slots,slots)
    for a,b in ((slots,other),(other,slots),(other,other)):
        with pytest.raises(ValueError,match="slots differ"):ep_guard.check_width(slots,a,b)
    local=slots//4
    raw=list(range(local))+[-1]*(3*local)
    assert ep_guard.balanced(raw,slots)
    raw[-1]=local-1
    assert not ep_guard.balanced(raw,slots)
    raw[-1]=-2
    assert not ep_guard.balanced(raw,slots)

def test_refresh_hook(monkeypatch):
    calls=[]
    class State:
        def update_mapping(self):return 1
        def rearrange(self):return 2
    def move(model_state,ep_rank):model_state.rebalanced=ep_rank==0
    mod=S(EplbState=State,_move_to_workspace=move)
    monkeypatch.setattr(ep_guard,"_checks",[])
    import sys
    monkeypatch.setattr(ep_guard,"_installed",None)
    monkeypatch.setitem(sys.modules,"vllm.distributed.eplb.eplb_state",mod)
    with pytest.raises(RuntimeError,match="hook not installed"):ep_guard.require_hook()
    ep_guard.install(mod)
    ep_guard.install(mod)
    ep_guard.require_hook()
    ep_guard.watch(lambda:calls.append(1))
    s=State()
    assert s.update_mapping()==1 and s.rearrange()==2
    mod._move_to_workspace(s,0)
    assert len(calls)==3
    mod._move_to_workspace(model_state=s,ep_rank=1)
    assert len(calls)==4

@pytest.mark.parametrize("inference",[False,True])
def test_stale_map(inference):
    torch=pytest.importorskip("torch")
    with torch.inference_mode(inference):
        a=torch.tensor(list(range(64))+[-1]*192,dtype=torch.int32)
        cache=ep_guard.PhysicalMaps(256)
        assert not cache.check(a,True) and cache.check(a,False)
        assert cache.check(a,True)
        a[0]=1
        with pytest.raises(ValueError,match="after redistribution"):cache.validate()
        assert not cache.check(a,True)
        with pytest.raises(ValueError,match="layout"):cache.check(a,False)
        a[0]=0
        assert cache.check(a,False)
        cache.validate()
        assert cache.check(a,True)

def test_first_async_layer_revalidated(monkeypatch):
    torch=pytest.importorskip("torch")
    mod=S(EplbState=type("State",(),{"rearrange":lambda self:None,"update_mapping":lambda self:None}))
    monkeypatch.setattr(ep_guard,"_installed",None)
    monkeypatch.setattr(ep_guard,"_checks",[])
    with torch.inference_mode():
        raw=torch.tensor(list(range(64))+[-1]*192,dtype=torch.int32)
        cache=ep_guard.PhysicalMaps(256)
        assert cache.check(raw,False)
        ep_guard.watch(cache.validate)
        def swap(model_state,ep_rank):
            raw[0]=1
            model_state.rebalanced=True
        mod._move_to_workspace=swap
        ep_guard.install(mod)
        with pytest.raises(ValueError,match="after redistribution"):mod._move_to_workspace(S(),0)
        assert not cache.seen

@pytest.mark.parametrize("peer,enabled",[(None,True),("",True),("0",False),("1",True)])
def test_hook_pair(monkeypatch,peer,enabled):
    import sys
    import runpy
    from pathlib import Path
    monkeypatch.setenv("BW_EPLB","1")
    monkeypatch.setenv("BW_EP_PLAN","sample")
    monkeypatch.setenv("BW_EP_ACCUM","fp32")
    monkeypatch.delenv("BW_EP_LOG",raising=False)
    monkeypatch.delenv("BW_PEER_PLE",raising=False)
    if peer is not None:monkeypatch.setenv("BW_PEER_PLE",peer)
    monkeypatch.setattr(sys,"meta_path",list(sys.meta_path))
    data=runpy.run_path(str(Path(ep_guard.__file__).with_name("sitecustomize.py")))
    for name in ("vllm.distributed.eplb.eplb_state","vllm.model_executor.layers.fused_moe.experts.triton_moe","vllm.distributed.device_communicators.all2all"):
        assert (name in data["experiments"])==enabled

def test_ep_accum_restores_input_dtype():
    torch=pytest.importorskip("torch")
    from vllm_patches import ep_accum
    seen=[]
    class Manager:
        def combine(self,tensor,seq):
            seen.append((tensor.dtype,seq))
            return tensor.view(4,2,8).sum(0)
    ep_accum.install(S(AgRsAll2AllManager=Manager))
    x=torch.arange(64,dtype=torch.float32).reshape(8,8).bfloat16()
    caller=Manager()
    y=caller.combine(x,True)
    assert y.dtype==x.dtype and torch.equal(y,x.float().view(4,2,8).sum(0).bfloat16())
    z=caller.combine(x.float())
    assert z.dtype==torch.float32 and seen==[(torch.float32,True),(torch.float32,False)]
    with pytest.raises(ValueError):caller.combine(x.half())

def test_invalid_accumulator(monkeypatch):
    import sys
    import runpy
    from pathlib import Path
    monkeypatch.setenv("BW_EP_ACCUM","fp23")
    monkeypatch.setattr(sys,"meta_path",list(sys.meta_path))
    with pytest.raises(ValueError,match="invalid BW_EP_ACCUM"):
        runpy.run_path(str(Path(ep_guard.__file__).with_name("sitecustomize.py")))

def pinned_stack(monkeypatch,*sizes):
    import numpy as np
    calls=[]
    class State:
        is_async=True
        def __init__(self):
            self.model_states={i:S(model=S(num_moe_layers=n),pending_result=None,rebalanced=False,
                physical_to_logical_map=S(shape=(n,256)),logical_to_physical_map=S(shape=(n,256,1)),
                row=np.arange(256,dtype=np.int64))for i,n in enumerate(sizes)}
        def rearrange(self,is_profile=False):
            for s in self.model_states.values():s.rebalanced=self.is_async and not is_profile
            return "scheduled"
        def update_mapping(self):return "changed"
    def move(model_state,ep_rank):
        if model_state.pending_result.layer_idx+1==model_state.model.num_moe_layers:model_state.rebalanced=False
        model_state.pending_result=None
        return ep_rank
    mod=S(EplbState=State,_move_to_workspace=move)
    monkeypatch.setattr(ep_guard,"_installed",None)
    monkeypatch.setattr(ep_guard,"_checks",[])
    import sys
    monkeypatch.setitem(sys.modules,"vllm.distributed.eplb.eplb_state",mod)
    monkeypatch.setattr(ep_guard,"pinned_eplb",lambda m:m is mod)
    ep_guard.install(mod)
    ep_guard.watch(lambda:calls.append(1))
    state=State()
    def commit(i,layer):
        s=state.model_states[i]
        s.pending_result=S(layer_idx=layer,new_physical_to_logical_map=S(numpy=lambda:s.row,device=S(type="cpu"),shape=s.row.shape))
        assert mod._move_to_workspace(model_state=s,ep_rank=3)==3
    return state,commit,calls

def test_coalesce_independent_async_models(monkeypatch,capsys):
    s,move,calls=pinned_stack(monkeypatch,40,1)
    for i in range(2):
        assert s.rearrange()=="scheduled"
        for j in range(39):move(0,j)
        assert len(calls)==i*2
        move(1,0)
        assert len(calls)==i*2+1
        move(0,39)
        assert len(calls)==i*2+2
    assert capsys.readouterr().out.count('"deferred":39')==2
    s.rearrange(is_profile=True)
    s.is_async=False
    s.rearrange()
    assert s.update_mapping()=="changed" and len(calls)==7

def test_irregular_commits_are_conservative(monkeypatch):
    s,move,calls=pinned_stack(monkeypatch,40)
    s.rearrange()
    move(0,0)
    assert not calls
    for k in [2,3,None,-1,41]:
        if k is None:
            s.model_states[0].model.num_moe_layers=None
            move(0,0)
            s.model_states[0].model.num_moe_layers=40
        else:move(0,k)
    assert len(calls)==5
    s.model_states[0].rebalanced=False
    move(0,0)
    assert len(calls)==6

@pytest.mark.parametrize("total",[256,260])
def test_stack_once_with_validation(monkeypatch,total):
    torch=pytest.importorskip("torch")
    s,move,calls=pinned_stack(monkeypatch,40)
    seen=[]
    original=torch.stack
    def record(tensors):
        seen.append(len(tensors))
        return original(tensors)
    monkeypatch.setattr(torch,"stack",record)
    with torch.inference_mode():
        a=[torch.tensor(list(range(total//4))+[-1]*(3*total//4),dtype=torch.int32) for _ in range(40)]
        cache=ep_guard.PhysicalMaps(total)
        assert all(cache.check(t,False) for t in a)
        ep_guard.watch(cache.validate)
        for i in range(2):
            s.rearrange()
            for j in range(39):move(0,j)
            assert seen==[40]*i
            if i:
                a[-1][0]=2
                with pytest.raises(ValueError,match="after redistribution"):move(0,39)
                assert not cache.seen
            else:
                move(0,39)
                assert all(cache.check(t,True) for t in a)
        assert seen==[40,40] and calls==[1,1]

def test_measured_commit_includes_actual_map_batches(monkeypatch,capsys):
    import json
    state,move,calls=pinned_stack(monkeypatch,40)
    ep_guard.watch(lambda:41)
    state.rearrange()
    for idx in range(40):move(0,idx)
    output=capsys.readouterr().out
    row,=[json.loads(line.split("BW_TRACE ",1)[1])for line in output.splitlines()if "BW_TRACE "in line]
    assert row["kind"]=="ep_guard_commit" and row["gpu_rows"]==[41]
    assert row["cpu_rows"]==40 and row["cpu_ns"]>0
    assert row["refresh_ns"]>0 and row["refreshes"]==row["watchers"]==2
    assert calls==[1] and row["deferred"]==39
    state.rearrange()
    move(0,7)
    assert "ep_guard_fallback" in capsys.readouterr().out

@pytest.mark.parametrize("i",[0,1,19,38,39])
def test_invalid_layer_rejected_before_consumption(monkeypatch,i):
    state,move,calls=pinned_stack(monkeypatch,40)
    state.rearrange()
    for layer in range(i):move(0,layer)
    s=state.model_states[0]
    s.row[2]=1
    with pytest.raises(ValueError,match="replica set"):move(0,i)
    assert s.pending_result.layer_idx==i and not calls and s.rebalanced
    s.row[2]=256
    with pytest.raises(ValueError,match="out-of-range"):move(0,i)
    assert s.pending_result.layer_idx==i and not calls

def test_validate_redundancy_and_refuse_device_sync(monkeypatch):
    import numpy as np
    s,move,calls=pinned_stack(monkeypatch,1)
    m=s.model_states[0]
    m.logical_to_physical_map.shape=(1,256,2)
    m.physical_to_logical_map.shape=(1,260)
    m.row=np.array([*range(256),3,7,11,16])
    s.rearrange()
    move(0,0)
    assert calls==[1]
    s.rearrange()
    m.row[-1]=7
    with pytest.raises(ValueError,match="replica set"):move(0,0)
    src=m.pending_result.new_physical_to_logical_map
    src.device.type="cuda"
    src.numpy=lambda:pytest.fail("device read")
    with pytest.raises(ValueError,match="host-side"):ep_guard.check_pending(m,0,1)

@pytest.mark.parametrize("slot,total",[(0,256),(1,260),(19,256),(38,260),(39,256)])
def test_snapshots_survive_midcycle_map_writes(monkeypatch,slot,total):
    torch=pytest.importorskip("torch")
    state,move,calls=pinned_stack(monkeypatch,40)
    assert ep_guard.require_hook()
    with torch.inference_mode():
        initial=torch.tensor(list(range(total//4))+[-1]*(3*total//4),dtype=torch.int32)
        originals=[initial.clone() for _ in range(40)]
        maps=ep_guard.PhysicalMaps(total)
        assert maps.resolve(originals[0],True,True) is None
        checked=[maps.resolve(t,False,True)for t in originals]
        assert len({a.data_ptr() for a in checked})==1
        assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(checked,originals))
        ep_guard.watch(maps.validate)
        state.rearrange()
        for i in range(40):
            if i==slot:
                x=originals[slot]
                x[:2]=torch.tensor([1,0])
                assert maps.resolve(x,True,True) is checked[slot] and torch.equal(initial,checked[slot])
                assert ep_guard.balanced(x.tolist(),total)
            if i==39:
                with pytest.raises(ValueError,match="after redistribution"):move(0,i)
            else:
                move(0,i)
                assert torch.equal(initial,checked[slot]) and not calls
        assert calls==[1] and not maps.seen

def test_guard_binds_exact_layout():
    torch=pytest.importorskip("torch")
    with torch.inference_mode():
        t=torch.tensor(list(range(64))+[-1]*192,dtype=torch.int32)
        maps=ep_guard.PhysicalMaps(256)
        stable=maps.resolve(t,False,True)
        assert stable.data_ptr()!=t.data_ptr()
        maps.validate()
        assert maps.resolve(t,True,True) is stable
        t[0]=-1
        assert stable[0]==0 and maps.resolve(t,False,True)[0]==0
        with pytest.raises(ValueError):maps.validate()
        with pytest.raises(ValueError):maps.resolve(t,False,True)
        t[0]=0
        assert maps.resolve(t,False,False) is t
        assert maps.resolve(t,True,True) is None
