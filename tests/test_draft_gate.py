from collections import namedtuple
from types import SimpleNamespace as S
import pytest
from vllm_patches.draft_gate import VerifyGate,install,wrap_proposal

Draft=namedtuple("Draft","req_ids draft_token_ids")

def batch(key,start=0):
    return S(req_ids=[key],num_reqs=1,num_computed_tokens_np=[start],num_scheduled_tokens=[1],num_draft_tokens=0)

def test_consensus_and_resume():
    for rank in range(4):
        g=VerifyGate(2,rank,lambda live,deny:(bool(live),deny))
        for size,start,enabled in ((2,0,True),(1,1,True),(65,2,False),(1,3,True),(2,0,True),(0,0,False)):
            assert g.decide(S(num_reqs=size),batch("r",start),False)==enabled
            inp=Draft(["r"],[[192]])
            result=g.filter(inp,Draft)
            assert result.req_ids==["r"]
            assert result.draft_token_ids==([[192]] if enabled else [[]])
            assert inp.draft_token_ids==[[192]]
        assert g.decisions[True]==4 and g.decisions[False]==2
        assert g.filter(inp,Draft)==inp
        assert not g.decide(None,batch("r",4096),False)
        assert g.decide(S(num_reqs=1),batch("r",4096),False) is False
        assert g.filter(Draft(["q"],[[12]]),Draft).draft_token_ids==[[]]

class Buffer:
    ndim=2
    def size(self,i):return 1
    def __getitem__(self,key):return self
    def fill_(self,i):return [[i]]

def test_actual_bypass_and_idle_rank():
    calls=[]
    for rank in range(4):
        g=VerifyGate(3,rank,lambda live,deny:(True,False))
        spec=wrap_proposal(S(draft_tokens=Buffer(),propose=lambda *a,**kw:calls.append(True)),g)
        for size in (64,4,2):
            reply=spec.propose(input_batch=batch("a"),dp_sync=S(num_reqs=size),dummy_run=rank>0)
            assert reply==([[0]] if size>3 else None)
        assert g.calls[False]==2 and g.calls[True]==1
    assert len(calls)==4
    g=VerifyGate(3,0,lambda live,deny:(True,True))
    assert not g.decide(S(num_reqs=1),batch("fresh"),False)
    g=VerifyGate(3,0,lambda live,deny:(False,False))
    assert g.decide(S(num_reqs=32),batch("warm"),True)

def test_positional_sync_dummy_and_delayed_take():
    gate=VerifyGate(2,0,lambda a,b:(True,b))
    def prior(input_batch,dp_sync,dummy_run=False):return [[8]]
    spec=wrap_proposal(S(propose=prior,draft_tokens=Buffer()),gate)
    assert spec.propose(batch("a"),S(num_reqs=1))==[[8]]
    assert spec.propose(batch("a",10),S(num_reqs=8))==[[0]]
    assert spec.propose(batch("d"),S(num_reqs=8),True)==[[0]]
    assert gate.filter(None,Draft) is None
    assert gate.filter(Draft(["a"],[[-1]]),Draft)==Draft(["a"],[[]])
    assert not gate.decide(None,batch("a",11),False)
    assert gate.filter(Draft(["a"],[[-1]]),Draft)==Draft(["a"],[[]])

def test_announce_before_first_graph():
    from vllm_patches.draft_gate import Admission
    a=Admission()
    assert not a.next_step()
    a.begin({"x","y"})
    assert a.next_step()
    assert a.next_step() and a.next_step()
    a.retire({"x"})
    assert a.next_step()
    a.retire({"y"})
    assert not a.next_step()
    a.begin({"z"})
    a.retire({"other"})
    assert a.next_step()
    a.retire({"z"})
    assert not a.next_step()
    g=VerifyGate(4,1,lambda a,b:(0,False,True))
    assert not g.decide(S(num_reqs=2),batch("dummy"),True)
    assert g.last is False and g.step==0
    g.vote=lambda a,b:(0,False,False)
    assert g.decide(S(num_reqs=2),batch("dummy"),True)
    assert g.last is None and not g.valid and g.resumes==0

def test_abort_reorder_and_validity():
    g=VerifyGate(2,0,lambda live,deny:(live,deny))
    s=S(num_reqs=2)
    a=S(req_ids=["old","other"],num_computed_tokens_np=[0,0],num_scheduled_tokens=[1,1],num_draft_tokens=0)
    assert g.decide(s,a,False)
    inp=Draft(["other","old"],[[7],[8]])
    assert g.filter(inp,Draft)==inp
    a.num_computed_tokens_np=[1,1]
    assert g.decide(s,a,False)
    assert g.filter(Draft(["other"],[[4]]),Draft)==Draft(["other"],[[4]])
    a.num_computed_tokens_np=[2,2]
    assert g.decide(s,a,False)
    assert g.filter(Draft(["new","old"],[[2],[5]]),Draft).draft_token_ids==[[],[5]]
    a.num_computed_tokens_np=[3,4]
    assert not g.decide(s,a,False)
    assert g.filter(Draft(["old"],[]),Draft).draft_token_ids==[[]]
    assert g.decide(s,batch("old",4),False)
    assert g.resumes==1

def test_stale_gap_without_cache_maintenance():
    g=VerifyGate(1,0,lambda live,deny:(bool(live),deny))
    spec=wrap_proposal(S(draft_tokens=Buffer(),propose=lambda *a,**kw:[[8]]),g)
    assert spec.propose(batch("a"),dp_sync=S(num_reqs=1))==[[8]]
    assert spec.propose(batch("a",1),dp_sync=S(num_reqs=2))==[[0]]
    assert spec.propose(batch("a",2),dp_sync=S(num_reqs=1))==[[0]]

def test_hook(monkeypatch):
    monkeypatch.setattr("vllm_patches.draft_cache.advance",lambda *a:None)
    monkeypatch.setenv("BW_VERIFY_LIMIT","4")
    class Runner:
        def capture_model(self,*,profile_only):
            assert not hasattr(self.speculator,"_bw_gate")
            return 1024
        def take_draft_token_ids(self):return Draft(["a"],[[-1]])
        def _dummy_run(self,num_tokens,*,uniform_decode=False,**kwargs):return num_tokens,uniform_decode
    mod=S(GPUModelRunner=Runner,DraftTokenIds=Draft,init_speculator=lambda *args:S(draft_tokens=Buffer(),propose=lambda *a,**kw:None))
    install(mod)
    cfg=S(parallel_config=S(data_parallel_size=4,tensor_parallel_size=1,data_parallel_rank=2),
          scheduler_config=S(async_scheduling=False),speculative_config=S(method="mtp"),num_speculative_tokens=1)
    model=Runner()
    assert model.take_draft_token_ids()==Draft(["a"],[[-1]])
    model.speculator=mod.init_speculator(cfg,"dev")
    assert model.speculator.propose(batch("a"),dp_sync=S(num_reqs=32)) is None
    assert model.capture_model(profile_only=True)==1024 and not hasattr(model.speculator,"_bw_gate")
    assert model.capture_model()==1024
    model.speculator._bw_gate.vote=lambda a,b:(bool(a),b)
    assert model._dummy_run(1,uniform_decode=True)==(1,False)
    assert model._dummy_run(2,uniform_decode=True)==(1,False)
    for n in (1,8,3):
        model.speculator.propose(batch("a"),dp_sync=S(num_reqs=n))
        assert model.take_draft_token_ids()==Draft(["a"],[[-1]] if n<=4 else [[]])
        assert model._dummy_run(1,uniform_decode=True)==(1,n<=4)
        assert model._dummy_run(2,uniform_decode=True)==((2,True) if n<=4 else (1,False))
        assert model._dummy_run(2,uniform_decode=True,is_profile=True)==(2,True)
        assert model._dummy_run(8,uniform_decode=True)==(8,True)
    cfg.scheduler_config.async_scheduling=True
    with pytest.raises(ValueError):mod.init_speculator(cfg,"dev")

def test_changing_width_and_dummy_epoch():
    g=VerifyGate(2,0,lambda a,b:(a,b))
    s=S(num_reqs=2)
    b=batch("case")
    b.num_scheduled_tokens=[27]
    assert g.decide(s,b,False)
    for start in (27,29,30):
        b.num_draft_tokens_per_req=[1]
        b.num_draft_tokens=1
        b.num_scheduled_tokens=[2]
        b.num_computed_tokens_np=[start]
        assert g.decide(s,b,False)
    g.decide(s,b,True)
    assert not g.valid
    assert not g.decide(s,batch("case",32),False)
    assert not g.advance
    assert g.decide(s,batch("case"),False)
    a=batch("case",1)
    a._bw_new_ids=("case",)
    assert not g.decide(s,a,False)
    a._bw_imported={"case":1}
    assert g.decide(s,a,False)
    a.num_draft_tokens=1
    assert not g.decide(s,a,False)
    assert not g.decide(s,S(req_ids=["case"],num_computed_tokens_np=[0]),False)

def test_independent_import_hook(monkeypatch):
    monkeypatch.setenv("BW_VERIFY_LIMIT","1")
    shared=S()
    class Runner:
        def capture_model(self,*,profile_only):return 0
        def prepare_inputs(self,out,state,desc):return shared
        def take_draft_token_ids(self):return None
        def _dummy_run(self,*a,**kw):return None
    module=S(GPUModelRunner=Runner,CUDAGraphMode=S(FULL="full"),init_speculator=None)
    install(module)
    out=S(kv_connector_metadata=S(bw_imported={"a":(1111,"x",1056)}),scheduled_new_reqs=[S(req_id="a")])
    run=Runner()
    assert run.prepare_inputs(out,None,S(cg_mode="none"))._bw_imported=={"a":1111}
    out.kv_connector_metadata=None
    assert run.prepare_inputs(out,None,S(cg_mode="none"))._bw_imported=={}

def test_native_commit_on_q2_disarm(monkeypatch):
    from vllm_patches import draft_cache
    np=pytest.importorskip("numpy")
    monkeypatch.setattr(draft_cache,"check_revision",lambda:None)
    calls=[]
    def fold(n,accepted,cols,edges,idx):
        assert n==2 and list(idx)==[3,1]
        assert list(edges[idx])==[4224,7392] and list(accepted[idx])==[2,1]
        calls.append(tuple(cols[idx]))
        accepted[idx]=1
    ctx=S(is_initialized=True,block_size=1056,run_fused_postprocess_align=fold)
    state=S(_mamba_ctx=ctx,_mamba_state_idx_gpu=np.array([0,6,1,3]),_align_mode=True,num_accepted_tokens_gpu=np.array([2,1,2,2]))
    g=VerifyGate(2,0,lambda a,b:(True,b))
    spec=wrap_proposal(S(propose=lambda *a,**kw:[[42]],draft_tokens=Buffer()),g,state=state)
    x=S(req_ids=["a","b"],num_reqs=2,num_computed_tokens_np=[0,0],num_scheduled_tokens=[2,2],
        num_draft_tokens_per_req=[1,1],num_draft_tokens=2,idx_mapping=np.array([3,1,0]))
    for width,dummy in [(2,False),(4,True),(4,False)]:
        spec.propose(x,dp_sync=S(num_reqs=width),dummy_run=dummy)
    spec.propose(batch("c"),dp_sync=S(num_reqs=4))
    assert calls==[(3,6)] and list(state.num_accepted_tokens_gpu)==[2,1,2,1]
    ctx.is_initialized=False
    with pytest.raises(ValueError):draft_cache.canonicalize(state,x)

def test_transfer_waits_for_input_and_clears_after_abort(monkeypatch):
    from vllm_patches import draft_gate as mod
    pending=mod.Admission()
    monkeypatch.setattr(mod,"admission",pending)
    gate=VerifyGate(5,0,lambda live,deny:(live,deny,pending.next_step()))
    spec=wrap_proposal(S(propose=lambda *a,**kw:[[9]],draft_tokens=Buffer()),gate,lambda *x:None)
    pending.begin(["r","abort"])
    for step in range(3):
        assert spec.propose(batch("other",step),dp_sync=S(num_reqs=1))==[[0]]
    pending.retire(["abort"])
    assert pending.next_step()
    assert spec.propose(batch("r"),dp_sync=S(num_reqs=1),dummy_run=True)==[[0]]
    assert pending.next_step()
    assert spec.propose(batch("r"),dp_sync=S(num_reqs=1))==[[9]]
    assert not pending.next_step()

def test_transfer_ticket_tracks_only_the_same_live_request():
    gate=VerifyGate(1,0,lambda live,deny:(live,deny))
    s=S(num_reqs=1)
    first=batch("x",512)
    first._bw_imported={"x":512}
    first._bw_transfer_ids={"x":"a1"}
    first._bw_new_ids=["x"]
    assert gate.decide(s,first,False)
    assert gate.decide(s,batch("x",513),False) and gate.transfer_ids=={"x":"a1"}
    fresh=batch("x")
    fresh._bw_new_ids=["x"]
    assert gate.decide(s,fresh,False) and not gate.transfer_ids
    gate.decide(s,first,False)
    gate.decide(s,None,True)
    assert gate.transfer_ids=={"x":"a1"} and not gate.valid
    gate.decide(s,batch("x",513),False)
    assert gate.transfer_ids=={"x":"a1"}
    gate.decide(s,batch("y"),False)
    assert not gate.transfer_ids

def test_commit_keeps_real_ticket_after_dummy(monkeypatch):
    from vllm_patches import draft_gate,draft_cache
    logged=[]
    monkeypatch.setattr(draft_gate,"emit",lambda kind,tid,**kw:logged.append((kind,tid,kw)))
    monkeypatch.setattr(draft_cache,"canonicalize",lambda state,b:None)
    gate=VerifyGate(1,0,lambda n,deny:(n,deny,True))
    spec=wrap_proposal(S(propose=lambda *a,**kw:[[42]],draft_tokens=Buffer()),gate,state=S())
    x=batch("a")
    x._bw_transfer_ids={"a":"t0"}
    spec.propose(x,dp_sync=S(num_reqs=1))
    spec.propose(x,dp_sync=S(num_reqs=1),dummy_run=True)
    y=batch("a",1)
    y.num_draft_tokens_per_req=[1]
    y.num_scheduled_tokens=[2]
    y.num_draft_tokens=1
    spec.propose(y,dp_sync=S(num_reqs=1))
    assert [(ids,data["attribution"]) for kind,ids,data in logged if kind=="draft_commit"]==[(["t0"],"complete")]

def test_commit_excludes_real_tokens_without_proposals():
    from vllm_patches.draft_gate import commit_tickets
    gate=S(transfer_ids={"old":"t1","fresh":"t2"})
    item=S(req_ids=["fresh","old"],num_reqs=2,num_draft_tokens_per_req=[0,1],num_draft_tokens=1)
    assert commit_tickets(item,gate)==(["t1"],"complete")
    for widths,reason in ((None,"missing_widths"),([1],"invalid_widths"),([1,1],"count_mismatch"),([-1,2],"invalid_widths"),([0,2],"invalid_widths"),([0,1.2],"invalid_widths")):
        item.num_draft_tokens_per_req=widths
        assert commit_tickets(item,gate)==([],reason)

def test_commit_attribution_records_unknown_mixed_and_duplicate():
    from vllm_patches.draft_gate import commit_tickets
    item=S(req_ids=["direct","first"],num_reqs=2,num_draft_tokens_per_req=[1,1],num_draft_tokens=2)
    for mapping,expected in (({},([],"untracked")),({"first":"token"},(["token"],"partial")),
                             ({"direct":"token","first":"token"},([],"duplicate_ticket"))):
        assert commit_tickets(item,S(transfer_ids=mapping))==expected
    item.req_ids=["first","first"]
    assert commit_tickets(item,S(transfer_ids={"first":"token"}))==([],"invalid_requests")
    single=S(req_ids=["a"],num_reqs=1,num_draft_tokens_per_req=[2],num_draft_tokens=2)
    assert commit_tickets(single,S(transfer_ids={"a":"token"}))==([],"invalid_widths")
