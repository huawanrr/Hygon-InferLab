from collections import namedtuple
from types import SimpleNamespace as S
import numpy as np
import pytest
from vllm_patches.mtp_join import handoff,plan,align,classify,stage

State=namedtuple("State","req_ids num_tokens num_scheduled_tokens prefill_len_np num_computed_prefill_tokens_np is_prefilling_np has_prefill")

def make():
    data=S(bw_decode_inputs={"new":35},bw_imported={"new":(1056,"xyz",0)})
    out=S(scheduled_spec_decode_tokens={},scheduled_encoder_inputs={},kv_connector_metadata=data)
    state=State(["old","new"],2,np.array([1,1]),np.array([3,1057]),np.array([3,1056]),np.array([False,True]),True)
    return out,state

def test_authorized_input():
    p=dict(bw_whole=True,bw_native=True,bw_size=2,bw_cut=2,bw_first=88,transfer_id="abc")
    req=S(num_prompt_tokens=3,num_tokens=3,num_computed_tokens=2,prompt_token_ids=[17,11,88],kv_transfer_params=p)
    record=(2,"abc",0)
    assert handoff(req,1,record)==88
    assert handoff(req,1,(2,"stale",0)) is None and handoff(req,2,record) is None
    for bad in (dict(bw_first=77),dict(bw_cut=1),dict(bw_skip=True),dict(bw_native=False),dict(bw_probe=True)):
        req.kv_transfer_params={**p,**bad}
        assert handoff(req,1,record) is None

def test_mixed_rejects():
    out,state=make()
    assert plan(out,state)==((1,35,"xyz"),)
    assert not plan(out,state._replace(is_prefilling_np=np.array([True,True])))
    assert not plan(out,state._replace(num_tokens=3))
    assert not plan(out,state._replace(prefill_len_np=np.array([3,1056])))
    out.scheduled_spec_decode_tokens={"old":[12]}
    assert not plan(out,state)
    out.scheduled_spec_decode_tokens={}
    out.kv_connector_metadata.bw_imported={}
    assert not plan(out,state)

@pytest.mark.parametrize("full,width",[(True,1),(True,2),(False,None)])
def test_before_metadata(full,width):
    torch=pytest.importorskip("torch")
    out,state=make()
    buf=torch.full((4,),-7,dtype=torch.int32)
    runner=S(cudagraph_manager=S(),input_buffers=S(input_ids=buf))
    module=S(get_uniform_decode_token_count=lambda r,n,q,p:q if r*q==n and not p else None)
    gate=S(rank=1)
    alt,q=classify(runner,module,gate,out,state,None,False,lambda dummy,q:q)
    assert q==1 and not alt.has_prefill and not alt.is_prefilling_np.any()
    assert state.has_prefill and state.is_prefilling_np[1] and buf.tolist()==[-7]*4
    desc=S(uniform_token_count=width,num_tokens=4,num_reqs=4)
    if width==2:
        with pytest.raises(ValueError):stage(runner,gate,out,alt,desc,full)
        assert buf.tolist()==[-7]*4
    else:
        stage(runner,gate,out,alt,desc,full)
        assert buf.tolist()==[-7,35,-7,-7]
    assert gate.inputs is None

def test_width_only_overrides_idle_slot():
    def origin(m,r,n,q,d,k,**kw):return (r,n,q,kw)
    call=align(origin)
    m=S()
    assert call(m,2,4,2,4,3)==(2,4,2,{})
    for n in (1,2,1):
        m._bw_idle_width=n
        assert call(m,1,2,2,4,0,max_query_len=2,uniform_decode=True)==(1,n,n,dict(max_query_len=n,uniform_decode=n==2))
        assert m._bw_idle_width is None
    m._bw_idle_width=1
    with pytest.raises(ValueError):call(m,2,2,1,4,1)

@pytest.mark.parametrize("native",[False,True])
def test_unpad_only_imported_prompt(native):
    from vllm_patches.mtp_join import receive
    p=dict(bw_whole=True,bw_native=native,bw_size=2,bw_cut=2,bw_first=88,transfer_id="abc")
    req=S(num_prompt_tokens=3,num_tokens=3,num_computed_tokens=2,prompt_token_ids=[17,11,88],kv_transfer_params=p)
    out=S(num_scheduled_tokens={"r":2,"other":2},total_num_scheduled_tokens=4,scheduled_spec_decode_tokens={"r":[-1],"other":[7]})
    assert receive(out,"r",req,(2,"abc",0))==(88 if native else None)
    assert out.total_num_scheduled_tokens==3 and out.num_scheduled_tokens==dict(r=1,other=2)
    assert out.scheduled_spec_decode_tokens==dict(other=[7])

@pytest.mark.parametrize("draft,ticket",[(3,"abc"),(-1,"wrong")])
def test_leave_actual_or_unverified(draft,ticket):
    from vllm_patches.mtp_join import receive
    p=dict(bw_whole=True,bw_native=True,bw_size=2,bw_cut=2,bw_first=88,transfer_id="abc")
    req=S(num_prompt_tokens=3,num_tokens=3,num_computed_tokens=2,prompt_token_ids=[17,11,88],kv_transfer_params=p)
    out=S(num_scheduled_tokens={"r":2},total_num_scheduled_tokens=2,scheduled_spec_decode_tokens={"r":[draft]})
    assert receive(out,"r",req,(2,ticket,0)) is None
    assert out.total_num_scheduled_tokens==out.num_scheduled_tokens["r"]==2 and out.scheduled_spec_decode_tokens==dict(r=[draft])
