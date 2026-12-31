from types import SimpleNamespace as S
import pytest
from vllm_patches.first_graph import candidate,selected,install

class Flags(list):
    def copy(self):return type(self)(self)
    def fill(self,v):self[:]=[v]*len(self)

def fixture(n=1056):
    r=S(num_computed_tokens=n,num_prompt_tokens=n+1,num_tokens=n+1,prompt_token_ids=[1]*n+[7],
        kv_transfer_params=dict(bw_whole=True,bw_join=True,bw_size=n,bw_cut=n,bw_actual_local=0,bw_first=7,transfer_id="t"))
    out=S(scheduled_spec_decode_tokens={},scheduled_encoder_inputs={},kv_connector_metadata=S(bw_joins={"b":candidate(r,1)}))
    state=S(req_ids=["a","b"],has_prefill=True,num_tokens=2,num_scheduled_tokens=[1,1],
        is_prefilling_np=Flags([False,True]),prefill_len_np=[4,n+1],num_computed_prefill_tokens_np=[4,n])
    return r,out,state

@pytest.mark.parametrize("n",[1,527,528,1055,1056,1057,65534])
def test_one_join(n):
    r,out,state=fixture(n)
    assert candidate(r,1)==(n,"t") and candidate(r,2) is None
    assert selected(out,state)==("t",)
    for k,v in (("bw_whole",False),("bw_join",False),("bw_skip",True),("bw_probe",True),("bw_actual_local",None),
                ("bw_first",8),("bw_cut",n-1),("bw_size",n-1)):
        x=fixture(n)[0]
        x.kv_transfer_params[k]=v
        assert candidate(x,1) is None

def test_cold_cap():
    from vllm_patches.prefill_priority import cold_cap
    r=S(kv_transfer_params=dict(bw_yield=True,bw_whole=True,bw_chunk=1584),priority=0)
    assert cold_cap(r,4300,528)==1584 and cold_cap(r,400,528)==400 and cold_cap(r,3120,1056)==3120
    r.priority=-1
    assert cold_cap(r,4300,528)==4300

def test_mixed_only_decode():
    r,o,s=fixture()
    for k,v in (("num_tokens",4),("num_scheduled_tokens",[2,1]),("is_prefilling_np",[True,True]),("prefill_len_np",[4,1056]),
                ("num_computed_prefill_tokens_np",[4,0]),("has_prefill",False)):
        assert selected(o,S(**{**vars(s),k:v}))==()
    for k,v in (("scheduled_spec_decode_tokens",{"a":[2]}),("scheduled_encoder_inputs",{"a":[1]}),("kv_connector_metadata",None)):
        assert selected(S(**{**vars(o),k:v}),s)==()

def test_real_ids_before_decode_shape():
    r,o,s=fixture()
    class Runner:
        decode_query_len=1
        def gather_batch_req_state(self,out,dummy):return s,None
        def prepare_inputs(self,out,state,desc):
            assert state.has_prefill and state.is_prefilling_np==[False,True]
            return S(num_tokens=2,num_reqs=2,num_tokens_after_padding=4,num_reqs_after_padding=desc.rows,
                     has_prefill=True,is_prefilling_np=state.is_prefilling_np,input_ids=[89,r.prompt_token_ids[-1]])
    module=S(GPUModelRunner=Runner,CUDAGraphMode=S(FULL="full"))
    install(module)
    runner=Runner()
    assert runner.gather_batch_req_state(o,True)==(s,None)
    assert runner.gather_batch_req_state(o,False)==(s,1)
    x=runner.prepare_inputs(o,s,S(cg_mode="full",rows=4))
    assert x.input_ids==[89,7] and not x.has_prefill and not any(x.is_prefilling_np)
    assert s.is_prefilling_np==[False,True] and s.has_prefill
    y=runner.prepare_inputs(o,s,S(cg_mode="none",rows=2))
    assert y.has_prefill and y.is_prefilling_np==[False,True]
    with pytest.raises(ValueError):runner.prepare_inputs(o,s,S(cg_mode="full",rows=2))
    with pytest.raises(RuntimeError):install(module)
