from types import SimpleNamespace as S
from vllm_patches import prefill_steps as steps

class Event:
    ready=False
    def __init__(self,enable_timing):
        self.bound=False
        assert enable_timing
    def record(self):self.bound=True
    def query(self):return self.ready
    def elapsed_time(self,other):
        assert self.bound and other.bound
        return 3.5

class Base:
    def __init__(self,*args):pass
    def build_connector_meta(self,out):return S()
    def on_new_request(self,request):return 1
    def request_finished_all_groups(self,request,blocks):return 2
    def bind_connector_metadata(self,metadata):return 3
    def wait_for_save(self):return 4
    def clear_connector_metadata(self):return 5

class TestConnector(steps.PrefillSteps,Base):
    __test__=False

def test_draining(monkeypatch):
    output=[]
    monkeypatch.setattr(steps,"emit",lambda kind,ids,**kwargs:output.append((kind,ids,kwargs)))
    monkeypatch.setenv("BW_STEPS","1")
    c=TestConnector(S(kv_transfer_config=S(is_kv_producer=True)),None,None)
    c.batch_timer=steps.BatchTimer(Event)
    req=S(request_id="a",kv_transfer_params={"transfer_id":"first"})
    req2=S(request_id="b",kv_transfer_params={"transfer_id":"next"})
    assert c.on_new_request(req)==1
    c.on_new_request(req2)
    out=S(total_num_scheduled_tokens=9,num_scheduled_tokens={"b":6,"a":2,"d":1})
    m=c.build_connector_meta(out)
    assert m.bw_profile_batch[:4]==(1,9,["next","first"],[6,2])
    assert c.bind_connector_metadata(m)==3
    assert c.wait_for_save()==4
    assert c.clear_connector_metadata()==5
    assert not output and len(c.batch_timer.pending)==1
    assert c.request_finished_all_groups(req,[])==2
    assert list(c.pending_steps)==["b"]
    c.batch_timer.pending[0][1].ready=True
    c.bind_connector_metadata(S())
    assert len(output)==1 and output[0][0]=="P_batch" and output[0][1]==["next","first"]
    assert output[0][2]["gpu_ms"]==3.5
    assert not c.batch_timer.pending

def test_skip(monkeypatch):
    for side,active in ((True,"0"),(False,"1")):
        monkeypatch.setenv("BW_STEPS",active)
        c=TestConnector(S(kv_transfer_config=S(is_kv_producer=side)),None,None)
        c.on_new_request(S(request_id="u",kv_transfer_params={"transfer_id":"first"}))
        assert not c.pending_steps
        assert not hasattr(c.build_connector_meta(S()),"bw_profile_batch")

def test_consumer_filters_decode(monkeypatch):
    monkeypatch.setenv("BW_D_STEPS","1")
    cfg=S(kv_transfer_config=S(is_kv_producer=False),parallel_config=S(data_parallel_size=1))
    c=TestConnector(cfg,None,None)
    req=S(request_id="a",kv_transfer_params={"transfer_id":"x"},num_computed_tokens=4224,num_prompt_tokens=4351)
    c.on_new_request(req)
    step1=c.build_connector_meta(S(total_num_scheduled_tokens=68,num_scheduled_tokens={"z":4,"a":64}))
    assert step1.bw_profile_batch[:4]==(1,68,["x"],[64])
    req.num_computed_tokens+=64
    step2=c.build_connector_meta(S(total_num_scheduled_tokens=70,num_scheduled_tokens={"z":7,"a":63}))
    assert step2.bw_profile_batch[:4]==(2,70,["x"],[63])
    assert not c.pending_steps and not c.pending_prompts
    step3=c.build_connector_meta(S(total_num_scheduled_tokens=1,num_scheduled_tokens={"a":1}))
    assert not hasattr(step3,"bw_profile_batch")
    assert c.request_finished_all_groups(req,[])==2

def test_hetero_steps(monkeypatch):
    output=[]
    monkeypatch.setattr(steps,"emit",lambda kind,ids,**kwargs:output.append((kind,ids,kwargs)))
    monkeypatch.setenv("BW_HET_PROFILE","core")
    cfg=S(kv_transfer_config=S(is_kv_producer=False),parallel_config=S(data_parallel_size=4,data_parallel_rank=3))
    c=TestConnector(cfg,None,None)
    assert c.trace_d and c.trace_rank==3
    c.batch_timer=steps.BatchTimer(Event,side="D",rank=c.trace_rank)
    req=S(request_id="a",kv_transfer_params={"transfer_id":"x"},num_computed_tokens=4224,num_prompt_tokens=4351)
    c.register_prompt(req)
    m=c.build_connector_meta(S(total_num_scheduled_tokens=129,num_scheduled_tokens={"a":127,"z":2}))
    assert c.bind_connector_metadata(m)==3
    c.batch_timer.running[1].ready=True
    c.wait_for_save()
    assert len(output)==1 and output[0][:2]==("D_rank_batch",["x"])
    assert output[0][2]["counts"]==[127] and output[0][2]["rank"]==3
    assert not c.pending_prompts
