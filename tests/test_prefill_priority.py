from types import SimpleNamespace as S
from vllm_patches.prefill_priority import Interleave

class Waiting(list):
    def peek_request(self):
        return self[0]

def pair():
    def request(name,priority):
        return S(priority=priority,request_id=name,kv_transfer_params=dict(transfer_id=name,bw_yield=True),
            num_computed_tokens=528 if not priority else 0,num_prompt_tokens=40000,status="Ready")
    low=request("cold",0)
    high=request("warm",-1)
    queue=S(running=[low],waiting=Waiting([high]),current_step=1,num_waiting_for_streaming_input=0,max_num_running_reqs=8,
            _is_blocked_waiting_status=lambda status:status!="Ready")
    return low,high,queue

def test_skip_only_after_full_chunk():
    low,high,q=pair()
    p=Interleave()
    low.num_computed_tokens=0
    assert p.decide(q,low,8448) is None
    low.num_computed_tokens=528
    assert p.decide(q,low,0) is None
    assert p.decide(q,high,10) is None
    assert p.decide(q,low,8448)["consecutive"]==1
    assert p.decide(q,low,8448) is None
    q.current_step+=1
    assert p.decide(q,low,8448)["consecutive"]==2
    q.current_step+=1
    assert p.decide(q,low,8448) is None
    q.current_step+=1
    assert p.decide(q,low,4224) is None
    low.num_computed_tokens+=528
    assert p.decide(q,low,4224)["consecutive"]==1

def test_no_wait_on_blocked_and_unmarked():
    low,high,q=pair()
    p=Interleave()
    high.status="remote"
    assert not p.decide(q,low,8448)
    high.status="Ready"
    q.num_waiting_for_streaming_input=7
    assert not p.decide(q,low,8448)
    q.num_waiting_for_streaming_input=0
    high.kv_transfer_params["bw_yield"]=False
    assert not p.decide(q,low,8448)
    high.kv_transfer_params["bw_yield"]=True
    low.kv_transfer_params["bw_yield"]=False
    assert not p.decide(q,low,8448)

def test_blocked_head_and_runnable_priority():
    low,high,q=pair()
    other=S(**vars(high))
    other.status="remote"
    q.waiting.insert(0,other)
    q.waiting.insert(1,S(**vars(low)))
    assert Interleave().decide(q,low,528)["ahead"]=="warm"

def test_already_scheduled_high():
    low,high,q=pair()
    q.running.insert(0,q.waiting.pop())
    assert Interleave().decide(q,low,4224) is None

def test_running_high_finishes():
    low,high,q=pair()
    q.running.append(q.waiting.pop())
    p=Interleave()
    assert p.decide(q,low,4224)["ahead"]=="warm"
    q.current_step+=1
    high.num_computed_tokens=high.num_prompt_tokens
    assert not p.decide(q,low,4224)
    high.num_computed_tokens-=1
    low.num_computed_tokens=low.num_prompt_tokens
    assert not p.decide(q,low,4224)

def test_same_tail_boundary_without_extending_a_step():
    from vllm_patches.prefill_priority import terminal_width as cap
    r=S(num_tokens=10368,num_prompt_tokens=10368,num_computed_tokens=9504)
    assert cap(r,864,528,0,0)==528
    assert cap(r,864,528,0,1)==864
    assert cap(r,516,528,0,0)==516
    assert cap(r,0,528,0,0)==0
    r.num_computed_tokens=10032
    assert cap(r,336,528,0,0)==336
    r.num_computed_tokens=0
    assert cap(r,1920,1056,8448,0)==1056
    r.num_tokens+=1
    assert cap(r,1920,1056,8448,0)==1920

def test_placement_flag_independent_of_priority(monkeypatch):
    from vllm_patches.prefill_priority import can_yield,qos_enabled
    low,_,_=pair()
    monkeypatch.setenv("BW_PREFILL_ALIGN","1")
    monkeypatch.setenv("BW_QOS","0")
    assert not qos_enabled(S(producer=True))
    monkeypatch.setenv("BW_QOS","1")
    assert qos_enabled(S(producer=True)) and not qos_enabled(S(producer=False))
    low.num_computed_tokens=low.num_prompt_tokens-528
    assert can_yield(low,528)
    low.num_computed_tokens+=1
    assert not can_yield(low,528)

def tail_case(remaining=178):
    low,high,q=pair()
    high.kv_transfer_params.update(bw_active=True,bw_whole=True)
    high.num_prompt_tokens=30096+4224+528+remaining
    gate=Interleave(528)
    assert gate.decide(q,low,1584)["consecutive"]==1
    q.running.append(q.waiting.pop())
    q.current_step+=1
    high.num_computed_tokens=30096+4224
    assert gate.decide(q,low,1584)["consecutive"]==2
    high.num_computed_tokens+=528
    q.current_step+=1
    return gate,low,high,q

def test_one_more_turn_only_for_same_active_tail():
    for n in (1,178,528):
        gate,low,high,q=tail_case(n)
        outcome=gate.decide(q,low,1584)
        assert outcome["remaining"]==n and outcome["consecutive"]==3 and outcome["ahead"]=="warm"
        for _ in range(4):
            q.current_step+=1
            assert gate.decide(q,low,1584) is None
        low.num_computed_tokens+=1584
        high.num_computed_tokens=high.num_prompt_tokens
        assert gate.decide(q,low,1584) is None

def test_third_step_never_extends_for_stale_or_new_work():
    import pytest
    with pytest.raises(ValueError):Interleave(1056)
    for n in (0,529,8448):
        gate,low,high,q=tail_case(n)
        assert not gate.decide(q,low,1584)
    for field in ("bw_active","bw_whole","bw_yield","waiting","different","blocked","no_progress","empty"):
        gate,low,high,q=tail_case()
        if field=="waiting":q.waiting.append(q.running.pop())
        elif field=="different":high.request_id="other"
        elif field=="blocked":high.priority=0
        elif field=="no_progress":
            high.num_computed_tokens-=528
            high.num_prompt_tokens-=528
        elif field=="empty":q.running.pop()
        else:high.kv_transfer_params[field]=False
        assert gate.decide(q,low,1584) is None

def test_third_step_needs_same_request_on_both_prior_turns():
    low,high,q=pair()
    gate=Interleave(528)
    assert gate.decide(q,low,528)
    q.running.append(q.waiting.pop())
    high.request_id="other"
    high.kv_transfer_params.update(bw_active=True,bw_whole=True)
    high.num_computed_tokens=39200
    q.current_step+=1
    assert gate.decide(q,low,528)
    q.current_step+=1
    high.num_computed_tokens=39800
    assert gate.decide(q,low,528) is None
