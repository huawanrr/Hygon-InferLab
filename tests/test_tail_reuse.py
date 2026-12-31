from types import SimpleNamespace as S
import pytest
from vllm_patches import tail_reuse as t
from scripts.deploy.conductor import Router,select_gate,parallel_pd

def example():
    x=[bytes([i])*32 for i in (1,2)]
    cfg=dict(transfer_id="probe",bw_tail_one=True,do_remote_prefill=True,remote_engine_id="engine",remote_bootstrap_addr="where")
    r=S(kv_transfer_params=cfg,num_tokens=1153,num_prompt_tokens=1153,block_hashes=x)
    pages=[S(is_null=False,block_hash=h+(5).to_bytes(4,"big"),block_id=i+7,block_hash_num_tokens=(i+1)*528) for i,h in enumerate(x)]
    output=S(blocks=([],[],[],[],[],pages))
    m=S(coordinator=S(full_attention_group_id=5),get_computed_blocks=lambda q:("original",0,0),
        block_pool=S(cached_block_hash_to_block=S(contain=lambda h,i:7<=i<=8)))
    return m,r,output

def test_only_tail_pending():
    m,r,output=example()
    pending=[]
    def native(a,b):return output,1056,0,True
    res=t.lookup(m,r,native,528,(5,(0,1,2,3)),lambda *a,**v:pending.append(v))
    assert res[1:]==(1056,0,True) and pending[0]["expected"]==96
    r.num_tokens=r.num_prompt_tokens=1057
    assert t.lookup(m,r,native,528,(5,()))==("original",0,0,False)

@pytest.mark.parametrize("flag",["do_remote_decode","bw_probe","bw_tier","bw_skip","bw_aligned"])
def test_conflicting_mode(flag):
    m,r,output=example()
    r.kv_transfer_params[flag]=True
    assert not t.eligible(r,528)
    assert t.lookup(m,r,None,528,(5,()))==("original",0,0,False)

def test_invalidated_does_not_silently_resume():
    m,r,output=example()
    native=lambda a,b:(output,1056,0,True)
    for k,v in (("block_id",0),("block_hash_num_tokens",3),("block_hash",b"123"),("is_null",True)):
        m,r,output=example()
        setattr(output.blocks[5][0],k,v)
        with pytest.raises(ValueError):t.lookup(m,r,native,528,(5,()))
    m,r,output=example()
    with pytest.raises(ValueError):t.lookup(m,r,lambda a,b:(output,1056,0,False),528,(5,()))

def test_terminal_state(monkeypatch):
    m,r,output=example()
    ids=[[7],[8],[9],[10],[11],[12]]
    objects=[]
    monkeypatch.setattr(t,"emit",lambda *a,**k:objects.append(k))
    output.get_unhashed_block_ids_all_groups=lambda:ids
    params=dict(r.kv_transfer_params,bw_prompt=1153,bw_actual_local=1056)
    t.check_allocation(params,output,(5,(0,1,2,3)),96,528)
    assert objects[0]["groups"]==[1]*6
    for i in (0,2,3,5):
        old=ids[i]
        ids[i]=[]
        with pytest.raises(ValueError):t.check_allocation(params,output,(5,(0,1,2,3)),96,528)
        ids[i]=old
    with pytest.raises(ValueError):t.check_allocation(params,output,(5,(0,1,2,3)),92,528)

def test_joint_cold_policy():
    r=Router("pd")
    assert select_gate(r,"tail_joint","a",True,False) is r.cold
    assert select_gate(r,"tail1","a",True,False) is r.cold
    assert parallel_pd("tail_joint",True,"pd",False)
    assert not parallel_pd("tail1",True,"pd",False)
    assert not parallel_pd("tail_joint",False,"pd",False)

def test_full_prompt_only_uses_exact_prefix_size(monkeypatch):
    m,r,output=example()
    params=r.kv_transfer_params
    params.pop("bw_tail_one")
    params.update(bw_whole=True,bw_size=1152,bw_prompt=1153,bw_actual_local=1056)
    output.blocks[5].pop()
    output.blocks[5][0].block_hash_num_tokens=1056
    native=lambda a,b:(output,1056,0,True)
    result=t.lookup(m,r,native,1056,(5,(0,1,2,3)),lambda *args,**kwargs:None)
    assert result[1:]==(1056,0,True)
    ids=[[1],[2],[3],[4],[5],[6]]
    output.get_unhashed_block_ids_all_groups=lambda:ids
    monkeypatch.setattr(t,"emit",lambda *args,**kwargs:None)
    t.check_allocation(params,output,(5,(0,1,2,3)),96,1056)
    with pytest.raises(ValueError):t.check_allocation(params,output,(5,(0,1,2,3)),95,1056)
    params.update(bw_size=1151)
    assert not t.eligible(r,1056)
    params.update(bw_size=1152,bw_skip=True)
    assert not t.eligible(r,1056)
