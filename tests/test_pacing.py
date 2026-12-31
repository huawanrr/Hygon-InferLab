from scripts.deploy.conductor import Router,select_gate,spare_decode,parallel_pd
import pytest

@pytest.mark.parametrize("name",["paced","pipelined","adaptive"])
def test_separation(name):
    r=Router("pd")
    assert select_gate(r,name,"a",False,False) is r.cold
    assert select_gate(r,name,"a",True,False) is r.cold
    r.remember("a","y"*1100)
    assert select_gate(r,name,"a",True,True) is None
    assert select_gate(r,name,"a",True,False) is r.rewrite
    assert select_gate(r,name,"a",False,False) is r.cold
    assert select_gate(r,name,"b",True,False) is r.cold
    assert r.cold is not r.rewrite
    assert select_gate(r,"admit","a",True,False) is r.cold
    assert select_gate(r,"spill","a",True,True) is None
    assert select_gate(r,"both","a",False,False) is None

def test_choice():
    r=Router("pd")
    assert not spare_decode(r)
    r.p_waiters=1
    assert spare_decode(r)
    for k,value in (("probes",1),("inflight",5),("pressure",.8),("tpot",.031)):
        setattr(r,k,value)
        assert not spare_decode(r)
        setattr(r,k,0)
        assert spare_decode(r)

@pytest.mark.parametrize("variant,dual",[("admit",False),("joint",True),("slack",False),("joint_slack",True)])
def test_single_queue(variant,dual):
    r=Router("pd")
    r.remember("a","b"*1024)
    assert select_gate(r,variant,"a",True,False) is r.cold
    assert select_gate(r,variant,"a",False,False) is r.cold
    assert select_gate(r,variant,"a",True,True) is None
    assert not parallel_pd(variant,False,"pd",False)
    assert not parallel_pd(variant,True,"pd",True)
    assert not parallel_pd(variant,True,"ppd",False)
    assert parallel_pd(variant,True,"pd",False)==dual
