from types import SimpleNamespace
import pytest
from scripts.deploy.conductor import plan_feedback
from vllm_patches.handoff import should_stay, target

@pytest.mark.parametrize("n,local,limit,stay",[(1700,0,2048,False),(1400,1056,528,True),(1409,1056,528,False),(5280,4752,528,True),(5281,4752,528,False),(5300,5300,528,False),(5391,5280,0,False),(5300,5280,9000,False)])
def test_stay(n,local,limit,stay):
    assert should_stay(local,n,limit)==stay

def test_feedback():
    r=SimpleNamespace(pressure=.1,tpot=.01,inflight=10,p_waiters=0)
    assert plan_feedback(r,"both",True)==(False,None)
    assert plan_feedback(r,"resident",True)==(False,None)
    assert plan_feedback(r,"delta",True)==(True,0)
    assert plan_feedback(r,"elastic",False)==(False,None)
    assert plan_feedback(r,"elastic",True)==(True,1056)
    r.p_waiters=5
    assert plan_feedback(r,"elastic",True)==(True,2048)
    r.tpot=.05
    assert plan_feedback(r,"elastic",True)==(True,528)
    r.pressure=.81
    assert plan_feedback(r,"elastic",True)==(True,0)
    r.pressure=.95
    assert plan_feedback(r,"elastic",True)==(False,None)

@pytest.mark.parametrize("unit",[4,16,48,176,528])
def test_subblock(unit):
    for n in range(unit+1,65000,7):
        v=target(n,unit)
        assert 0<n-v<=unit and v%unit==0 and v<n

@pytest.mark.parametrize("width",[2,4])
def test_lane(width):
    r=SimpleNamespace(pressure=.1,tpot=.02,inflight=8,p_waiters=0)
    for i in range(32):
        assert plan_feedback(r,"stripe"+str(width),True,"salt-"+str(i))==(i%width==0,1056)
        assert plan_feedback(r,"stripe"+str(width),True,f"saltsess_{i:04d}")== (i%width==0,1056)
        assert plan_feedback(r,"stripe"+str(width),False,"salt-"+str(i))==(False,None)
    r.pressure=.85
    assert plan_feedback(r,"stripe"+str(width),True,"salt-0")==(False,None)
