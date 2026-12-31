import pytest
from vllm_patches.cadence import Cadence

def test_receive_wait_and_batch():
    c=Cadence()
    c.start(1,0,{"a"})
    assert c.acquire("a","A",3) and c.open=="idle"
    c.advance(123,True)
    for index in range(3):
        c.start(1.1+index*.1,6,{"x","b"})
        assert not c.acquire("x","X",3)
        assert not c.acquire("b","B",3)
        c.advance(7,False)
    c.start(1.4,4,{"b","c"})
    assert not "x" in c.wait
    assert c.acquire("b","B",3) and c.open=="steps"
    assert c.acquire("c","C",3)
    assert c.released==["B","C"] and not c.wait
    assert c.reasons["B"]["delay"]==pytest.approx(.3)
    assert c.reasons["C"]["delay"]==0

@pytest.mark.parametrize("period",[0,-2,True,6.1,"12",41])
def test_bad_period(period):
    c=Cadence()
    c.start(1,0,set())
    with pytest.raises(ValueError):c.acquire("id","tid",period)

def test_no_starvation():
    c=Cadence()
    c.start(2,2,set())
    c.advance(12,True)
    c.start(2.5,2,{"q"})
    assert not c.acquire("q","Q",40)
    c.advance(0,False)
    assert not c.free
    c.start(2.621,2,{"q"})
    assert c.acquire("q","Q",40) and c.open=="time"
    c.advance(128,True)
    c.start(2.622,0,{"z"})
    assert c.acquire("z","Z",40) and c.open=="idle"
