from eight.idle import confirm_allocations
import pytest

def events(loads):
    return [dict(n=4097,external=j,stamp=i) for i,j in enumerate(loads)]

def test_resume():
    assert confirm_allocations(events([4096,0]),4097)==4096
    assert confirm_allocations(events([0]),4097)==0
    with pytest.raises(ValueError):confirm_allocations(events([2048,0])[::-1],4097)
    with pytest.raises(ValueError):confirm_allocations(events([2048,0]),4099)

@pytest.mark.parametrize("loads",[[],[4096],[4097,0],[2048,2048],[0,0],[-1],[2048,0,0]])
def test_invalid(loads):
    with pytest.raises(ValueError):confirm_allocations(events(loads),4097)
