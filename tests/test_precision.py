import pytest
from compare_tokens import compare

def sample():
    return dict(ids=[1,2],tokens=["X","Y"],text="XY",logp=[-.25,-.5],usage=dict(completion_tokens=2))

def test_compare():
    a,b=sample(),sample()
    assert compare(a,b)["passed"]
    b["logp"][0]+=.0009
    assert compare(a,b)["passed"]
    b["logp"][0]+=.0002
    assert compare(a,b)["match"] and not compare(a,b)["passed"]
    b["ids"][0]=8
    assert not compare(a,b)["match"] and compare(a,b)["max_abs_logp"] is None

@pytest.mark.parametrize("kind",["ids","logp","usage","nan","tokens"])
def test_bad_trace(kind):
    a,b=sample(),sample()
    if kind=="usage":b["usage"]["completion_tokens"]=0
    elif kind=="nan":b["logp"][1]=float("nan")
    else:b[kind].pop()
    with pytest.raises(ValueError):compare(a,b)
