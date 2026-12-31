from eight.answer_check import score,first_difference

def test_answers():
    assert score(0,"42") and not score(0,"142")
    assert score(3,"**4P4D**") and not score(3,"4P4D or 2P6D")
    assert score(2,"`X-BW1000-CANARY-7492`")
    assert score(1,'```python\ndef multiply(x, y):\n    """desc"""\n    return y*x\n```')
    assert not score(1,"def multiply(x,y):\n    return x")
    assert not score(1,"def multiply(x,y):\n    fn()\n    return x*y")
    assert not score(1,"def multiply(x,y):\n    return x+")

def test_first_diff():
    a=dict(ids=[1,2],text="xy",logp=[-.01,-.1],candidates=[[{"token":"x","logprob":-.01}]])
    b=dict(a,ids=[1],text="x",logp=[-.01])
    assert first_difference(a,a)["strict"]
    d=first_difference(a,b)
    assert not d["strict"] and d["first_diff"]==1
