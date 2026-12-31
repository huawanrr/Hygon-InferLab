from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from vllm_patches.bridge_async import Pending

def submitter(state,label):
    def f(obj):
        state.append(("submit",label,obj))
        done=SimpleNamespace(query=lambda:obj["ready"])
        return done,lambda:state.append(("check",label))
    return f

@contextmanager
def lease(log,key,obj):
    log.append(("locked",key))
    try:
        yield obj
        log.append(("ack",key))
    finally:
        log.append(("unlock",key))

def test_out_of_order():
    p=Pending()
    trace=[]
    a=dict(ready=False)
    b=dict(ready=True)
    p.enqueue(7,lease(trace,7,a),submitter(trace,7))
    p.enqueue(8,lease(trace,8,b),submitter(trace,8))
    assert p.completed()=={8}
    assert trace[-3:]==[("check",8),("ack",8),("unlock",8)]
    assert ("ack",7) not in trace
    assert not p.completed()
    with pytest.raises(RuntimeError):p.enqueue(7,lease(trace,7,a),submitter(trace,7))
    a["ready"]=True
    assert p.completed()=={7}
    assert trace[-3:]==[("check",7),("ack",7),("unlock",7)]
    assert not p.entries and not p.completed()

def test_failed_submit():
    p=Pending()
    trace=[]
    def fail(x):raise ValueError("untrusted shape")
    with pytest.raises(ValueError):p.enqueue(22,lease(trace,22,{}),fail)
    assert trace==[("locked",22),("unlock",22)]
    assert not p.entries

def test_no_early_release():
    p=Pending()
    trace=[]
    def fail():raise ValueError("copy differs")
    with pytest.raises(ValueError):
        p.enqueue(33,lease(trace,33,{}),lambda x:(SimpleNamespace(query=lambda:True),fail))
        p.completed()
    assert trace==[("locked",33)]
    assert 33 in p.entries
