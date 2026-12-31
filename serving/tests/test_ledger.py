from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from serving.config import Pair
from serving.ledger import Ledger,Denied,boundary
from serving.protocol import identity

P=Pair("primary","http://127.0.0.1:8800","http://127.0.0.1:8801",slots=3,cold=1,tokens=5000,rate=2000.)
S=Pair("spare","http://127.0.0.1:8810")
IDS=[31]*1630
KEY=identity("scope","sample")

@pytest.fixture()
def db(tmp_path):
    time=[100.]
    v=Ledger(tmp_path/"active.db",lambda:time[0],lease=3.,history=5.,max_entries=2)
    v.time=time
    v.mark(P.key,True)
    return v

def deny(db,code,reason,*args,**kwargs):
    with pytest.raises(Denied) as e:db.reserve(*args,**kwargs)
    assert (e.value.status,e.value.reason)==(code,reason)

def test_pressure_lanes_and_rank(db):
    h=db.reserve([P],"id",KEY,IDS)
    assert h.lane=="cold" and h.local==0
    deny(db,409,"session_busy",[P],"busy",KEY,[1])
    deny(db,429,"capacity",[P],"cold","second",IDS)
    assert db.decoded(h)
    a=db.reserve([P],"new","second",IDS)
    assert db.finish(h,IDS,True)
    b=db.reserve([P],"next",KEY,IDS+[4])
    assert b.rank==h.rank and b.local==1584 and b.tokens==47 and b.lane=="warm"
    assert db.finish(a,IDS,False)
    assert db.finish(b,IDS,True)
    c=db.reserve([P],"changed",KEY,[2]+IDS)
    assert c.lane=="cold"
    assert db.finish(c,IDS,False)
    assert not db.finish(c,IDS,True)
    assert db.status()["sessions"]==1
    db.time[0]+=6
    assert db.status()["sessions"]==0
    assert db.reserve([P],"changed2",KEY,IDS+[1]).lane=="cold"

def test_failover_and_lease(db):
    h=db.reserve([P],"old",KEY,IDS)
    db.time[0]+=2
    assert db.renew(h)
    db.time[0]+=2
    deny(db,409,"session_busy",[P],"fast",KEY,IDS)
    db.time[0]+=2
    assert not db.renew(h) and not db.decoded(h)
    db.mark(P.key,False,"lost",1.)
    deny(db,503,"no_healthy_pool",[P],"off",KEY,IDS)
    db.mark(S.key,True)
    assert db.probe(P.key,2.)=="blocked"
    assert not db.mark(P.key,True)
    replacement=db.reserve([P,S],"new",KEY,IDS)
    assert replacement.pool==S.key and db.status()["counters"]["expired"]==1
    assert not db.finish(h,IDS,True) and db.finish(replacement,IDS,True)
    db.time[0]+=2
    assert db.probe(P.key,2.)=="recover" and db.probe(P.key,2.)=="blocked"
    assert not db.mark(P.key,True,started=108.)
    assert db.mark(P.key,True,started=108.,verified=True)
    assert db.status()["pools"][P.key]["epoch"]==0
    assert db.reserve([P,S],"affine",KEY,IDS).pool==S.key

def test_no_stale_recovery(db):
    h=db.reserve([P],"old",KEY,IDS)
    db.time[0]+=1
    db.mark(P.key,False,"timeout",0)
    assert not db.mark(P.key,True,started=100.,verified=True)
    assert db.finish(h,IDS,True)
    assert db.status()["sessions"]==0 and not db.status()["pools"][P.key]["ready"]
    db.mark(P.key,True)
    db.time[0]+=11
    assert db.probe(P.key,2.)=="recover"
    assert db.status()["pools"][P.key]["epoch"]==0

def test_budgets(db):
    deny(db,429,"first_token_budget",[P],"budget","",IDS,814)
    deny(db,429,"capacity",[replace(P,tokens=1400)],"size","",IDS)
    deny(db,429,"capacity",[replace(P,lane="warm")],"hot","",IDS)
    deny(db,503,"no_healthy_pool",[replace(P,drain=True)],"drain","",IDS)
    a=db.reserve([P],"multiple","",[1],choices=3)
    deny(db,429,"capacity",[P],"over","",[2])
    assert db.finish(a,[],False)
    db.mark(S.key,True)
    pairs=[replace(P,lane="warm"),replace(S,lane="cold")]
    assert db.reserve(pairs,"verylong","",IDS).pool==S.key
    assert db.reserve(pairs,"veryshort","",[1]).pool==P.key

def test_two_writers_same_slot(db):
    b=Ledger(db.path,clock=db.clock)
    def run(i):
        try:return (db if i%2 else b).reserve([P],str(i),KEY,IDS)
        except Denied as e:return e.status
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(run,range(8)))
    assert rows.count(409)==7
    assert db.status()["load"][P.key]["active"]==1

def test_bounded_sessions_and_generation(db):
    for i in range(4):
        k=identity("scope",str(i))
        h=db.reserve([P],str(i),k,IDS)
        db.time[0]+=.01
        db.finish(h,IDS,True)
    assert db.status()["sessions"]==2
    p=replace(P,generation="updated")
    db.mark(p.key,True)
    assert db.reserve([p],"updated",k,IDS).lane=="cold"
    assert boundary(IDS)[0]==1584 and boundary([1]*528)[0]==0
