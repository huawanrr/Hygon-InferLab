import asyncio
import json
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pytest
from .fake import BODY,pair,service
from serving.gateway import CHAT
from serving.ledger import Ledger
from serving.config import Pair
from serving.protocol import context_limit
from serving.tickets import Ticket,TicketControl,CANCEL

@pytest.mark.parametrize("n",[1,16,17,35,527,528,544,545])
def test_no_invented_page_on_short_history(tmp_path,n):
    db=Ledger(tmp_path/"state",clock=time.monotonic)
    p=Pair("local","http://127.0.0.1:8111")
    db.mark(p.key,True,instance="boot")
    ids=[5]*n
    h=db.reserve([p],"one","s",ids)
    assert db.finish(h,ids,True)
    h2=db.reserve([p],"two","s",ids+[9]*1300)
    assert h2.lane=="warm" and h2.rank==h.rank
    assert h2.local==(528 if n==545 else 0)
    assert h2.tokens==n+1300-h2.local
    db.finish(h2,ids,True)
    h3=db.reserve([p],"three","s",[3]*1800)
    assert h3.local==0 and h3.lane=="cold"

def test_timeout_does_not_forget_instance(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p],timeout=.35) as (c,g):
            sid={"X-Session":"short"}
            v.ids=[3]*35
            assert (await c.post(CHAT,json=BODY,headers=sid)).status==200
            initial=v.rank[-1]
            v.flag="slow"
            assert (await c.post(CHAT,json=BODY)).status==504
            v.release.set()
            v.flag="normal"
            v.ids=[4]*1290
            req=dict(BODY,messages=[*BODY["messages"],dict(role="assistant",content="42"),dict(role="user",content="next")])
            r=await c.post(CHAT,json=req,headers=sid)
            assert r.status==200 and r.headers["X-BW-Class"]=="warm" and r.headers["X-BW-Estimated-Prefix"]=="0"
            assert initial==v.rank[-1]
            assert (await g.status())["pools"]["a"].get("request_failures",0)==0
            v.flag="failed"
            for i in range(3):
                assert (await c.post(CHAT,json=BODY)).status==502
                await g.tick()
                assert (await g.status())["ready"]==(i<2)
            assert (await c.post(CHAT,json=BODY)).status==503
            v.flag="normal"
            await asyncio.sleep(.09)
            await g.tick()
            assert (await g.status())["pools"]["a"]["epoch"]==0
            r=await c.post(CHAT,json=req,headers=sid)
            assert r.headers["X-BW-Class"]=="warm" and r.headers["X-BW-Estimated-Prefix"]=="1056"
            v.boot="two"
            await g.tick()
            await g.tick()
            assert (await g.status())["pools"]["a"]["epoch"]==1
            r=await c.post(CHAT,json=req,headers=sid)
            assert r.headers["X-BW-Class"]=="cold" and r.headers["X-BW-Estimated-Prefix"]=="0"
    asyncio.run(run())

def test_over_limit_and_bad_d_release(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p]) as (c,g):
            assert context_limit({"max_tokens":1},[6]*65535)
            assert not context_limit({"max_completion_tokens":2},[6]*65535)
            assert not context_limit({},[6]*65536)
            for args in [dict(max_tokens=65536),dict(max_completion_tokens=65536)]:
                r=await c.post(CHAT,json=dict(BODY,**args))
                assert r.status==400 and (await r.json())["error"]["code"]=="context_length_exceeded"
            assert not v.issues and not v.requests and not v.cancels
            v.flag="rejected"
            r=await c.post(CHAT,json=BODY)
            assert r.status==400 and v.cancels==[v.issues[0]["kv_transfer_params"]["transfer_id"]]
            assert (await g.status())["ready"] and not (await g.status())["pools"]["a"]["active"]
    asyncio.run(run())

def test_lost_reservation_cancels_before_d(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p]) as (c,g):
            g.db.decoded=lambda hold:False
            r=await c.post(CHAT,json=BODY)
            assert r.status==503 and len(v.cancels)==1 and not v.requests
            assert not (await g.status())["pools"]["a"]["active"]
    asyncio.run(run())

def test_client_disconnect(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p]) as (c,g):
            v.flag="block"
            task=asyncio.create_task(c.post(CHAT,json=BODY))
            await asyncio.wait_for(v.entered.wait(),3)
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            try:
                for _ in range(100):
                    if v.cancels and not (await g.status())["pools"]["a"]["active"]:break
                    await asyncio.sleep(.02)
                assert v.cancels==[v.issues[0]["kv_transfer_params"]["transfer_id"]] and not v.requests
                assert not (await g.status())["pools"]["a"]["active"] and (await g.status())["ready"]
            finally:v.release.set()
    asyncio.run(run())

@pytest.mark.skipif(os.name!="posix",reason="P/D ownership uses Linux flock")
def test_consumer_and_gateway_claim_once(tmp_path):
    def compete(t):
        with t.lock() as f:
            if t.state(f)!=b"P":return False
            t.set(f,b"D")
            return True
    with ThreadPoolExecutor(2) as pool:
        for i in range(32):
            t=Ticket(tmp_path,"a"+format(i,"032x"))
            t.start()
            t.entry.write_bytes(b"{}")
            calls=[(compete,(t,)),(t.cancel,())]
            if i%2:calls.reverse()
            futures=[pool.submit(fn,*args) for fn,args in calls]
            if i%2:futures.reverse()
            got,cancelled=[f.result() for f in futures]
            assert (got,cancelled,t.ack.exists()) in ((True,"consumer",False),(False,"cancelled",True))
            if got:assert t.abort_unallocated() and t.ack.exists()
            t.retire()
            assert not t.owner.exists() and t.cancel()=="gone"

@pytest.mark.skipif(os.name!="posix",reason="P/D ownership uses Linux flock")
def test_internal_handoff_control(tmp_path,monkeypatch):
    token="a"+"f"*32
    monkeypatch.setenv("BW_BRIDGE",str(tmp_path))
    monkeypatch.setenv("BW_ROLE","producer")
    monkeypatch.setenv("BW_INSTANCE","boot")
    monkeypatch.setenv("BW_AGENT_PROFILE","interactive")
    monkeypatch.delenv("BW_CONTROL_TOKEN",raising=False)
    t=Ticket(tmp_path,token)
    async def run():
        async def app(scope,receive,send):
            if "completions" in scope["path"]:
                assert t.owner.read_bytes()==b"P"
                t.entry.touch()
            await send(dict(type="http.response.start",status=200))
        ctrl=TicketControl(app)
        async def call(path,method="POST",ip="127.0.0.1"):
            log=[]
            async def sink(m):log.append(m)
            scope=dict(type="http",path=path,method=method,headers=[(b"x-bw-ticket",token.encode())],client=(ip,8765))
            await ctrl(scope,None,sink)
            return log
        assert (await call(CANCEL+token,ip="10.0.0.5"))[0]["status"]==403
        assert (await call(CANCEL+"../a"))[0]["status"]==400
        assert (await call("/v1/completions"))[0]["status"]==200
        assert (await call("/v1/completions"))[0]["status"]==409
        reply=await call(CANCEL+token)
        assert json.loads(reply[1]["body"])["state"]=="cancelled" and t.ack.is_file()
        assert dict((await call("/health","GET"))[0]["headers"])=={b"x-bw-instance":b"boot",b"x-bw-stack":b"interactive"}
        await call("/reset_prefix_cache")
        after=dict((await call("/health","GET"))[0]["headers"])
        assert len(after[b"x-bw-instance"])==32 and after[b"x-bw-instance"]!=b"boot" and after[b"x-bw-stack"]==b"interactive"
    asyncio.run(run())
