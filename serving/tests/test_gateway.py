import asyncio
import json
import secrets
import pytest
from .fake import pair,service,BODY
from serving.gateway import CHAT

def test_body_stream_and_authorization(tmp_path,monkeypatch):
    client_key=secrets.token_hex(12)
    backend_key=secrets.token_hex(16)
    monkeypatch.setenv("TEST_BACKEND_SECRET",backend_key)
    async def run():
        async with pair() as (v,p),service(tmp_path,[dict(p,auth_env="TEST_BACKEND_SECRET")],key=client_key) as (c,g):
            assert (await c.get("/health")).status==200
            assert (await c.get("/state")).status==401
            assert (await c.post(CHAT,json=BODY)).status==401
            headers={"Authorization":"Bearer "+client_key,"X-Session":"user-foo","X-Data-Parallel-Rank":"9999"}
            assert (await c.get("/v1/models",headers=headers)).status==200
            chat=dict(BODY,stream=True,tools=[dict(type="function",function=dict(name="lookup"))],stop=["STOP!"],
                      tool_choice="auto",temperature=.45,chat_template_kwargs=dict(enable_thinking=True))
            async with c.post(CHAT,json=chat,headers=headers) as r:
                assert r.status==200 and r.headers["X-BW-Route"]=="pd-native-output"
                assert r.headers["X-BW-Class"]=="cold" and int(v.rank[-1]) in range(4)
                text=await r.text()
                assert text.count("[DONE]")==1 and "hidden" not in text
                events=[json.loads(s[6:]) for s in text.splitlines() if s and "[DONE]" not in s]
                assert events[0]["choices"][0]["delta"]["reasoning"]=="分析内容"
                assert events[-1]["usage"]["completion_tokens"]==3
                args="".join(o["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] for o in events[1:3])
                assert args=="{}" and events[2]["choices"][0]["finish_reason"]=="tool_calls"
                tid=r.headers["X-BW-Request"]
            assert v.renders==[chat] and len(v.requests)==1
            assert {k:v.requests[0][k] for k in chat}==chat and v.issues[0]["prompt"]==v.ids[:-1]
            assert v.requests[0]["kv_transfer_params"]["transfer_id"]==v.issues[0]["kv_transfer_params"]["transfer_id"]==tid
            for _ in range(60):
                if (await g.status())["sessions"]:break
                await asyncio.sleep(.01)
            async with c.post(CHAT,json=BODY,headers=headers) as r:
                assert r.status==200 and r.headers["X-BW-Class"]=="warm"
                assert v.rank[0]==v.rank[1] and v.issues[-1]["priority"]==-1
                assert "kv_transfer_params" not in await r.json()
            data=dict(BODY,n=2)
            async with c.post(CHAT,json=data,headers=headers) as r:
                assert r.status==200 and r.headers["X-BW-Native-Reason"]=="multiple_choices"
                assert len((await r.json())["choices"])==2 and len(v.issues)==2 and v.requests[-1]==data
            assert set(v.auth)=={"Bearer "+backend_key}
            assert not (await g.status())["pools"]["a"]["active"]
            for f in (tmp_path/"private").iterdir():
                blob=f.read_bytes()
                assert all(w not in blob for w in (b"private demo input",b"user-foo",backend_key.encode(),client_key.encode()))
    asyncio.run(run())

def test_bad_calls_no_interference(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p]) as (c,g):
            assert (await c.post(CHAT,data="text")).status==415
            for data in ({"kv_transfer_params":{}},{"temperature":float("nan")},{"tools":[],"chat_template":"injected"}):
                assert (await c.post(CHAT,json={**BODY,**data})).status==400
            assert not v.renders
            v.flag="invalid"
            assert (await c.post(CHAT,json=BODY)).status==400 and not v.issues
            v.flag="normal"
            assert (await c.post(CHAT,json=BODY,headers={"X-BW-First-Budget-Ms":"-2"})).status==400
            r=await c.post(CHAT,json=BODY,headers={"X-BW-First-Budget-Ms":"20"})
            assert r.status==429 and r.headers["Retry-After"]=="1"
            assert (await r.json())["error"]["code"]=="first_token_budget"
            assert not v.issues and (await g.status())["ready"]
    asyncio.run(run())

def test_slow_inflight_and_warm_reservation(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p],lease=.30) as (c,g):
            warm={"X-Session":"warm"}
            a={"X-Session":"slow"}
            assert (await c.post(CHAT,json=BODY,headers=warm)).status==200
            v.flag="block"
            inflight=asyncio.create_task(c.post(CHAT,json=BODY,headers=a))
            await asyncio.wait_for(v.entered.wait(),2)
            try:
                await asyncio.sleep(.42)
                assert (await c.post(CHAT,json=BODY,headers=a)).status==409
                assert (await c.post(CHAT,json=BODY)).status==429
                v.flag="normal"
                fast=await c.post(CHAT,json=BODY,headers=warm)
                assert fast.status==200 and fast.headers["X-BW-Class"]=="warm"
                assert (await g.status())["pools"]["a"]["cold"]==1
            finally:v.release.set()
            assert (await inflight).status==200
            assert (await g.status())["pools"]["a"]["active"]==0
    asyncio.run(run())

@pytest.mark.parametrize("mode,status",[
    ("bad_prepare",502),("early_stop",502),("malformed",502),("failed",502),("slow",504),
    ("early_done",200),("partial",200),("error_stream",200),("stall",200)
])
def test_no_duplicate_generation(tmp_path,mode,status):
    async def run():
        async with pair() as (v,p),service(tmp_path,[p],timeout=.36) as (c,g):
            v.flag=mode
            try:
                async with c.post(CHAT,json=dict(BODY,stream=status==200),headers={"X-Session":"test"}) as r:
                    assert r.status==status
                    raw=await r.text()
                    if status==200:assert "incomplete_generation" in raw and "[DONE]" not in raw
            finally:v.release.set()
            summary=await g.status()
            assert summary["ready"] and not summary["pools"]["a"]["active"] and not summary["sessions"]
            assert len(v.issues)==1 and len(v.requests)==int(mode not in ("bad_prepare","early_stop"))
            assert summary["pools"]["a"]["request_failures"]==1
            assert v.cancels==[v.issues[0]["kv_transfer_params"]["transfer_id"]]
    asyncio.run(run())

def test_down_and_recovery_needs_real_generation(tmp_path):
    async def run():
        async with pair() as (v,p),pair("b") as (w,q),service(tmp_path,[p,q]) as (c,g):
            v.flag="bad_render"
            async with c.post(CHAT,json=BODY) as r:
                assert r.status==200 and r.headers["X-BW-Pool"]=="b"
            assert not v.requests and len(w.requests)==1 and (await g.status())["pools"]["a"]["ready"]
            for _ in range(2):assert (await c.post(CHAT,json=BODY)).status==200
            assert not (await g.status())["pools"]["a"]["ready"]
            v.flag="normal"
            v.canary=False
            await asyncio.sleep(.08)
            await g.tick()
            state=await g.status()
            assert not state["pools"]["a"]["ready"] and state["pools"]["a"]["reason"]=="generation"
            assert len(v.pings)==5
            v.canary=True
            await asyncio.sleep(.08)
            await asyncio.gather(g.tick(),g.tick())
            assert (await g.status())["pools"]["a"]["ready"] and len(v.pings)==10
            assert set(v.pings)=={None,"0","1","2","3"}
            w.flag="stale"
            await g.tick()
            assert (await g.status())["pools"]["b"]["ready"]
            await asyncio.sleep(.53)
            await g.tick()
            assert not (await g.status())["pools"]["b"]["ready"]
            w.release.set()
    asyncio.run(run())

def test_hot_reload_drain_and_rollback(tmp_path):
    async def run():
        async with pair() as (v,p),pair("b") as (w,q),service(tmp_path,[p]) as (c,g):
            async def change(text):
                f=tmp_path/"next.json"
                f.write_text(text)
                f.replace(g.config)
                g.generation=-1
                await g.tick()
            v.flag="block"
            task=asyncio.create_task(c.post(CHAT,json=BODY))
            await asyncio.wait_for(v.entered.wait(),2)
            try:
                await change("[")
                assert (await g.status())["config_error"] and len(g.pairs)==1
                await change(json.dumps([dict(p,drain=True),q]))
                assert not (await g.status())["config_error"]
                async with c.post(CHAT,json=BODY) as r:assert r.status==200 and r.headers["X-BW-Pool"]=="b"
                assert len(w.requests)==1
            finally:v.release.set()
            orig=await task
            assert orig.status==200 and orig.headers["X-BW-Pool"]=="a"
            await change(json.dumps([dict(q,drain=True)]))
            assert (await c.get("/health")).status==503
            assert (await c.post(CHAT,json=BODY)).status==503
            await change(json.dumps([p]))
            assert (await c.post(CHAT,json=BODY)).status==200
    asyncio.run(run())

def test_plain_upgrade_path(tmp_path):
    async def run():
        async with pair() as (v,p),service(tmp_path,[dict(p,p="")]) as (c,g):
            async with c.post(CHAT,json=BODY) as r:
                assert r.status==200 and r.headers["X-BW-Route"]=="native"
                assert r.headers["X-BW-Native-Reason"]=="native_pool"
            assert not v.issues and v.requests==[BODY] and v.rank==[None]
    asyncio.run(run())
