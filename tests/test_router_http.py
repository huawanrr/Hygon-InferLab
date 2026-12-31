import asyncio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from scripts.deploy import conductor

@pytest.mark.parametrize("expected,actual", [(4,4),(2,2),(2,4),(4,2),(1,1)])
def test_handoff(monkeypatch,expected,actual):
    monkeypatch.setenv("BW_MATCHED_TP",str(expected))
    async def exercise():
        seen=[]
        async def post(req):
            body=await req.json()
            seen.append(body)
            if body["kv_transfer_params"]["do_remote_decode"]:
                return web.json_response({"choices":[{"finish_reason":"length"}]})
            return web.Response(text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: {"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n',content_type="text/event-stream")
        async def query(req):
            return web.json_response({"0":{"engine_id":"p","worker_addr":dict.fromkeys("0123"[:actual],"local")}})
        backend=web.Application()
        backend.router.add_post("/v1/chat/completions",post)
        backend.router.add_get("/query",query)
        async with TestServer(backend) as server:
            base=str(server.make_url("/")).rstrip("/")
            monkeypatch.setattr(conductor,"P",base)
            monkeypatch.setattr(conductor,"D",base)
            async with TestClient(TestServer(conductor.app("pd",base))) as client:
                response=await client.post("/v1/chat/completions",json={"messages":[{"role":"user","content":"hello"}],"stream":True,"stream_options":{"include_usage":True},"max_tokens":9})
                if expected!=actual or expected not in (2,4):
                    assert response.status==503 and not seen
                    return
                assert response.status==200 and "[DONE]" in await response.text()
                assert len(seen)==2
                a,b=seen
                assert not a["stream"] and a["max_tokens"]==1 and "stream_options" not in a
                assert b["stream"] and b["max_tokens"]==9 and b["kv_transfer_params"]["remote_engine_id"]=="p"
                assert a["kv_transfer_params"]["transfer_id"]==b["kv_transfer_params"]["transfer_id"]
                state=await (await client.get("/state")).json()
                assert state["counts"]=={"pd":1,"completed":1} and state["inflight"]==0
    asyncio.run(exercise())
