import asyncio
import socket
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from scripts.deploy import conductor
from vllm_patches.handoff import announce

@pytest.mark.skipif(not hasattr(socket,"AF_UNIX"),reason="requires Unix datagrams")
def test_probe(tmp_path,monkeypatch):
    async def exercise():
        monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
        replies=[]
        pending=asyncio.Event()
        async def post(req):
            obj=await req.json()
            params=obj["kv_transfer_params"]
            if params["do_remote_decode"]:
                replies.append("P")
                pending.set()
                return web.json_response({"choices":[{"finish_reason":"length"}]})
            replies.append("D")
            hit=obj["messages"][0]["content"]=="hit"
            stream=web.StreamResponse(headers={"Content-Type":"text/event-stream"})
            await stream.prepare(req)
            await asyncio.sleep(.03)
            announce(params["transfer_id"],5280 if hit else 0,5900,0 if hit else 5808)
            if not hit:await asyncio.wait_for(pending.wait(),2)
            await stream.write(('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n').encode())
            await stream.write_eof()
            return stream
        async def query(req):
            return web.json_response({"0":{"engine_id":"p","worker_addr":dict.fromkeys("0123","l")}})
        async def metrics(req):
            return web.Response(text="vllm:kv_cache_usage_perc 0.1")
        backend=web.Application()
        backend.router.add_get("/metrics",metrics)
        backend.router.add_get("/query",query)
        backend.router.add_post("/v1/chat/completions",post)
        async with TestServer(backend) as server:
            base=str(server.make_url("/")).rstrip("/")
            monkeypatch.setattr(conductor,"P",base)
            monkeypatch.setattr(conductor,"D",base)
            async with TestClient(TestServer(conductor.app("pd",base))) as client:
                for prompt in ("hit","miss"):
                    res=await client.post("/v1/chat/completions",json={"messages":[{"role":"user","content":prompt}],"stream":True,"max_tokens":9},headers={"X-Session":"t","X-BW-Variant":"resident"})
                    assert res.status==200 and "[DONE]" in await res.text()
                assert replies==["D","D","P"]
                info=await (await client.get("/state")).json()
                assert info["counts"]["ppd_complete"]==1 and info["inflight"]==0
                assert not list(tmp_path.iterdir())
    asyncio.run(asyncio.wait_for(exercise(),6))
