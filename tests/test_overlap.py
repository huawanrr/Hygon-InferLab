import asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer,TestClient
from scripts.deploy import conductor

def test_fingerprints():
    r=conductor.Router("pd")
    assert not r.longer("a","x"*1000)
    r.remember("a","x"*1000)
    assert r.longer("a","x"*770+"new question")
    assert not r.longer("a","x"*300)
    assert not r.longer("a","Y"+"x"*1000)
    assert not r.longer("b","x"*1000)

def test_parallel(monkeypatch):
    monkeypatch.setenv("BW_QOS","1")
    monkeypatch.setenv("BW_FEEDBACK","yes")
    async def test():
        signal=asyncio.Event()
        sent=[]
        pairs=[]
        async def post(req):
            data=await req.json()
            kv=data["kv_transfer_params"]
            pairs.append(kv["transfer_id"])
            if kv["do_remote_decode"]:
                await asyncio.wait_for(signal.wait(),1)
                sent.append(data.get("priority"))
                return web.json_response(dict(choices=[dict(finish_reason="length")]))
            signal.set()
            return web.Response(body=b'data: {"choices":[{"delta":{"content":"reply"}}]}\n\ndata: [DONE]\n\n',content_type="text/event-stream")
        async def query(req):
            return web.json_response({"0":{"engine_id":"p","worker_addr":dict.fromkeys("0123","l")}})
        async def metrics(req):
            return web.Response(text="vllm:kv_cache_usage_perc 0.1")
        backend=web.Application()
        backend.router.add_post("/v1/chat/completions",post)
        backend.router.add_get("/query",query)
        backend.router.add_get("/metrics",metrics)
        async with TestServer(backend) as server:
            base=str(server.make_url("/")).rstrip("/")
            monkeypatch.setattr(conductor,"P",base)
            monkeypatch.setattr(conductor,"D",base)
            async with TestClient(TestServer(conductor.app("pd",base))) as client:
                for i,txt in enumerate(["x"*1000,"x"*1210,"z"*1000]):
                    signal.clear()
                    req=dict(stream=True,messages=[dict(role="user",content=txt)],max_tokens=12)
                    res=await client.post("/v1/chat/completions",json=req,headers={"X-Session":"a","X-Turn":str(i),"X-BW-Variant":"overlap"})
                    assert res.status==200 and (await res.text()).count("[DONE]")==1
                    assert pairs[-1]==pairs[-2]
                assert sent==[None,-1,None]
    asyncio.run(asyncio.wait_for(test(),10))
