import asyncio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
from scripts.deploy import conductor
from vllm_patches.packet_store import chunk_plan

class View:
    ndim=2
    def __init__(self,rows,width,offset):
        self.shape=rows,width
        self.offset=offset
    def __len__(self):return self.shape[0]
    def data_ptr(self):return self.offset
    def element_size(self):return 1
    def stride(self,axis):return (self.shape[1]+16,1)[axis]

def test_chunking():
    a=View(5,20,2048)
    b=View(6,8,32)
    packets=list(chunk_plan([a,b],[[2,4],[1,3]],32,16))
    assert [size for _,size in packets]==[20,28,8]
    assert packets[0][0]==[(2120,0,4),(2136,4,1)]
    assert packets[1][0]==[(2192,0,4),(2208,4,1),(56,5,2)]
    assert packets[-1][0]==[(104,0,2)]

@pytest.mark.parametrize("ids",[[0],[-1],[5],[3,3]])
def test_bad_id(ids):
    with pytest.raises(ValueError):list(chunk_plan([View(5,16,0)],[ids],32,16))

def test_admission(monkeypatch):
    async def run():
        monkeypatch.setenv("BW_QOS","1")
        monkeypatch.setenv("BW_COLD","1")
        monkeypatch.setenv("BW_FEEDBACK","yes")
        monkeypatch.setenv("BW_BRIDGE","yes")
        monkeypatch.setenv("BW_BRIDGE_CACHE","1")
        visits=[]
        blocker=asyncio.Event()
        start=asyncio.Event()
        async def post(request):
            r=await request.json()
            text=r["messages"][0]["content"]
            if r["kv_transfer_params"]["do_remote_decode"]:
                visits.append((text[0],r.get("priority")))
                if text.startswith("A"):
                    start.set()
                    await blocker.wait()
            else:
                assert request.headers["X-data-parallel-rank"]==str(int(text[-1])%4)
            return web.json_response(dict(choices=[dict(finish_reason="length")]))
        async def metrics(req):
            return web.Response(text="vllm:kv_cache_usage_perc 0.2")
        svc=web.Application()
        svc.router.add_get("/metrics",metrics)
        svc.router.add_post("/v1/chat/completions",post)
        async with TestServer(svc) as server:
            base=str(server.make_url("/")).rstrip("/")
            monkeypatch.setattr(conductor,"P",base)
            monkeypatch.setattr(conductor,"D",base)
            app=conductor.app("pd",base)
            async with TestClient(TestServer(app)) as client:
                async def request(ch,i,turn):
                    r=await client.post("/v1/chat/completions",json=dict(messages=[dict(role="user",content=ch*1050+str(i))]),
                        headers={"X-Session":f"test-{i}","X-Turn":str(turn),"X-BW-Variant":"admit"})
                    assert r.status==200
                    await r.read()
                await request("C",6,0)
                a=asyncio.create_task(request("A",4,0))
                await start.wait()
                b=asyncio.create_task(request("B",5,0))
                await request("C",6,1)
                assert visits==[("C",None),("A",None),("C",-1)]
                blocker.set()
                await asyncio.gather(a,b)
                assert visits[-1]==("B",None)
                assert app["router"].waiting==app["router"].p_waiters==app["router"].probes==app["router"].inflight==0
    asyncio.run(asyncio.wait_for(run(),8))
