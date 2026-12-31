import asyncio
from contextlib import asynccontextmanager
import json
import time

from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
from serving.gateway import CHAT,RENDER,Gateway
from serving.ledger import Ledger

BODY={"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"private demo input"}],"max_tokens":10,"seed":47}

def base(server):return str(server.make_url("/")).rstrip("/")

class Backend:
    def __init__(self):
        self.requests=[]
        self.renders=[]
        self.issues=[]
        self.pings=[]
        self.flag="normal"
        self.healthy=True
        self.ids=[83]*1650
        self.entered=asyncio.Event()
        self.release=asyncio.Event()
        self.canary=True
        self.auth=[]
        self.boot="one"
        self.cancels=[]
        self.rank=[]
        self.profile="core"
        self.plan="ppd"
        self.probes=[]

    async def handle(self,r):
        self.auth.append(r.headers.get("Authorization"))
        if r.path=="/health":
            if self.flag=="stale":await self.release.wait()
            return web.Response(status=200 if self.healthy else 503,headers={"X-BW-Instance":self.boot,"X-BW-Stack":self.profile})
        if r.path.startswith("/_bw/decision/"):
            tid=r.path.split("/")[-1]
            self.probes.append(tid)
            if self.plan=="delay":await self.release.wait()
            return web.json_response(dict(tid=tid,rank=int(self.rank[-1]),n=len(self.ids),
                local=1056 if self.plan=="invalid" else 3168,route="ppd" if self.plan=="invalid" else self.plan,
                reason={"restore":"archive","pd":"no_resident_prefix"}.get(self.plan,"resident")))
        if r.path.startswith("/_bw/cancel/"):
            self.cancels.append(r.path.rsplit("/",1)[-1])
            return web.json_response({"state":"cancelled"})
        if r.path=="/v1/models":
            return web.json_response(dict(data=[dict(id=BODY["model"])]))
        data=await r.json()
        if r.path in (RENDER,"/tokenize"):
            self.renders.append(data)
            if self.flag=="bad_render":return web.Response(status=503)
            if self.flag=="invalid":return web.json_response({"error":{"message":"bad args"}},status=400)
            return web.json_response({"token_ids" if r.path==RENDER else "tokens":self.ids})
        if r.path=="/v1/completions":
            if data.get("prompt")=="OK":
                self.pings.append(r.headers.get("X-Data-Parallel-Rank"))
                if not self.canary:return web.Response(status=503)
            else:
                self.issues.append(data)
                if self.flag=="block":
                    self.entered.set()
                    await self.release.wait()
                if self.flag=="bad_prepare":return web.Response(status=502)
                if self.flag=="early_stop":return web.json_response(dict(choices=[dict(finish_reason="stop")]))
            return web.json_response(dict(usage=dict(prompt_tokens=len(data["prompt"]),completion_tokens=1),
                                          choices=[dict(text="hidden",finish_reason="length")]))
        assert r.path==CHAT
        self.requests.append(data)
        self.rank.append(r.headers.get("X-Data-Parallel-Rank"))
        if self.flag=="failed":return web.Response(status=500)
        if self.flag=="rejected":return web.json_response({"error":{"message":"invalid schema"}},status=400)
        if self.flag=="slow":
            self.entered.set()
            await self.release.wait()
        item={"role":"assistant","content":"OK"}
        if not data.get("stream"):
            if self.flag=="malformed":return web.json_response({"choices":[{}]})
            return web.json_response(dict(choices=[dict(index=i,message=item,finish_reason="stop") for i in range(data.get("n",1))],
                                          kv_transfer_params={"internal":"hidden"},usage={"completion_tokens":1}))
        stream=web.StreamResponse(headers={"Content-Type":"text/event-stream"})
        await stream.prepare(r)
        async def event(delta,finish=None):
            raw=json.dumps(dict(choices=[dict(index=0,delta=delta,finish_reason=finish)],kv_transfer_params={"secret":"hidden"}),ensure_ascii=False).encode()
            await stream.write(b"data: "+raw[:10])
            await stream.write(raw[10:]+b"\n\n")
        await event({"reasoning":"分析内容"})
        self.entered.set()
        if self.flag=="partial":return stream
        if self.flag=="early_done":
            await stream.write(b"data: [DONE]\n\n")
            return stream
        if self.flag=="stall":
            await self.release.wait()
            return stream
        if self.flag=="error_stream":
            await stream.write(b'data: {"error":{"message":"failed"}}\n\n')
            return stream
        await event({"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{"}}]})
        await event({"tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"tool_calls")
        await stream.write(b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n')
        return stream

    def app(self):
        app=web.Application()
        app.router.add_route("*","/{path:.*}",self.handle)
        return app

@asynccontextmanager
async def pair(group="a"):
    node=Backend()
    async with TestServer(node.app()) as p,TestServer(node.app()) as d:
        row=dict(name=group,p=base(p),d=base(d),cold=1,slots=3,rate=3500)
        try:yield node,row
        finally:node.release.set()

@asynccontextmanager
async def service(d,rows,*,key=None,timeout=2.,lease=4.,recovery=.04,interval=60.,ping=.2):
    cfg=d/"pools.json"
    cfg.write_text(json.dumps(rows))
    db=Ledger(d/"private"/"ledger.db",lease=lease,clock=time.monotonic)
    g=Gateway(cfg,db,token=key,interval=interval,recovery=recovery,read_timeout=timeout,ping=ping)
    async with TestClient(TestServer(g.application(),handler_cancellation=True)) as client:
        yield client,g
