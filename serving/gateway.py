import asyncio
import contextlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from aiohttp import ClientError,ClientSession,ClientTimeout,TCPConnector,web

from .config import read_config
from .tickets import CANCEL
from .ledger import Denied,StorageError
from .protocol import validate,rendered,context_limit,TooLongPrompt,native_reason,identity
from .policy import Exchange,policy

CHAT="/v1/chat/completions"
RENDER=CHAT+"/render"

def error(status,code,extra=None):
    return web.json_response({"error":{"message":code,"type":"gateway","code":code}},
        status=status,headers=extra)

class InvalidPayload(Exception):
    pass

class UpstreamError(Exception):
    def __init__(self,pair,status,body):
        self.pair=pair
        self.status=status
        self.body=body
        super().__init__(str(status))

def first_budget(req):
    val=req.headers.get("X-BW-First-Budget-Ms")
    if val is None:return None
    if not val.isascii() or not val.isdigit() or not 1<=int(val)<=600000:raise ValueError("Invalid first token budget")
    return int(val)

def clean_response(obj):
    if not isinstance(obj.get("choices",[]),list):raise InvalidPayload()
    obj.pop("kv_transfer_params",None)
    for c in obj.get("choices") or []:
        if not isinstance(c,dict):raise InvalidPayload()
        c.pop("kv_transfer_params",None)
    return obj

def route_rank_headers(p,h):
    return {**p.headers(),**({"X-Data-Parallel-Rank":str(h.rank)} if p.p else {})}

class Gateway:
    def __init__(self,config,ledger,*,token=None,interval=2.,read_timeout=80.,recovery=5.,ping=1.5,limit=128):
        self.config=Path(config)
        self.pairs=read_config(config)
        self.db=ledger
        self.token=token
        self.interval=interval
        self.recovery=recovery
        self.read_timeout=read_timeout
        self.ping=ping
        self.limit=limit
        self.started=0
        self.health_error=False
        self.closed=False
        self.finalizers=set()
        self.generation=self.config.stat().st_mtime_ns
        if min(interval,read_timeout,ping,limit,recovery)<=0:raise ValueError("Invalid watchdog limits")

    async def call(self,method,*args):
        return await asyncio.to_thread(getattr(self.db,method),*args)

    async def mark_bad(self,p,reason,epoch=None):
        return await self.call("fail",p.key,reason,self.recovery,epoch,3)

    async def cancel_offer(self,p,tid):
        timeout=ClientTimeout(total=1.)
        for attempt in range(2):
            try:
                async with self.control.post(p.p+CANCEL+tid,headers=p.headers(),timeout=timeout,allow_redirects=False) as r:
                    if r.status==200:
                        state=(await r.json()).get("state")
                        if state in ("cancelled","cancelled_before_publish","consumer","gone"):
                            return state
            except (ClientError,asyncio.TimeoutError,ValueError,AttributeError):pass
            if not attempt:await asyncio.sleep(.025)
        return "unconfirmed"

    async def status(self):
        v=await self.call("status")
        v["pools"]={p.name:{**v["pools"].get(p.key,dict(ready=False)),**v["load"].get(p.key,dict(active=0,cold=0,work=0)),
            "drain":p.drain,"lane":p.lane,"profile":p.profile,"slots":p.slots,
            "guarded_ppd_tokens":p.suffix if p.profile!="core" else 0,"mtp_tokens":int(p.profile=="interactive"),
            "mooncake":p.profile!="core","prefix_protection":p.profile!="core"} for p in self.pairs}
        v.pop("load")
        v.update(pid=os.getpid(),config_error=self.health_error,ready=any(
            e["ready"] and not e["drain"] for e in v["pools"].values()))
        return v

    async def canary(self,p):
        urls=[(p.d,None)] if not p.p else [(p.p,None)]+[(p.d,i) for i in range(4)]
        async with self.http.get(p.d+"/v1/models",headers=p.headers(),allow_redirects=False) as r:
            if r.status!=200:return False
            rows=(await r.json())["data"]
            model=rows[0]["id"]
            if not isinstance(model,str) or not model:return False
        async def run(url,rank):
            body=dict(model=model,prompt="OK",temperature=0,max_tokens=1,ignore_eos=True,stream=False)
            headers=p.headers()
            if rank is not None:headers["X-Data-Parallel-Rank"]=str(rank)
            async with await self.post(p,url+"/v1/completions",body,headers) as r:
                reply=await r.json()
                return reply["choices"][0]["finish_reason"]=="length" and reply["usage"]["completion_tokens"]==1
        result=await asyncio.gather(*(run(url,rank) for url,rank in urls),return_exceptions=True)
        return all(v is True for v in result)

    async def alive(self,p):
        begin=await self.call("timestamp")
        async def check(url):
            try:
                async with self.health.get(url+"/health",headers=p.headers(),allow_redirects=False) as r:
                    await r.read()
                    if r.headers.get("X-BW-Stack","core")!=p.profile:return None
                    return r.headers.get("X-BW-Instance","") if r.status==200 else None
            except (ClientError,asyncio.TimeoutError,OSError):return None
        status=await asyncio.gather(*(check(url) for url in (p.p,p.d) if url))
        if any(value is None for value in status):
            await self.call("fail",p.key,"health",self.recovery,None,2)
            return
        instance=identity("instance",json.dumps(status)) if all(status) else None
        timeout=max(2.,min(self.read_timeout,10.))
        mode=await self.call("probe",p.key,timeout+2)
        if mode=="blocked":return
        ok=True
        if mode=="recover":
            try:ok=await asyncio.wait_for(self.canary(p),timeout)
            except (ClientError,asyncio.TimeoutError,UpstreamError,KeyError,ValueError,IndexError,TypeError,OSError):ok=False
        await self.call("mark",p.key,ok,"" if ok else "generation",0. if ok else self.recovery,begin,mode=="recover",instance)

    async def tick(self):
        try:
            rev=self.config.stat().st_mtime_ns
            if self.generation!=rev:
                pairs=read_config(self.config)
                self.pairs=pairs
                self.generation=rev
            self.health_error=False
        except (ValueError,OSError,TypeError,AttributeError):
            self.health_error=True
        await asyncio.gather(*(self.alive(p) for p in self.pairs if not p.drain))

    async def watch(self):
        while True:
            await asyncio.sleep(self.interval)
            try:await self.tick()
            except (sqlite3.Error,StorageError,OSError,ValueError):self.health_error=True

    async def life(self,app):
        async with ClientSession(connector=TCPConnector(limit=16)) as self.control, ClientSession(connector=TCPConnector(limit=self.limit*2,keepalive_timeout=5),
                timeout=ClientTimeout(total=600,connect=3,sock_read=self.read_timeout),read_bufsize=4<<20,
                auto_decompress=True) as self.http, ClientSession(timeout=ClientTimeout(total=self.ping)) as self.health:
            await self.tick()
            watcher=asyncio.create_task(self.watch())
            try:yield
            finally:
                watcher.cancel()
                await asyncio.gather(watcher,return_exceptions=True)
                if self.finalizers:
                    await asyncio.gather(*tuple(self.finalizers),return_exceptions=True)
                self.closed=True

    def settled(self,task):
        self.finalizers.discard(task)
        if not task.cancelled() and (err:=task.exception()) is not None:
            print(json.dumps(dict(event="settlement_error",error=type(err).__name__)),flush=True)

    async def healthy(self):
        v=await self.call("status")
        return [p for p in self.pairs if not p.drain and v["pools"].get(p.key,{}).get("ready")]

    def authorize(self,req):
        if not self.token:return True
        return hmac.compare_digest(req.headers.get("Authorization","").encode(),("Bearer "+self.token).encode())

    async def probe(self,req):
        try:v=await self.status()
        except (sqlite3.Error,StorageError):return error(503,"state_unavailable")
        if req.path=="/health":
            return web.json_response(dict(ready=v["ready"]),status=200 if v["ready"] else 503)
        if not self.authorize(req):return error(401,"unauthorized")
        if req.path=="/state":return web.json_response(v)
        pairs=await self.healthy()
        if not pairs:return error(503,"no_healthy_pool")
        p=pairs[0]
        try:
            async with self.http.get(p.d+"/v1/models",headers=p.headers(),allow_redirects=False) as r:
                if r.status!=200:raise InvalidPayload()
                return web.json_response(await r.json())
        except (ClientError,asyncio.TimeoutError,ValueError,InvalidPayload):
            await self.mark_bad(p,"models")
            return error(503,"model_list_failed")

    async def post(self,p,url,body,headers=None):
        r=await self.http.post(url,json=body,headers=headers or p.headers(),allow_redirects=False)
        if r.status!=200:
            async with r:raise UpstreamError(p,r.status,await r.content.read(16384))
        return r

    async def json_from(self,p,url,body,headers=None):
        async with await self.post(p,url,body,headers) as r:
            raw=await r.json(content_type=None)
            if not isinstance(raw,dict):raise InvalidPayload()
            return raw

    async def render(self,p,data):
        if p.p and not data.get("use_beam_search"):
            doc=await self.json_from(p,p.d+RENDER,data)
            return rendered(doc)
        args={k:data[k] for k in ("messages","model","chat_template_kwargs","tools","add_generation_prompt") if k in data}
        obj=await self.json_from(p,p.d+"/tokenize",args)
        return rendered({"token_ids":obj.get("tokens")})

    async def renew(self,h,owner):
        try:
            while True:
                await asyncio.sleep(self.db.lease/3)
                if not await self.call("renew",h):
                    owner.cancel()
                    return
        except (sqlite3.Error,StorageError,OSError):
            owner.cancel()

    async def forward(self,req,data):
        tid="a"+uuid.uuid4().hex
        begin=time.monotonic()
        session=req.headers.get("X-Session","")
        if len(session)>256:return error(400,"session_too_long")
        budget=first_budget(req)
        scope=json.dumps([data.get("model"),data.get("cache_salt")],ensure_ascii=False)
        key=identity(scope,session) if session else ""
        peers=await self.healthy()
        if not peers:raise Denied(503,"no_healthy_pool")
        p=None
        h=None
        reservation=None
        owner=None
        stream=None
        ok=False
        failed=None
        exchange=None
        cancellation=None
        route=None
        reason=None
        ids=[]
        phase="render"
        first=None
        tried=[]
        try:
            for p in peers:
                try:
                    ids=await self.render(p,data)
                    break
                except TooLongPrompt:return error(400,"context_length_exceeded")
                except UpstreamError as exc:
                    if 400<=exc.status<500:raise
                except (asyncio.TimeoutError,ClientError,InvalidPayload,ValueError):
                    pass
                await self.mark_bad(p,"render")
                tried.append(p.key)
            if not ids:raise Denied(503,"render_unavailable")
            if not context_limit(data,ids):return error(400,"context_length_exceeded")
            peers=[p for p in peers if p.key not in tried]
            elapsed=(time.monotonic()-begin)*1000
            reservation=asyncio.create_task(self.call("reserve",peers,tid,key,ids,
                None if budget is None else budget-elapsed,data.get("n",1),data["messages"]))
            h=await asyncio.shield(reservation)
            owner=asyncio.create_task(self.renew(h,asyncio.current_task()))
            previous=p
            p=next(r for r in peers if r.key==h.pool)
            if previous.key!=p.key and await self.render(p,data)!=ids:
                raise Denied(503,"model_template_mismatch")
            reason=native_reason(data,ids) or ("native_pool" if not p.p else None)
            try:chosen=policy(req.headers,p,h,data,len(ids))
            except ValueError:return error(400,"invalid_cache_policy")
            if reason:
                route="native"
                if chosen.mode in ("park","wake"):return error(400,"native_cache_unsupported")
                phase="generate"
                upstream=await self.post(p,p.d+CHAT,data,route_rank_headers(p,h))
            else:
                phase="handoff"
                exchange=Exchange(self,p,h,tid,data,ids,route_rank_headers(p,h),chosen)
                upstream=await exchange.run(p.d+CHAT)
                route=exchange.route
            phase="generate"
            headers={"X-BW-Route":route,"X-BW-Pool":p.name,"X-BW-Class":h.lane,
                "X-BW-Request":tid,"X-BW-Estimated-Prefix":str(h.local),"X-BW-Stack":p.profile}
            if reason:headers["X-BW-Native-Reason"]=reason
            if exchange:
                headers.update({"X-BW-Policy":chosen.mode,"X-BW-Decision":exchange.reason})
                if exchange.local is not None:headers["X-BW-Local"]=str(exchange.local)
                if chosen.save:headers["X-BW-Archive"]="requested"
            async with upstream as res:
                if not data.get("stream"):
                    obj=await res.json(content_type=None)
                    if not isinstance(obj,dict) or obj.get("error") or len(obj.get("choices") or [])!=data.get("n",1):
                        raise InvalidPayload()
                    clean_response(obj)
                    if any(c.get("finish_reason") is None or not isinstance(c.get("message"),dict) for c in obj["choices"]):
                        raise InvalidPayload()
                    if {c.get("index") for c in obj["choices"]}!=set(range(data.get("n",1))):raise InvalidPayload()
                    result=web.json_response(obj,headers=headers)
                    ok=True
                    return result
                if res.content_type!="text/event-stream":raise InvalidPayload()
                done=False
                seen=set()
                async for buf in res.content:
                    if not buf.startswith(b"data:"):continue
                    raw=buf[5:].strip()
                    if raw==b"[DONE]":
                        if seen!=set(range(data.get("n",1))):raise InvalidPayload()
                        done=True
                    else:
                        obj=json.loads(raw)
                        if not isinstance(obj,dict) or obj.get("error"):raise InvalidPayload()
                        clean_response(obj)
                        for row in obj.get("choices",[]):
                            if type(row.get("index")) is not int or not 0<=row["index"]<data.get("n",1) or not isinstance(row.get("delta") or {},dict):
                                raise InvalidPayload()
                        for choice in obj.get("choices") or []:
                            if choice.get("finish_reason") is not None:seen.add(choice["index"])
                            delta=choice.get("delta") or {}
                            if first is None and any(delta.get(f) for f in ("content","reasoning","reasoning_content","tool_calls")):
                                first=time.monotonic()
                        raw=json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
                    if stream is None:
                        stream=web.StreamResponse(headers={**headers,"Content-Type":"text/event-stream","Cache-Control":"no-cache"})
                        await stream.prepare(req)
                    await stream.write(b"data: "+raw+b"\n\n")
                    if done:break
                if not done:raise InvalidPayload()
                ok=True
                await stream.write_eof()
                return stream
        except UpstreamError as exc:
            if 400<=exc.status<500:
                status=exc.status
                if status in (401,403):return error(502,"backend_auth_failed")
                try:
                    err=json.loads(exc.body)
                    if "error" in err:return web.json_response({"error":err["error"]},status=status)
                except (ValueError,TypeError):pass
                return error(status,"backend_rejected_request")
            failed="upstream_status"
        except (ClientError,asyncio.TimeoutError,ValueError,InvalidPayload,TypeError,KeyError) as exc:
            failed="timeout" if isinstance(exc,asyncio.TimeoutError) else "upstream_failure"
        finally:
            if owner:owner.cancel()
            async def settle():
                nonlocal h,cancellation
                try:
                    if owner:await asyncio.gather(owner,return_exceptions=True)
                    if reservation is not None and h is None:
                        with contextlib.suppress(Denied,StorageError,sqlite3.Error):
                            h=await reservation
                    try:
                        if exchange:
                            await exchange.close()
                            if exchange.offer and not ok:cancellation=await self.cancel_offer(p,tid)
                    finally:
                        if h:await self.call("finish",h,ids,ok,data["messages"])
                    if failed and p:await self.mark_bad(p,failed,h.epoch if h else None)
                finally:
                    print(json.dumps(dict(event="request",id=tid,pid=os.getpid(),pool=p.name if p else None,
                        phase=phase,ok=ok,route=route,n=len(ids),lane=h.lane if h else None,
                        estimated=h.local if h else 0,expected_ms=h.cost_ms if h else None,
                        ttft_ms=round((first-begin)*1000,3) if first else None,
                        elapsed_ms=round((time.monotonic()-begin)*1000,3),error=failed,cancellation=cancellation,render_retries=len(tried),
                        **(exchange.attributes() if exchange else {}))),flush=True)
            cleanup=asyncio.create_task(settle())
            self.finalizers.add(cleanup)
            cleanup.add_done_callback(self.settled)
            await asyncio.shield(cleanup)
        if stream is not None:
            with contextlib.suppress(ConnectionError,RuntimeError):
                await stream.write(b'data: {"error":{"message":"incomplete_generation","code":"backend_failed"}}\n\n')
                await stream.write_eof()
            return stream
        return error(504 if failed=="timeout" else 502,failed)

    async def handle(self,req):
        if not self.authorize(req):return error(401,"unauthorized")
        if self.started>=self.limit:return error(429,"gateway_capacity",{"Retry-After":"1"})
        if req.content_type!="application/json":return error(415,"json_required")
        self.started+=1
        try:
            data=validate(json.loads(await req.read()))
            return await self.forward(req,data)
        except (ValueError,UnicodeError,RecursionError):
            return error(400,"invalid_chat_request")
        except Denied as d:
            return error(d.status,d.reason,{"Retry-After":"1"})
        except (sqlite3.Error,StorageError):
            return error(503,"state_unavailable",{"Retry-After":"1"})
        finally:
            self.started-=1

    def application(self):
        app=web.Application(client_max_size=4*1024*1024)
        app.cleanup_ctx.append(self.life)
        for path in ("/state","/health","/v1/models"):app.router.add_get(path,self.probe)
        app.router.add_post(CHAT,self.handle)
        return app
