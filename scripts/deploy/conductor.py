import argparse
import asyncio
import json
import time
import uuid
import os
import socket
import re
from pathlib import Path
from control_plane.online import Conversation
from control_plane.router_ppd import OnlinePPD
from scripts.deploy.probe_wait import feedback as wait_feedback
from hashlib import blake2b
from collections import Counter, OrderedDict
from os.path import commonprefix
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector, ClientError

P = "http://127.0.0.1:8100"
D = "http://127.0.0.1:8101"

TAIL_ONE=("tail1","tail_joint")
CADENCES={"cad"+str(i):i for i in (5,8,10,12,14,16,18,20,22,24,28,32,36,40)}
GATED=(*CADENCES,"admit","spill","lane","paced","pipelined","adaptive","joint","slack","joint_slack",*TAIL_ONE)
EXPERIMENTS=("legacy","aligned","async","both","resident","delta","suffix","elastic","stripe2","stripe4","overlap","budget","first",*GATED)

def select_gate(router,variant,key,continuation,growing):
    if variant not in GATED or growing:return None
    if variant in ("paced","pipelined","adaptive") and continuation and key in router.fingerprints:
        return router.rewrite
    return router.cold

def parallel_pd(variant,growing,path,probe):
    if path!="pd" or probe:return False
    if variant in ("overlap","budget"):return True
    return growing and variant in ("pipelined","adaptive","joint","joint_slack","tail_joint")

def spare_decode(router):
    return router.ppd.decode_spare(router.inflight,router.probes,router.pressure,router.p_waiters)

class Router:
    def __init__(self, mode):
        self.mode = mode
        self.sessions = OrderedDict()
        self.stats = Counter()
        self.inflight = 0
        self.ppd=OnlinePPD()
        self.tokenizer = None
        self.pressure = 0
        self.p_waiters = 0
        self.fingerprints=OrderedDict()
        self.receipts=OrderedDict()
        self.cold=asyncio.Semaphore(max(1,int(os.getenv("BW_COLD","1"))))
        self.rewrite=asyncio.Semaphore(max(1,int(os.getenv("BW_REWRITE","1"))))
        self.probes=0
        self.waiting=0

    @property
    def tpot(self):
        return self.ppd.latency.get()

    @tpot.setter
    def tpot(self,value):
        self.ppd.latency.set(value)

    def longer(self,key,text):
        if not key or key not in self.fingerprints:return False
        if isinstance(text,str):text=Conversation(dict(messages=[dict(content=text)]))
        return isinstance(text,Conversation) and text.follows(self.fingerprints[key])

    def remember(self,key,text):
        if not key:return
        if isinstance(text,str):text=Conversation(dict(messages=[dict(content=text)]))
        if not isinstance(text,Conversation):return
        self.fingerprints[key]=text.signature()
        self.fingerprints.move_to_end(key)
        if len(self.fingerprints)>1024:self.fingerprints.popitem(last=False)

    def route(self, key, text):
        if self.mode == "direct":
            return "direct"
        if self.mode == "ppd" and key and key in self.sessions:
            prior = self.sessions[key]
            matched = len(commonprefix([prior, text]))
            if matched < len(prior) * .8:
                self.stats["invalidated"] += 1
                self.sessions.pop(key)
            elif matched >= len(text)*.90 and len(text)-matched <= 2048 and self.inflight < 32 and self.tpot < .05 and self.pressure < .9:
                return "ppd"
        return "pd"

    def update(self, key, text):
        if self.mode == "ppd" and key:
            self.sessions[key] = text
            self.sessions.move_to_end(key)
            if len(self.sessions) > 1024:
                self.sessions.popitem(last=False)

async def lifecycle(app):
    async with ClientSession(timeout=ClientTimeout(total=300),connector=TCPConnector(limit=512,keepalive_timeout=1.),read_bufsize=4<<20) as client:
        app["client"] = client
        yield

async def telemetry(app):
    async def poll():
        while True:
            try:
                async with app["client"].get(D+"/metrics",timeout=3) as response:
                    values=[float(line.split()[-1]) for line in (await response.text()).splitlines() if line.startswith("vllm:kv_cache_usage_perc")]
                    app["router"].pressure=max(values,default=1)
                if os.getenv("BW_BRIDGE_CACHE")=="1":
                    async with app["client"].get(P+"/metrics",timeout=3) as response:
                        p=[float(line.split()[-1]) for line in (await response.text()).splitlines() if line.startswith("vllm:kv_cache_usage_perc")]
                    print("BW_TRACE",json.dumps(dict(kind="pressure",tid=[],stamp=time.monotonic(),p=p,d=values,
                        inflight=app["router"].inflight,waiters=app["router"].p_waiters,clients=app["router"].waiting)),flush=True)
            except Exception:
                app["router"].pressure=1
            await asyncio.sleep(2)
    task=asyncio.create_task(poll())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)

def resident_lane(key,width):
    m=re.search(r"(?:_|-)([0-9]{1,12})$",key)
    slot=int(m.group(1)) if m else int.from_bytes(blake2b(key.encode(),digest_size=8).digest(),"big")
    return slot%width==0

def plan_feedback(router,variant,continuation,key=""):
    if not continuation or router.pressure>=.9:
        return False,None
    if variant in ("stripe2","stripe4"):
        if router.pressure>=.85 or not key:return False,None
        return resident_lane(key,int(variant[-1])),1056
    if variant=="resident":
        return router.inflight<int(os.getenv("BW_PROBE_LIMIT","8")) and router.tpot<.045 and router.pressure<.85,None
    if variant=="delta":
        return True,0
    if variant=="suffix":
        return True,int(os.getenv("BW_TAIL_TOKENS","1056"))
    if variant=="elastic":
        limit=2048 if router.p_waiters>=3 and router.inflight<12 else 1056
        if router.tpot>=.045 or router.inflight>=16:limit=528
        if router.pressure>.8:limit=0
        return True,limit
    return False,None

async def guarded_probe(router,history,key,tid):
    import math
    from vllm_patches.wake import suffix_tokens
    def sample():
        p,t=router.pressure,router.tpot
        return dict(inflight=router.inflight,probes=router.probes,
            pressure=p if p is not None and math.isfinite(p) else None,tpot=t if t is not None and math.isfinite(t) else None)
    state=sample()
    budget=router.ppd.guarded_budget(1024,**state)
    delta=None
    if budget:
        delta=await asyncio.to_thread(suffix_tokens,history,router.fingerprints.get(key),router.tokenizer)
        state=sample()
        budget=router.ppd.guarded_budget(1024,**state)
    accept=bool(budget and (delta is None or 0<delta<=budget))
    print("BW_TRACE",json.dumps(dict(kind="ppd_budget",tid=tid,budget=budget,estimate=delta,probe=accept,
        **state),allow_nan=False,separators=(",",":")),flush=True)
    return accept,budget if accept else None

async def handle(req):
    client = req.app["client"]
    router = req.app["router"]
    if req.path == "/state":
        return web.json_response(dict(counts=dict(router.stats),inflight=router.inflight,tpot=router.tpot))
    if req.path in ("/health","/v1/models","/metrics"):
        async with client.get(D + req.path) as res:
            return web.Response(body=await res.read(),status=res.status,content_type=res.content_type)
    if req.path != "/v1/chat/completions":
        raise web.HTTPNotFound()
    data = await req.json()
    if not isinstance(data,dict):raise web.HTTPBadRequest(text="Expected a JSON object")
    key = req.headers.get("X-Session")
    try:history=Conversation(data)
    except (KeyError,ValueError,TypeError) as exc:raise web.HTTPBadRequest(text="invalid message history") from exc
    text=history
    if router.mode=="ppd" and key:
        source=history.single[1] if history.single else history.prefix
        text=(await asyncio.to_thread(router.tokenizer.encode,source)).ids
    path=router.route(key,text)
    router.stats[path] += 1
    start = time.monotonic()
    variant=req.headers.get("X-BW-Variant",os.getenv("BW_VARIANT","aligned"))
    bridge=bool(os.getenv("BW_BRIDGE"))
    rich_bridge=bridge and os.getenv("BW_BRIDGE_CACHE")=="1"
    complete_bridge=(rich_bridge and variant=="first" and os.getenv("BW_FIRST")=="1" and
        os.getenv("BW_HET_PROFILE") in ("core","balance","mtp") and os.getenv("BW_BRIDGE_ASYNC")=="1" and path=="pd")
    if bridge and variant!="both" and not complete_bridge and not (rich_bridge and variant in ("delta","suffix","admit","lane","spill","resident","stripe2","stripe4","elastic")):
        raise web.HTTPBadRequest(text="Unsupported TP4 to DP4 mode")
    headers={}
    if bridge and key:
        m=re.search(r"(?:_|-)([0-9]{1,12})$",key)
        slot=int(m.group(1)) if m else int.from_bytes(blake2b(key.encode(),digest_size=4).digest(),"big")
        headers["X-data-parallel-rank"]=str(slot%4)
    if variant not in EXPERIMENTS:raise web.HTTPBadRequest()
    auto_yield=complete_bridge and os.getenv("BW_QOS")=="1"
    interleave=req.headers.get("X-BW-Prefill","interleave" if auto_yield else "default")=="interleave"
    if interleave and not (rich_bridge and os.getenv("BW_QOS")=="1" and os.getenv("BW_HET_PROFILE") in ("core","balance","mtp") and path=="pd"):
        raise web.HTTPBadRequest(text="Prefill interleaving requires producer QoS")
    tid=("s" if variant in ("legacy","aligned") else "a")+uuid.uuid4().hex
    if str(data.get("request_id","")).startswith("bwdiag"):
        tid=tid[0]+"v"+tid[2:]
    options=dict(bw_aligned=variant not in ("legacy","async","first",*TAIL_ONE))
    if rich_bridge and req.headers.get("X-BW-Trial")=="1" and key:
        options["bw_trial"]=blake2b(key.encode(),digest_size=12).hexdigest()
    if variant in CADENCES:
        if os.getenv("BW_D_CADENCE")!="1" or bridge or path!="pd":raise web.HTTPBadRequest(text="D cadence unavailable")
        options["bw_cadence"]=CADENCES[variant]
    if variant in TAIL_ONE:
        if os.getenv("BW_HYBRID_REUSE")!="1" or bridge or path!="pd":raise web.HTTPBadRequest(text="Hybrid lookup unavailable")
        options["bw_tail_one"]=True
    policy=req.headers.get("X-BW-Policy")
    trajectory=req.headers.get("X-BW-Trajectory")=="1"
    if trajectory:
        if not rich_bridge or os.getenv("BW_LONG_TIER")!="1" or req.headers.get("X-BW-Stage") not in ("B1","B2","B3","B4","B5"):
            raise web.HTTPBadRequest(text="Long tier disabled")
    if policy in ("save","evict","restore","resident","seed"):
        if (os.getenv("BW_STORE")!="1" or not key or not data.get("cache_salt") or (variant!="delta" and not complete_bridge)
            or not os.environ.get("BW_FEEDBACK") or path!="pd"):raise web.HTTPBadRequest(text="Tier policy unavailable")
        options.update(bw_sid=blake2b((data["cache_salt"]+"|"+key).encode(),digest_size=16).hexdigest(),bw_tier=policy)
        if rich_bridge:
            stage=req.headers.get("X-BW-Stage")
            archive=req.headers.get("X-BW-Archive","default")
            if archive not in ("default","sync-check","sync","async-check","async"):
                raise web.HTTPBadRequest(text="Unsupported archive mode")
            options.update(bw_archive=archive,bw_consume=req.headers.get("X-BW-Cycle")=="1")
            if trajectory:
                options.update(bw_once=True,bw_waiters=min(32,router.p_waiters),bw_inflight=min(32,router.inflight),
                    bw_growing=router.longer(key,history) and req.headers.get("X-BW-Reset")!="1")
            if stage:
                if stage not in ("B1","B2","B3","B4","B5"):raise web.HTTPBadRequest(text="Unknown stage")
                options.update(bw_copy="packed" if stage=="B5" else "simple",bw_cost=stage=="B5",
                    bw_active=stage in ("B4","B5"),bw_hint=stage in ("B4","B5"))
    if policy=="active":
        if os.getenv("BW_KEEP")!="1" or not key or (variant=="first" and not complete_bridge):
            raise web.HTTPBadRequest(text="Active cache policy unavailable")
        options["bw_active"]=True
        options["bw_sid"]=blake2b((str(data.get("cache_salt",""))+"|"+key).encode(),digest_size=16).hexdigest()
    continuation=path=="pd" and bool(key) and bool(os.environ.get("BW_FEEDBACK")) and req.headers.get("X-Turn")!="0"
    probe,limit=plan_feedback(router,variant,continuation,key)
    if "bw_tier" in options and (not complete_bridge or policy in ("restore","resident")):probe,limit=True,0
    if (rich_bridge and variant=="suffix" and continuation and router.pressure<.85
        and req.headers.get("X-BW-Stage") in ("B3","B4","B5")):
        probe,limit=True,router.ppd.suffix_budget(1024 if trajectory else 1536,router.pressure,router.inflight)
    growing=(continuation and router.longer(key,history) and req.headers.get("X-BW-Reset")!="1")
    if (complete_bridge and (trajectory or req.headers.get("X-BW-Cycle")=="1") and growing and req.headers.get("X-BW-Stage") in ("B3","B4","B5")
        and not options.get("bw_tier")):
        if trajectory or req.headers.get("X-BW-Guard-PPD")=="1":
            probe,limit=await guarded_probe(router,history,key,tid)
        elif router.pressure<.85 and router.tpot<.042 and router.probes<2:
            budget=router.ppd.suffix_budget(1024,router.pressure,router.inflight)
            from vllm_patches.wake import suffix_tokens
            delta=await asyncio.to_thread(suffix_tokens,history,router.fingerprints.get(key),router.tokenizer)
            if budget>0 and (delta is None or 0<delta<=budget) and router.inflight<12 and router.probes<2:
                probe,limit=True,budget
    if complete_bridge and policy in ("evict","restore","resident"):
        options["bw_wake_limit"]=1024
        if trajectory and policy=="restore" and growing:
            from vllm_patches.wake import suffix_tokens
            delta=await asyncio.to_thread(suffix_tokens,history,router.fingerprints.get(key),router.tokenizer)
            if delta is not None and delta>1536 and options["bw_sid"] in router.receipts:
                probe,limit=False,None
                options.update(bw_tier="evict",bw_direct_first=True,bw_estimated_delta=delta,
                    bw_expected=router.receipts[options["bw_sid"]])
    if complete_bridge and probe:
        if (options.get("bw_once") or options.get("bw_consume")) and options.get("bw_sid") in router.receipts:
            options["bw_expected"]=router.receipts[options["bw_sid"]]
        options["bw_aligned"]=True
        options["bw_wake_limit"]=1024
    if variant=="budget" and growing and router.pressure<.80 and router.tpot<.04 and router.inflight<20 and router.p_waiters>=3:
        probe,limit=True,768
    gate_mode="admit" if rich_bridge and os.getenv("BW_QOS")=="1" else variant
    gated=gate_mode in GATED
    guard=select_gate(router,gate_mode,key,continuation,growing)
    if variant in ("adaptive","slack","joint_slack") and growing and spare_decode(router):
        probe,limit=True,int(os.getenv("BW_TAIL_TOKENS","1056"))
    if variant in ("spill","lane") and growing and router.pressure<.85 and router.tpot<.041:
        permit=(variant=="lane" and resident_lane(key,2)) or (variant=="spill" and router.p_waiters>=1)
        if permit and router.inflight<16 and router.probes<int(os.getenv("BW_SPILL","2")):
            probe,limit=True,int(os.getenv("BW_TAIL_TOKENS","1056"))
    parallel=parallel_pd(variant,growing,path,probe)
    p_pending=router.p_waiters
    d_pending=router.inflight
    submit_at=None
    gate_wait=0.
    waiting=router.waiting
    feedback_at=None
    feedback=None
    p_done=start
    if path == "pd":
        boot = req.app["boot"]
        if bridge and not req.app["engine"]:req.app["engine"].append("BWBridge")
        if not req.app["engine"]:
            async with client.get(boot+"/query") as info:
                info.raise_for_status()
                entry = next(iter((await info.json()).values()))
                expected=int(os.getenv("BW_MATCHED_TP","4"))
                if expected not in (2,4) or len(entry["worker_addr"]) != expected:
                    raise web.HTTPServiceUnavailable()
                req.app["engine"].append(entry["engine_id"])
        if variant=="first" and not probe:
            if os.getenv("BW_FIRST")!="1":raise web.HTTPServiceUnavailable(text="First-token mode is disabled")
            from vllm_patches.first_route import serve
            if (policy or trajectory) and not complete_bridge:raise web.HTTPBadRequest(text="First-token tier needs the heterogeneous bridge")
            result=await serve(req,data,tid,P,D,req.app["engine"][0],boot,start,headers,guard,growing,interleave,options)
            if complete_bridge:router.remember(key,history)
            return result
        pre = dict(data,stream=False,max_tokens=1,logprobs=False,ignore_eos=True,
                   kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False,transfer_id=tid,**options))
        if interleave:pre["kv_transfer_params"]["bw_yield"]=True
        if os.getenv("BW_QOS")=="1" and growing:
            pre["priority"]=-1
        pre.pop("stream_options",None)
        pre.pop("top_logprobs",None)
        async def submit_prefill():
            nonlocal submit_at,gate_wait
            if guard:
                enter=time.monotonic()
                router.waiting+=1
                try:await guard.acquire()
                finally:router.waiting-=1
                gate_wait=time.monotonic()-enter
            submit_at=time.monotonic()
            router.p_waiters+=1
            try:
                await prefill()
            finally:
                router.p_waiters-=1
                if guard:guard.release()
        async def prefill():
            async with client.post(P+req.path,json=pre) as res:
                if res.status!=200:
                    raise web.HTTPBadGateway(text=(await res.text())[:256])
                result=await res.json()
                if result["choices"][0]["finish_reason"]!="length":
                    raise web.HTTPBadGateway(text="unexpected prefill termination")
        if probe:
            options["bw_probe"]=True
            if limit is not None:options["bw_limit"]=limit
        elif not parallel:
            await submit_prefill()
        data["kv_transfer_params"] = dict(do_remote_prefill=True,do_remote_decode=False,
            transfer_id=tid,**options,remote_engine_id=req.app["engine"][0],remote_bootstrap_addr=boot)
    p_done=time.monotonic()
    counted=True
    reenter=False
    router.inflight += 1
    if probe:router.probes+=1
    d_submit=time.monotonic()
    try:
        if parallel:
            pending=asyncio.create_task(client.post(D+req.path,json=data,headers=headers))
            try:
                await submit_prefill()
                p_done=time.monotonic()
                response_ctx=await pending
            except BaseException:
                pending.cancel()
                result,=await asyncio.gather(pending,return_exceptions=True)
                if not isinstance(result,BaseException):result.close()
                raise
        elif probe:
            address=os.path.join(os.environ["BW_FEEDBACK"],tid)
            with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                sock.bind(address)
                pending=asyncio.create_task(client.post(D+req.path,json=data,headers=headers))
                notice=asyncio.create_task(asyncio.get_running_loop().sock_recv(sock,256))
                accepted=False
                try:
                    feedback=await wait_feedback(pending,notice,address)
                    if feedback is not None:
                        feedback_at=time.monotonic()
                        if options.get("bw_expected") and router.receipts.get(options["bw_sid"])==options["bw_expected"]:
                            router.receipts.pop(options["bw_sid"])
                        if feedback[3:]==["first"]:
                            if not complete_bridge:raise web.HTTPBadGateway(text="Unexpected redirect")
                            from vllm_patches.wake import close_probe
                            await close_probe(pending,address)
                            reenter=True
                        elif feedback[3:]==["store"]:
                            router.stats["pd"]-=1
                            router.stats["store"]+=1
                            path="store"
                        elif feedback[2]:
                            await submit_prefill()
                            p_done=time.monotonic()
                        else:
                            router.stats["pd"]-=1
                            router.stats["ppd"]+=1
                            path="ppd"
                    if not reenter:response_ctx=await pending
                    accepted=True
                except (ClientError,OSError,asyncio.TimeoutError) as exc:
                    raise web.HTTPBadGateway(text="decode connection closed") from exc
                finally:
                    notice.cancel()
                    if not pending.done():pending.cancel()
                    result,_=await asyncio.gather(pending,notice,return_exceptions=True)
                    if not accepted:
                        if not isinstance(result,BaseException):result.close()
                        if rich_bridge and not complete_bridge:
                            from vllm_patches.publication import publish
                            publish(Path(os.environ["BW_BRIDGE"])/(tid+".cancel"),time.monotonic())
                    Path(address).unlink(missing_ok=True)
                    Path(address+".notice").unlink(missing_ok=True)
                    if complete_bridge:Path(address+".closed").unlink(missing_ok=True)
            if reenter:
                from vllm_patches.first_route import serve
                from vllm_patches.wake import redo
                data.pop("kv_transfer_params",None)
                router.inflight-=1
                router.probes-=1
                counted=False
                router.stats["probe_to_first"]+=1
                result=await serve(req,data,tid,P,D,req.app["engine"][0],boot,start,headers,guard,growing,interleave,redo(options))
                router.remember(key,history)
                return result
        else:
            response_ctx=client.post(D+req.path,json=data,headers=headers)
        async with response_ctx as res:
            if res.status != 200:
                return web.Response(status=res.status,body=await res.read())
            output_headers={"Content-Type":res.headers["Content-Type"]}
            if rich_bridge and policy=="save":output_headers["X-BW-Snapshot"]=tid
            response = web.StreamResponse(headers=output_headers)
            await response.prepare(req)
            first = None
            tokens = 0
            terminator=b""
            async for buf in res.content:
                if data.get("stream") and buf.strip()==b"data: [DONE]":
                    terminator=b"data: [DONE]\n\n"
                    break
                if data.get("stream") and buf.startswith(b"data: ") and not buf.startswith(b"data: [DONE]"):
                    event = json.loads(buf[6:])
                    if event.get("choices") and event["choices"][0].get("delta",{}).get("content"):
                        first = first or time.monotonic()
                    if event.get("usage"):
                        tokens = event["usage"]["completion_tokens"]
                await response.write(buf)
            await response.write_eof(terminator)
            if first and tokens > 1 and data.get("stream"):
                tpot = (time.monotonic()-first)/(tokens-1)
                router.ppd.latency.add(tpot)
            router.stats["completed"] += 1
            router.update(key,text)
            if os.getenv("BW_QOS")=="1" or variant=="budget" or gated or trajectory:router.remember(key,history)
            if path=="ppd": router.stats["ppd_complete"]+=1
            print("BW_TRACE",json.dumps(dict(kind="router",tid=tid,variant=variant,path=path,tpot_ema=router.tpot,pressure=router.pressure,feedback=feedback,feedback_at=feedback_at,submit_at=submit_at,limit=limit,gate=("cold" if guard is router.cold else "rewrite" if guard is router.rewrite else None),parallel=bool(parallel),gate_wait=gate_wait,waiting=waiting,p_pending=p_pending,d_pending=d_pending,session=key,turn=req.headers.get("X-Turn"),begin=start,p_done=p_done,d_submit=d_submit,growing=growing,first=first,stop=time.monotonic(),tokens=tokens),separators=(",",":")),flush=True)
            return response
    finally:
        if counted:
            router.inflight -= 1
            if probe:router.probes-=1

def app(mode,boot):
    a = web.Application(client_max_size=4*1024**2)
    a["router"] = Router(mode)
    if mode == "ppd" or os.getenv("BW_FIRST")=="1" and os.getenv("BW_BRIDGE_CACHE")=="1":
        from tokenizers import Tokenizer
        a["router"].tokenizer = Tokenizer.from_file("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
    a["engine"] = []
    a["boot"] = boot
    a.cleanup_ctx.append(lifecycle)
    if mode == "ppd" or os.environ.get("BW_FEEDBACK"):
        a.cleanup_ctx.append(telemetry)
    a.router.add_route("*","/{path:.*}",handle)
    return a

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pd","direct","ppd"])
    parser.add_argument("--boot",default="http://127.0.0.1:8998")
    parser.add_argument("--port",type=int,default=8102)
    args = parser.parse_args()
    web.run_app(app(args.mode,args.boot),host="127.0.0.1",port=args.port)
