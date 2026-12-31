import asyncio
import json
import os
import time
from aiohttp import web
from .first_api import begin,follow,merge
from .first_input import proof,valid_first,CONTEXT

def supported(data):
    blocked=("tools","tool_choice","stop","stop_token_ids","min_tokens","response_format","structured_outputs",
        "logit_bias","max_completion_tokens","kv_transfer_params","echo","prompt_logprobs","truncate_prompt_tokens",
        "frequency_penalty","presence_penalty","bad_words","allowed_token_ids")
    if not isinstance(data,dict):return False
    opts=data.get("chat_template_kwargs")
    return bool(type(data.get("max_tokens")) is int and data["max_tokens"]>=2
        and type(data.get("n",1)) is int and data.get("n",1)==1 and data.get("prompt_logprobs") is None
        and data.get("ignore_eos",False) is False and data.get("skip_special_tokens",True) is True
        and type(data.get("temperature")) in (int,float) and data.get("temperature")==0
        and isinstance(opts,dict) and opts.get("enable_thinking") is False
        and not any(k.startswith("guided_") for k in data)
        and all(not data.get(k) for k in blocked) and data.get("repetition_penalty",1)==1
        and type(data.get("stream",False)) is bool and isinstance(data.get("stream_options",{}),dict)
        and isinstance(data.get("messages"),list) and data["messages"]
        and all(isinstance(m,dict) and isinstance(m.get("content"),str) for m in data["messages"]))

def packet(obj):
    return b"data: "+json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()+b"\n\n"

def validate(usage,n):
    if usage is not None and (usage["prompt_tokens"]!=n or usage["completion_tokens"]+n!=usage["total_tokens"]):
        raise ValueError(("Bad first token accounting",usage,n))

async def check(reply):
    if reply.status!=200:
        raise web.HTTPBadGateway(text=(await reply.text())[:220])

async def release_failed(client,url,headers,model,sid,origin,tid):
    payload=dict(model=model,temperature=0,max_tokens=1,stream=False,request_id="bwcancel"+tid,
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content="0")],
        kv_transfer_params=dict(do_remote_prefill=False,do_remote_decode=False,bw_cancel_saved=[sid,origin,tid]))
    async with client.post(url,headers=headers,json=payload,timeout=12.) as response:
        await check(response)
        await response.read()

async def serve(req,data,tid,p,d,engine,boot,start,rank_headers=None,guard=None,growing=False,interleave=False,options=None):
    options=dict(options or {})
    sid=options.get("bw_sid")
    origin=options.get("bw_expected") if options.get("bw_direct_first") else None
    router=req.app["router"]
    state={}
    try:
        result=await _serve(req,data,tid,p,d,engine,boot,start,rank_headers,guard,growing,interleave,options,state)
        if sid and options.get("bw_tier")=="save" and state.get("delivered"):
            router.receipts[sid]=tid
            router.receipts.move_to_end(sid)
            while len(router.receipts)>128:router.receipts.popitem(last=False)
        return result
    finally:
        if origin:
            clear=state.get("delivered",False)
            if not clear:
                try:
                    await asyncio.shield(release_failed(req.app["client"],d+"/v1/chat/completions",rank_headers,data["model"],sid,origin,tid))
                    clear=True
                except Exception as exc:
                    print("BW_TRACE",json.dumps(dict(kind="tier_cancel_failed",tid=tid,origin=origin,error=type(exc).__name__,stamp=time.monotonic())),flush=True)
            if clear and router.receipts.get(sid)==origin:router.receipts.pop(sid)

async def _serve(req,data,tid,p,d,engine,boot,start,rank_headers,guard,growing,interleave,options,state):
    if options.get("bw_probe") or options.get("bw_tier") not in (None,"seed","save","evict"):
        raise web.HTTPBadRequest(text="D probing must precede P sampling")
    router=req.app["router"]
    client=req.app["client"]
    info=dict(kind="router",tid=tid,variant="first",path="first",session=req.headers.get("X-Session"),
              turn=req.headers.get("X-Turn"),begin=start,p_pending=router.p_waiters,d_pending=router.inflight,
              first=None,second=None,tokens=0,feedback=None,growing=growing,gate="cold" if guard else None,gate_wait=0.,waiting=router.waiting)
    if not supported(data):raise web.HTTPBadRequest(text="Unsupported first-token request")
    diagnostic=str(data.get("request_id","")).startswith("bwdiag")
    tag="bwdiag" if diagnostic else ""
    producer=dict(data,stream=False,return_token_ids=True,max_tokens=1,request_id=tag+"p"+tid,ignore_eos=False,
        kv_transfer_params=dict(do_remote_decode=True,do_remote_prefill=False,transfer_id=tid,bw_whole=True,**options))
    producer.pop("stream_options",None)
    if interleave:
        producer["kv_transfer_params"]["bw_yield"]=True
        if not growing:
            size=req.headers.get("X-BW-Cold-Chunk",os.getenv("BW_HP_CHUNK","0"))
            if size not in ("0","1056","1584","2112","2640","3168","4224"):raise web.HTTPBadRequest(text="Invalid cold chunk")
            if size!="0":producer["kv_transfer_params"]["bw_chunk"]=int(size)
    if growing and os.getenv("BW_QOS")=="1":producer["priority"]=-1
    if guard:
        enter=time.monotonic()
        router.waiting+=1
        try:await guard.acquire()
        finally:router.waiting-=1
        info["gate_wait"]=time.monotonic()-enter
    info["submit_at"]=time.monotonic()
    router.p_waiters+=1
    try:
        async with client.post(p+req.path,json=producer) as result:
            await check(result)
            first=await result.json()
    finally:
        router.p_waiters-=1
        if guard:guard.release()
    info["p_done"]=time.monotonic()
    ids=first.get("prompt_token_ids") or []
    did=tag+"d"+tid
    cid="chatcmpl-"+did
    kv=dict(do_remote_prefill=True,do_remote_decode=False,transfer_id=tid,
        remote_engine_id=engine,remote_bootstrap_addr=boot,bw_whole=True,**options)
    payload=dict(data,request_id=did,kv_transfer_params=kv)
    try:
        intro=begin(first,data,cid)
        if not ids or len(ids)!=first["usage"]["prompt_tokens"] or first["choices"][0]["finish_reason"]!="length":
            raise ValueError("No verified complete prefill")
        token=first["choices"][0]["token_ids"][0]
        if not valid_first(len(ids),token,data["max_tokens"]):raise ValueError("unusable first token or full context")
        kv.update(bw_size=len(ids),bw_proof=proof(ids),bw_first=token)
        if req.headers.get("X-BW-Join","graph")=="graph":
            if os.getenv("BW_FIRST_GRAPH")=="1":kv["bw_join"]=True
            if os.getenv("BW_MTP_JOIN")=="1":kv["bw_native"]=True
        payload["max_tokens"]-=1
    except (ValueError,KeyError,IndexError,TypeError,OverflowError):
        intro=None
        for name in list(kv):
            if name.startswith("bw_"):kv.pop(name)
        kv["bw_skip"]=True
        if 0<len(ids)<CONTEXT:payload["max_tokens"]=min(payload["max_tokens"],CONTEXT-len(ids))
        info["path"]="fallback"
    headers={"X-BW-Route":info["path"]}
    if intro is not None and options.get("bw_tier")=="save":headers["X-BW-Snapshot"]=tid
    router.inflight+=1
    info["d_submit"]=time.monotonic()
    try:
        if intro is None:
            async with client.post(d+req.path,json=payload,headers=rank_headers) as reply:
                await check(reply)
                out=web.StreamResponse(headers={**headers,"Content-Type":reply.headers["Content-Type"]})
                await out.prepare(req)
                body=reply.content if data.get("stream") else reply.content.iter_any()
                async for buf in body:
                    if data.get("stream") and buf.startswith(b"data: ") and buf.strip()!=b"data: [DONE]":
                        event=json.loads(buf[6:])
                        if any(c.get("delta",{}).get("content") for c in event.get("choices",[])):
                            info["first"]=info["first"] or time.monotonic()
                        if event.get("usage"):info["tokens"]=event["usage"]["completion_tokens"]
                    await out.write(buf)
                await out.write_eof()
        elif not data.get("stream"):
            async with client.post(d+req.path,json=payload,headers=rank_headers) as reply:
                await check(reply)
                result=merge(first,await reply.json(),data)
                validate(result["usage"],len(ids))
                info["tokens"]=result["usage"]["completion_tokens"]
                out=web.json_response(result,headers=headers)
        else:
            out=web.StreamResponse(headers={**headers,"Content-Type":"text/event-stream"})
            await out.prepare(req)
            await out.write(packet(intro))
            info["first"]=time.monotonic()
            done=False
            info["d_submit"]=time.monotonic()
            async with client.post(d+req.path,json=payload,headers=rank_headers) as reply:
                if reply.status!=200:raise RuntimeError(("D error",reply.status))
                async for line in reply.content:
                    if not line.startswith(b"data: "):continue
                    if line.strip()==b"data: [DONE]":
                        done=True
                        break
                    part=follow(json.loads(line[6:]),data,cid)
                    if part is None:continue
                    if part.get("error"):raise ValueError(part["error"])
                    if any(c.get("delta",{}).get("content") for c in part["choices"]):
                        info["second"]=info["second"] or time.monotonic()
                    if part.get("usage"):
                        validate(part["usage"],len(ids))
                        info["tokens"]=part["usage"]["completion_tokens"]
                    await out.write(packet(part))
            if not done:raise RuntimeError("Consumer stream ended early")
            await out.write_eof(b"data: [DONE]\n\n")
        info["stop"]=time.monotonic()
        if info["first"] and info["tokens"]>1:
            tpot=(info["stop"]-info["first"])/(info["tokens"]-1)
            router.ppd.latency.add(tpot)
        state["delivered"]=intro is not None
        router.stats["completed"]+=1
        router.stats[info["path"]]+=1
        router.stats["pd"]-=1
        print("BW_TRACE",json.dumps(info,separators=(",",":")),flush=True)
        return out
    except Exception as err:
        if intro is None or not data.get("stream") or "out" not in locals() or not out.prepared:raise
        info.update(stop=time.monotonic(),failed=type(err).__name__)
        router.stats["failed"]+=1
        router.stats["pd"]-=1
        print("BW_TRACE",json.dumps(info,separators=(",",":")),flush=True)
        try:
            await out.write(packet(dict(error=dict(message="Consumer handoff failed",code=502))))
            await out.write_eof()
        except (OSError,RuntimeError):pass
        return out
    finally:
        router.inflight-=1
