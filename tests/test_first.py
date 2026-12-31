import asyncio
import json
from types import SimpleNamespace
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
from scripts.deploy import conductor
from vllm_patches.first_route import packet,supported,validate
from vllm_patches.first_input import inject,proof

def request(params):
    return SimpleNamespace(prompt_token_ids=[5,12],prompt_embeds=None,mm_features=None,
        sampling_params=SimpleNamespace(max_tokens=1,extra_args={"kv_transfer_params":params}))

@pytest.mark.parametrize("key,value",[("do_remote_prefill",False),("do_remote_decode",True),("bw_first",248320),
    ("bw_first",True),("bw_first",-1),("bw_proof",proof([3,12])),("bw_size",3),("bw_whole",False),("transfer_id","")])
def test_reject(key,value):
    kv=dict(bw_first=777,do_remote_prefill=True,bw_whole=True,bw_proof=proof([5,12]),bw_size=2,
        transfer_id="f",remote_engine_id="r")
    assert inject(request(kv)).prompt_token_ids==[5,12,777]
    kv[key]=value
    with pytest.raises(ValueError):inject(request(kv))

@pytest.mark.parametrize("field,value",[("prompt_logprobs",0),("n",True),("temperature",False),("ignore_eos",True),
    ("skip_special_tokens",False),("stream_options",[]),("messages",[1]),("chat_template_kwargs",2)])
def test_invalid_first_request(field,value):
    data=dict(temperature=0,max_tokens=3,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(content="valid")])
    assert supported(data)
    data[field]=value
    assert not supported(data)

def test_invalid_chunk_cannot_exhaust_permits():
    from vllm_patches.first_route import serve
    async def exercise():
        router=SimpleNamespace(p_waiters=0,inflight=0,waiting=0)
        req=SimpleNamespace(headers={"X-BW-Cold-Chunk":"1583"},app=dict(router=router,client=None))
        data=dict(temperature=0,max_tokens=3,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(content="ok")])
        guard=asyncio.Semaphore(1)
        with pytest.raises(web.HTTPBadRequest):
            await serve(req,data,"a1",None,None,None,None,0,guard=guard,interleave=True)
        assert not guard.locked() and router.waiting==router.p_waiters==0
    asyncio.run(exercise())

@pytest.mark.parametrize("outcome",["p_failure","fallback","cancel","success","newer"])
def test_direct_release(monkeypatch,outcome):
    from vllm_patches import first_route
    async def exercise():
        router=SimpleNamespace(receipts={"s":"old"})
        req=SimpleNamespace(app=dict(router=router,client=None),path="/p")
        released=[]
        async def post(*args):released.append(args[-3:])
        async def send(*args):
            if outcome=="p_failure":raise web.HTTPBadGateway()
            if outcome=="cancel":raise asyncio.CancelledError()
            if outcome=="newer":router.receipts["s"]="new"
            args[-1]["delivered"]=outcome=="success"
        monkeypatch.setattr(first_route,"_serve",send)
        monkeypatch.setattr(first_route,"release_failed",post)
        async def run():
            await first_route.serve(req,dict(model="Q"),"wake",None,"dest",None,None,0,
                options=dict(bw_expected="old",bw_sid="s",bw_direct_first=True))
        if outcome=="p_failure":
            with pytest.raises(web.HTTPBadGateway):await run()
        elif outcome=="cancel":
            with pytest.raises(asyncio.CancelledError):await run()
        else:await run()
        assert released==([] if outcome=="success" else [("s","old","wake")])
        assert router.receipts==({"s":"new"} if outcome=="newer" else {})
    asyncio.run(exercise())

def test_valid_handoff_limits():
    from vllm_patches.first_input import valid_first
    assert valid_first(65534,248319)
    assert not valid_first(65534,248319,3)
    assert not valid_first(60000,20,8192)
    kv=dict(bw_first=777,do_remote_prefill=True,bw_whole=True,bw_proof=proof([5,12]),bw_size=2,transfer_id="f",remote_engine_id="r")
    obj=request(kv)
    obj.sampling_params.max_tokens=65534
    with pytest.raises(ValueError):inject(obj)
    assert not any(valid_first(n,tok) for n,tok in [(65535,1),(0,2),(24,248320),(1,248046),(1,248044),(2,True)])

def test_accounting():
    with pytest.raises(ValueError):validate({"prompt_tokens":4,"completion_tokens":2,"total_tokens":6},3)
    assert not supported(dict(temperature=1,max_tokens=100))

@pytest.mark.parametrize("bridge",[False,True])
def test_gateway(monkeypatch,bridge):
    from pathlib import Path
    expected=Path("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
    if bridge and not expected.is_file():
        import tokenizers
        sample=tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]":0},unk_token="[UNK]"))
        def local(path):
            assert Path(path)==expected
            return sample
        monkeypatch.setattr(tokenizers,"Tokenizer",SimpleNamespace(from_file=local))
    async def exercise():
        monkeypatch.setenv("BW_FIRST","1")
        if bridge:
            for key in ("BW_BRIDGE","BW_BRIDGE_CACHE","BW_BRIDGE_ASYNC","BW_QOS"):monkeypatch.setenv(key,"1")
            monkeypatch.setenv("BW_HET_PROFILE","core")
        else:
            for key in ("BW_BRIDGE","BW_BRIDGE_CACHE","BW_BRIDGE_ASYNC","BW_QOS"):monkeypatch.delenv(key,raising=False)
        monkeypatch.delenv("BW_FEEDBACK",raising=False)
        async def query(req):
            return web.json_response({"0":{"engine_id":"p","worker_addr":dict.fromkeys("0123","l")}})
        async def post(req):
            data=await req.json()
            kv=data["kv_transfer_params"]
            content=data["messages"][0]["content"]
            empty=content in ("incomplete","eos","visible_eos")
            if content in ("save","active","seed","evict"):
                if content=="active":assert kv["bw_active"] and kv["bw_sid"]
                else:assert kv["bw_tier"]==content and kv["bw_once"] and not kv.get("bw_probe")
            if kv["do_remote_decode"]:
                assert data["max_tokens"]==1 and kv["bw_whole"] and not data["stream"] and not data["ignore_eos"]
                return web.json_response(dict(model="Q",created=1,prompt_token_ids=[5,12],usage=dict(prompt_tokens=2,completion_tokens=1,total_tokens=3),
                    choices=[dict(message=dict(content="" if content=="incomplete" else "a"),finish_reason="stop" if content=="eos" else "length",token_ids=[248046 if content=="visible_eos" else 777],logprobs=dict(content=[{"token":"a"}]))]))
            assert req.headers.get("X-data-parallel-rank")==("2" if bridge else None)
            if empty:
                assert kv["bw_skip"] and not any(k in kv for k in ("bw_whole","bw_first","bw_proof","bw_size")) and data["max_tokens"]==2
                return web.json_response(dict(choices=[dict(message=dict(content="full"))]))
            assert inject(request(kv)).prompt_token_ids==[5,12,777] and data["max_tokens"]==1
            if content=="http_error":return web.Response(status=503)
            usage=dict(prompt_tokens=3,completion_tokens=1,total_tokens=4)
            ch=dict(finish_reason="length",token_ids=[42],logprobs=dict(content=[{"token":"b"}]))
            if not data["stream"]:
                return web.json_response(dict(choices=[dict(**ch,message=dict(content="b"))],usage=usage,kv_transfer_params=kv))
            stream=web.StreamResponse(headers={"Content-Type":"text/event-stream"})
            await stream.prepare(req)
            await stream.write(packet(dict(choices=[dict(delta=dict(content="",role="assistant"))],prompt_token_ids=[5,12,777])))
            await stream.write(packet(dict(choices=[dict(**ch,delta=dict(content="b"))])))
            await stream.write(packet(dict(choices=[],usage=usage)))
            if content!="partial":await stream.write(b"data: [DONE]\n\n")
            return stream
        backend=web.Application()
        backend.router.add_get("/query",query)
        backend.router.add_post("/v1/chat/completions",post)
        async with TestServer(backend) as server:
            base=str(server.make_url("/")).rstrip("/")
            monkeypatch.setattr(conductor,"P",base)
            monkeypatch.setattr(conductor,"D",base)
            async with TestClient(TestServer(conductor.app("pd",base))) as client:
                async def call(stream,text,policy=None):
                    data=dict(messages=[dict(role="user",content=text)],stream=stream,max_tokens=2,logprobs=True,
                        return_token_ids=True,temperature=0,chat_template_kwargs=dict(enable_thinking=False))
                    if stream:data["stream_options"]=dict(include_usage=True)
                    headers={"X-BW-Variant":"first","X-Session":"full-6","X-Turn":"0"}
                    if policy:
                        data["cache_salt"]="fixture"
                        headers.update({"X-BW-Policy":policy,"X-BW-Stage":"B4","X-BW-Trajectory":"1"})
                    res=await client.post("/v1/chat/completions",json=data,headers=headers)
                    assert res.status==200
                    return res
                answer=await (await call(False,"ok")).json()
                assert "kv_transfer_params" not in answer and answer["prompt_token_ids"]==[5,12]
                assert answer["choices"][0]["message"]["content"]=="ab" and answer["choices"][0]["token_ids"]==[777,42]
                assert len(answer["choices"][0]["logprobs"]["content"])==2
                stream=await (await call(True,"ok")).text()
                assert stream.count("[DONE]")==1
                items=[json.loads(x[6:]) for x in stream.splitlines() if x.startswith("data: {")]
                assert len(items)==3 and len(set(x["id"] for x in items))==1
                assert [x["choices"][0]["delta"]["content"] for x in items[:2]]==["a","b"]
                assert items[2]["usage"]==answer["usage"]==dict(prompt_tokens=2,completion_tokens=2,total_tokens=4)
                fallback=await call(False,"incomplete")
                assert fallback.headers["X-BW-Route"]=="fallback"
                assert (await fallback.json())["choices"][0]["message"]["content"]=="full"
                eos=await call(False,"eos")
                assert eos.headers["X-BW-Route"]=="fallback"
                assert (await eos.json())["choices"][0]["message"]["content"]=="full"
                visible=await call(False,"visible_eos")
                assert (await visible.json())["choices"][0]["message"]["content"]=="full"
                for text in ("http_error","partial"):
                    raw=await (await call(True,text)).text()
                    assert "Consumer handoff failed" in raw and "[DONE]" not in raw
                if bridge:
                    for k in ("BW_FEEDBACK","BW_LONG_TIER","BW_STORE","BW_KEEP"):monkeypatch.setenv(k,"1")
                    for pol in ("active","save","seed","evict"):
                        result=await call(False,pol,pol)
                        assert result.headers["X-BW-Route"]=="first"
                        assert ("X-BW-Snapshot" in result.headers)==(pol=="save")
                        assert (await result.json())["choices"][0]["token_ids"]==[777,42]
    asyncio.run(asyncio.wait_for(exercise(),10))
