import asyncio, argparse, time, json, uuid, os
import idle
from pathlib import Path
from hashlib import sha256
import aiohttp
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from tokenizers import Tokenizer
from benchmarks.trace_replayer.trace_gen import generate_trace
from run_live_agent_bench import make_code_block

tok=Tokenizer.from_file("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
def encode(text):
    return tok.encode(text,add_special_tokens=False).ids

def grow(previous,e,limit):
    target=min(e["prompt_tokens"],limit-e["output_tokens"]-256)
    if e.get("prefix_break"):
        previous=previous[:e["keep_prefix_tokens"]]
    if len(previous)>target-128:
        previous=previous[:min(4096,target//2)]
    ident=int(e["session_id"].split("_")[-1])*1000+e["turn"]
    task=encode(f"\nReview handler_{ident} in this log. Explain edge cases, then propose a test patch.\n")
    delta=target-len(previous)-len(task)
    unit=encode(make_code_block(ident,240))
    return previous+(unit*(1+delta//len(unit)))[:delta]+task

async def sample_metrics(client,url):
    async with client.get(url+"/metrics") as res:
        res.raise_for_status()
        text=await res.text()
    return {key:sum(float(x.split()[-1]) for x in text.splitlines() if x.startswith("vllm:"+key+"{")) for key in (
        "time_to_first_token_seconds_count","time_to_first_token_seconds_sum","request_queue_time_seconds_sum","request_prefill_time_seconds_sum")}

async def run(args):
    salt=uuid.uuid4().hex
    loop=asyncio.get_running_loop()
    async def prepare(fn,*values):
        if args.sessions==1:
            return fn(*values)
        return await loop.run_in_executor(pool,fn,*values)
    trace=generate_trace(args.sessions,seed=args.seed,arrival_span_s=0)
    if args.stage and (args.gap_scale!=1 or not (args.replay_replies or args.capture_replies) or not args.variant or os.getenv("BW_POLICY")):
        raise ValueError("staged replay needs original tool waits, captured or fixed histories and no external policy")
    visits=idle.schedule(trace) if args.stage else {}
    reference={}
    if args.replay_replies:
        for line in Path(args.replay_replies).read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            event=row['event']
            index=event['session_id'],event['turn']
            if index in reference or sha256(row['reply'].encode()).hexdigest()!=row['reply_hash']:
                raise ValueError(('invalid transcript',index))
            reference[index]=row
        expected={(e['session_id'],e['turn']):e for e in trace['events'] if e['event']=='request'}
        if expected!={k:r['event'] for k,r in reference.items()}:
            raise ValueError('Transcript does not match requested trace')
    capture=Path(args.out+('.replies' if args.capture_replies else '.generated')) if args.capture_replies or args.replay_replies else None
    if capture and not args.dry:
        capture.touch(mode=0o600,exist_ok=False)
    if reference:
        expected={(e["session_id"],e["turn"]):e for e in trace["events"] if e["event"]=="request"}
        if expected!={k:v["event"] for k,v in reference.items()}:raise ValueError("trace mismatch")
    async def one(s,client):
        previous=[]
        key=s["session_id"]
        snapshot=None
        for e in trace["events"]:
            if e["session_id"]!=key: continue
            if e["event"]=="tool_wait" and not args.dry:
                seconds=e["est_wait_s"]*args.gap_scale
                until=time.monotonic()+seconds
                event=visits.get((key,e["turn"]))
                if args.stage in ("B4","B5") and event and event["phase"]=="save" and event["cold"] and snapshot:
                    await idle.wait(args.out,key,e["turn"],seconds,snapshot,until)
                await asyncio.sleep(max(0.,until-time.monotonic()))
            if e["event"]!="request": continue
            compact=bool(e.get("prefix_break") or len(previous)>min(e["prompt_tokens"],args.context-e["output_tokens"]-256)-128)
            ids=grow(previous,e,args.context)
            text=await prepare(decode,ids)
            prompt_hash=sha256(text.encode()).hexdigest()
            source=reference.get((key,e['turn']))
            if source and source['prompt_hash']!=prompt_hash:
                raise ValueError(('prompt mismatch',key,e['turn']))
            reply=[]
            usage=None
            first=None
            visible=[]
            done=False
            start=time.monotonic()
            if args.dry:
                previous=encode(text+"\nAssistant response:\n"+source["reply"]+"\nTool output:\n") if source else encode(text+" example"*e["output_tokens"])
                print(key,e["turn"],len(ids),len(encode(text)),e["prefix_break"])
                continue
            urls=args.url.split(",")
            url=urls[int(key.split("_")[-1])%len(urls)]
            before=await sample_metrics(client,url) if args.sessions==1 else None
            start=time.monotonic()
            headers={"X-Session":salt+key,"X-Turn":str(e["turn"])}
            visit=visits.get((key,e["turn"]))
            if args.stage:
                v,pol=idle.choose(args.stage,visit,args.variant=="first")
                headers.update({"X-BW-Stage":args.stage,"X-BW-Trajectory":"1"})
            else:v,pol=args.variant,os.getenv("BW_POLICY")
            if args.interleave:headers["X-BW-Prefill"]="interleave"
            if os.getenv("BENCH_CHUNK"):headers["X-BW-Cold-Chunk"]=os.environ["BENCH_CHUNK"]
            if os.getenv("BENCH_JOIN"):headers["X-BW-Join"]=os.environ["BENCH_JOIN"]
            if v:headers["X-BW-Variant"]=v
            if pol:headers["X-BW-Policy"]=pol
            if compact:headers["X-BW-Reset"]="1"
            payload={
                "model":"Qwen4-35B-A3B","messages":[{"role":"user","content":text}],
                "temperature":0,"stream":True,"max_tokens":e["output_tokens"],
                "stream_options":{"include_usage":True},"cache_salt":salt,
                "chat_template_kwargs":{"enable_thinking":False}}
            finish_reason=None
            quality={}
            if args.quality:
                payload.update(return_token_ids=True,logprobs=True,top_logprobs=0)
                quality=dict(tokens=[],logp=[],prompt_ids_hash=None)
            async with client.post(url+"/v1/chat/completions",headers=headers,json=payload) as res:
                if res.status!=200:
                    detail=(await res.text())[:450]
                    raise RuntimeError((key,e["turn"],res.status,detail))
                snapshot=res.headers.get("X-BW-Snapshot")
                async for line in res.content:
                    if not line.startswith(b"data: "): continue
                    if line.strip()==b"data: [DONE]":
                        done=True
                        stop=time.monotonic()
                        await res.read()
                        break
                    item=json.loads(line[6:])
                    if args.quality and item.get("prompt_token_ids"):
                        actual=sha256(json.dumps(item["prompt_token_ids"]).encode()).hexdigest()
                        if quality["prompt_ids_hash"] not in (None,actual):
                            raise ValueError(("prompt ids changed",key,e["turn"]))
                        quality["prompt_ids_hash"]=actual
                    if item.get("usage"): usage=item["usage"]
                    for choice in item.get("choices",[]):
                        if choice.get("finish_reason") is not None:
                            if finish_reason is not None and finish_reason!=choice["finish_reason"]:raise ValueError("multiple completion reasons")
                            finish_reason=choice["finish_reason"]
                        if args.quality:
                            quality["tokens"].extend(choice.get("token_ids") or [])
                            quality["logp"].extend(v["logprob"] for v in
                                (choice.get("logprobs") or {}).get("content") or [])
                        chunk=choice.get("delta",{}).get("content")
                        if chunk:
                            visible.append(time.monotonic())
                            first=first or visible[-1]
                            reply.append(chunk)
            assert done and first and usage
            if args.quality and not len(quality["tokens"])==len(quality["logp"])==usage["completion_tokens"]:
                raise ValueError(("incomplete token audit",key,e["turn"],len(quality["tokens"]),
                                  len(quality["logp"]),usage["completion_tokens"]))
            current="".join(reply)
            reply_hash=sha256(current.encode()).hexdigest()
            history=source['reply'] if source else current
            previous=await prepare(encode,text+"\nAssistant response:\n"+history+"\nTool output:\n")
            peak=max(zip(visible,visible[1:]),key=lambda pair:pair[1]-pair[0],default=None)
            record=dict(event=e,salt=salt,usage=usage,ttft_s=first-start,
                prompt_hash=prompt_hash,reply_hash=reply_hash,compact=compact,
                settings=dict(seed=args.seed,sessions=args.sessions,gap_scale=args.gap_scale,
                    context=args.context,model=payload["model"],temperature=payload["temperature"],
                    stream=payload["stream"],enable_thinking=payload["chat_template_kwargs"]["enable_thinking"],
                    include_usage=payload["stream_options"]["include_usage"],max_tokens=payload["max_tokens"]),
                variant=v,interleave=args.interleave,active=(pol=="active" or args.stage in ("B4","B5")),
                visible_chunks=len(visible),finish_reason=finish_reason,
                first_gap_ms=1000*(visible[1]-first) if len(visible)>1 else None,
                peak_gap_ms=1000*(peak[1]-peak[0]) if peak else None,peak_gap_window=peak,
                history_from='reference' if source else 'live',
                start=start,stop=stop,server=url,
                tpot_ms=(stop-first)*1000/max(1,usage["completion_tokens"]-1),total_s=stop-start)
            if args.stage:record.update(stage=args.stage,policy=pol,snapshot=snapshot,visit=visit)
            if source:
                record['text_match']=current==source['reply']
            record["settings"]["quality"]=args.quality
            if capture:
                with capture.open('a',encoding='utf8') as stream:
                    print(json.dumps(dict(event=e,reply=current,reply_hash=reply_hash,prompt_hash=prompt_hash,
                                          **quality),allow_nan=False),file=stream)
            if before is not None:
                after=await sample_metrics(client,url)
                record["metric_delta"]={k:after[k]-v for k,v in before.items()}
            with Path(args.out).open("a") as f: print(json.dumps(record),file=f)
    with ProcessPoolExecutor(max_workers=min(4,args.sessions),mp_context=multiprocessing.get_context("spawn")) as pool:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900),read_bufsize=4<<20,connector=aiohttp.TCPConnector(force_close=True)) as client:
            jobs=[asyncio.create_task(one(s,client)) for s in trace["sessions"]]
            try:
                await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    if not job.done():job.cancel()
                await asyncio.gather(*jobs,return_exceptions=True)

def decode(ids):
    return tok.decode(ids,skip_special_tokens=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8102")
    p.add_argument("--out",default="results/long.jsonl")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--sessions",type=int,default=1)
    p.add_argument("--gap-scale",type=float,default=1)
    p.add_argument("--context",type=int,default=65536)
    p.add_argument("--dry",action="store_true")
    p.add_argument("--variant")
    p.add_argument("--stage",choices=idle.STAGES)
    p.add_argument("--quality",action="store_true")
    p.add_argument("--interleave",action="store_true")
    choice=p.add_mutually_exclusive_group()
    choice.add_argument("--capture-replies",action="store_true")
    choice.add_argument("--replay-replies")
    asyncio.run(run(p.parse_args()))
