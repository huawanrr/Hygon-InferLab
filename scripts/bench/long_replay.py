import asyncio, argparse, time, json, uuid
from pathlib import Path
import aiohttp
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

async def snapshot(client,url):
    async with client.get(url+"/metrics") as res:
        res.raise_for_status()
        text=await res.text()
    return {key:sum(float(x.split()[-1]) for x in text.splitlines() if x.startswith("vllm:"+key+"{")) for key in (
        "time_to_first_token_seconds_count","time_to_first_token_seconds_sum","request_queue_time_seconds_sum","request_prefill_time_seconds_sum")}

async def run(args):
    salt=uuid.uuid4().hex
    trace=generate_trace(args.sessions,seed=args.seed,arrival_span_s=0)
    async def one(s,client):
        previous=[]
        key=s["session_id"]
        for e in trace["events"]:
            if e["session_id"]!=key: continue
            if e["event"]=="tool_wait" and not args.dry:
                await asyncio.sleep(e["est_wait_s"]*args.gap_scale)
            if e["event"]!="request": continue
            ids=grow(previous,e,args.context)
            text=tok.decode(ids,skip_special_tokens=False)
            reply=[]
            usage=None
            first=None
            done=False
            start=time.monotonic()
            if args.dry:
                previous=encode(text+" example"*e["output_tokens"])
                print(key,e["turn"],len(ids),len(encode(text)),e["prefix_break"])
                continue
            urls=args.url.split(",")
            url=urls[int(key.split("_")[-1])%len(urls)]
            before=await snapshot(client,url) if args.sessions==1 else None
            start=time.monotonic()
            async with client.post(url+"/v1/chat/completions",headers={"X-Session":salt+key},json={
                "model":"Qwen4-35B-A3B","messages":[{"role":"user","content":text}],
                "temperature":0,"stream":True,"max_tokens":e["output_tokens"],
                "stream_options":{"include_usage":True},"cache_salt":salt,
                "chat_template_kwargs":{"enable_thinking":False}}) as res:
                res.raise_for_status()
                async for line in res.content:
                    if not line.startswith(b"data: "): continue
                    if line.strip()==b"data: [DONE]":
                        done=True
                        break
                    item=json.loads(line[6:])
                    if item.get("usage"): usage=item["usage"]
                    for choice in item.get("choices",[]):
                        chunk=choice.get("delta",{}).get("content")
                        if chunk:
                            first=first or time.monotonic()
                            reply.append(chunk)
            stop=time.monotonic()
            assert done and first and usage
            previous=encode(text+"\nAssistant response:\n"+"".join(reply)+"\nTool output:\n")
            record=dict(event=e,salt=salt,usage=usage,ttft_s=first-start,
                tpot_ms=(stop-first)*1000/max(1,usage["completion_tokens"]-1),total_s=stop-start)
            if before is not None:
                after=await snapshot(client,url)
                record["metric_delta"]={k:after[k]-v for k,v in before.items()}
            with Path(args.out).open("a") as f: print(json.dumps(record),file=f)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as client:
        await asyncio.gather(*(one(s,client) for s in trace["sessions"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8102")
    p.add_argument("--out",default="results/long.jsonl")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--sessions",type=int,default=1)
    p.add_argument("--gap-scale",type=float,default=1)
    p.add_argument("--context",type=int,default=65536)
    p.add_argument("--dry",action="store_true")
    asyncio.run(run(p.parse_args()))
