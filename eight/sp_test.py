import json
import time
import statistics
import sys
import uuid
import urllib.request
import hashlib
import re
from pathlib import Path
from tokenizers import Tokenizer
from run_live_agent_bench import make_code_block

def prompt():
    tok=Tokenizer.from_file("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
    def encode(x):return tok.encode(x,add_special_tokens=False).ids
    content=encode(make_code_block(768,320000))
    end=encode("\nThe final target is BWHG791. Return only the final target, exactly as written.")
    x=tok.decode(content[:65370-len(end)]+end,skip_special_tokens=False)
    assert 65000<len(encode(x))<65400
    return x

def run(text,port):
    payload=dict(model="Qwen4-35B-A3B",temperature=0,stream=True,max_tokens=24,cache_salt=uuid.uuid4().hex,
        return_token_ids=True,stream_options=dict(include_usage=True),chat_template_kwargs=dict(enable_thinking=False),
        messages=[dict(role="user",content=text)])
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(payload).encode(),{"Content-Type":"application/json"})
    t=time.monotonic()
    first=None
    parts=[]
    ids=[]
    done=False
    usage=None
    digest=None
    with urllib.request.urlopen(req,timeout=300) as res:
        for line in res:
            if not line.startswith(b"data: "):continue
            if line.strip()==b"data: [DONE]":
                done=True
                break
            chunk=json.loads(line[6:])
            if chunk.get("prompt_token_ids"):
                digest=hashlib.sha256(json.dumps(chunk["prompt_token_ids"]).encode()).hexdigest()
            if chunk.get("usage"):usage=chunk["usage"]
            for c in chunk.get("choices",[]):
                ids.extend(c.get("token_ids") or [])
                if c["delta"].get("content"):
                    parts.append(c["delta"]["content"])
                    first=first or time.monotonic()
    elapsed=time.monotonic()-t
    if not (done and first and usage and len(ids)==usage["completion_tokens"] and digest):raise ValueError("incomplete sample")
    return dict(port=port,ttft=first-t,wall=elapsed,ids=ids,answer="".join(parts),hash=digest,usage=usage,
        contains="BWHG791" in "".join(parts))

if __name__=="__main__":
    root=Path(sys.argv[1])
    text=prompt()
    samples=[]
    dest=root/"sp.jsonl"
    if dest.exists():raise FileExistsError(dest)
    for i in range(4):
        for port in ((8100,8101) if i%2==0 else (8101,8100)):
            row=run(text,port)
            row["round"]=i
            print(i,port,row["usage"],round(row["ttft"],4),row["contains"],flush=True)
            samples.append(row)
            with dest.open("a") as f:print(json.dumps(row),file=f)
    assert len({r["hash"] for r in samples})==1 and min(r["usage"]["prompt_tokens"] for r in samples)>65000
    info={}
    for p in [8100,8101]:
        logs=(root/f"{p}.log").read_text(errors="replace")
        info[p]=dict(passes=[int(i) for i in re.findall(r"BW_SP_PASS (\d+)",logs)],
            median=statistics.median(r["ttft"] for r in samples if r["port"]==p),
            correct=sum(r["contains"] for r in samples if r["port"]==p))
    info["matched"]=sum(samples[i]["ids"]==samples[i+1]["ids"] for i in range(0,len(samples),2))
    (root/"sp.json").write_text(json.dumps(info,indent=2))
    print(info)
