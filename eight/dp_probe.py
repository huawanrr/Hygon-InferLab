import concurrent.futures as futures
import json
import sys
import uuid
import time
from urllib.request import urlopen,Request
from pathlib import Path

def test(rank):
    number=29+rank
    key=uuid.uuid4().hex
    data=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=16,chat_template_kwargs={"enable_thinking":False},return_token_ids=True,
        messages=[dict(role="user",content=f"What is {number} + 13? Give just the integer.")],request_id="probe"+str(rank)+key,cache_salt=key)
    req=Request("http://127.0.0.1:8101/v1/chat/completions",json.dumps(data).encode(),
        {"Content-Type":"application/json","X-Data-Parallel-Rank":str(rank)})
    t=time.monotonic()
    with urlopen(req,timeout=230) as response:
        r=json.load(response)
    text=r["choices"][0]["message"]["content"]
    return dict(rank=rank,answer=text,id=r["id"],correct=str(number+13)==text.strip(),tokens=r["choices"][0]["token_ids"],usage=r["usage"],time_s=time.monotonic()-t)

if __name__=="__main__":
    p=Path(sys.argv[1])
    if p.exists():raise FileExistsError(p)
    with futures.ThreadPoolExecutor(4) as workers:
        rows=list(workers.map(test,range(4)))
    p.write_text(json.dumps(rows,indent=2))
    print([(v["rank"],v["answer"],v["time_s"]) for v in rows])
    assert all(v["correct"] and len(v["tokens"])==v["usage"]["completion_tokens"] for v in rows)
