import aiohttp
import asyncio
import hashlib
import uuid
import json
import sys
from pathlib import Path
from verify_server import build_long_code_context
from trace_parts import events,index,parts

async def probe(d,label):
    output=d/(label+".json")
    if output.exists():raise FileExistsError(output)
    key=uuid.uuid4().hex+"-3"
    salt=uuid.uuid4().hex
    ask="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
    rows=[]
    async with aiohttp.ClientSession(read_bufsize=4<<20,timeout=aiohttp.ClientTimeout(total=240)) as client:
        for t in range(5):
            if t in (0,3):
                target="X-HGU-7312" if t==0 else "X-HGU-8713"
                messages=[dict(role="system",content="You are a precise configuration reviewer. Confirm only the requested value. Revision "+str(t)),
                    dict(role="user",content=build_long_code_context(18300,target)+ask)]
            else:
                if t==4:salt=uuid.uuid4().hex
                messages.extend([dict(role="assistant",content=rows[-1]["reply"]),dict(role="user",content="Check once more. "+ask)])
            payload=dict(model="Qwen4-35B-A3B",temperature=0,messages=messages,cache_salt=salt,return_token_ids=True,
                max_tokens=32,chat_template_kwargs={"enable_thinking":False},stream=True,stream_options=dict(include_usage=True))
            headers={"X-BW-Trajectory":"1","X-BW-Stage":"B3","X-BW-Variant":"suffix","X-Session":key,"X-Turn":str(t)}
            ids=[]
            reply=[]
            usage=None
            done=False
            maxline=0
            async with client.post("http://127.0.0.1:8102/v1/chat/completions",headers=headers,json=payload) as resp:
                if resp.status!=200:raise RuntimeError((resp.status,(await resp.text())[:130]))
                async for line in resp.content:
                    maxline=max(maxline,len(line))
                    if not line.startswith(b"data: "):continue
                    if line.strip()==b"data: [DONE]":
                        done=True
                        break
                    item=json.loads(line[6:])
                    if item.get("error"):raise ValueError(item["error"])
                    if item.get("usage"):usage=item["usage"]
                    for c in item.get("choices",[]):
                        reply.append((c.get("delta") or {}).get("content") or "")
                        ids.extend(c.get("token_ids") or [])
            assert done and usage and len(ids)==usage["completion_tokens"] and target in "".join(reply)
            rows.append(dict(turn=t,sha=hashlib.sha256(json.dumps(payload).encode()).hexdigest(),key=key,
                reply="".join(reply),ids=ids,usage=usage,line_max=maxline,messages=len(messages),target=target))
    await asyncio.sleep(.5)
    g,r=index(events(d))
    for row in rows:
        t=row["turn"]
        route=r[key,t]
        sub=g[route["tid"]]
        info=parts(route,sub)
        row.update(path=route["path"],growing=route["growing"],local=info["d_local"],external=info["d_external"],tid=route["tid"])
        print(t,row["messages"],row["growing"],row["path"],row["local"],row["reply"][:30],flush=True)
    output.write_text(json.dumps(rows,indent=2))
    assert [e["growing"] for e in rows]==[False,True,True,False,False]
    for e in rows:
        if e["growing"]:assert e["path"]=="ppd" and e["local"]>0 and not e["external"]
        else:assert e["path"]=="pd" and e["external"]>0 and not e["local"]
    print("confirmed five histories",flush=True)

if __name__=="__main__":asyncio.run(probe(Path(sys.argv[1]),sys.argv[2]))
