import json,sys,time,uuid,urllib.request
from pathlib import Path
from verify_server import build_long_code_context
from compare_tokens import query,compare

def stream(text,salt,variant,rid,limit=24):
    obj=dict(model="Qwen4-35B-A3B",temperature=0,return_token_ids=True,max_tokens=limit,logprobs=True,top_logprobs=5,stream=True,
        stream_options=dict(include_usage=True),cache_salt=salt,request_id=rid,chat_template_kwargs={"enable_thinking":False},messages=[dict(role="user",content=text)])
    req=urllib.request.Request("http://127.0.0.1:8102/v1/chat/completions",json.dumps(obj).encode(),{"Content-Type":"application/json","X-BW-Variant":variant})
    ids,items,content,finish,usage,stamps=[],[],[],[],[],[]
    done=0
    sequence=set()
    begin=time.monotonic()
    with urllib.request.urlopen(req,timeout=240) as res:
        route=res.headers.get("X-BW-Route")
        for buf in res:
            if not buf.startswith(b"data: "):continue
            if buf.strip()==b"data: [DONE]":
                done+=1
                continue
            part=json.loads(buf[6:])
            if part.get("error"):raise ValueError(part["error"])
            if done:raise ValueError("post-DONE data")
            sequence.add(part["id"])
            if part.get("usage"):usage.append(part["usage"])
            for c in part["choices"]:
                t=c["delta"].get("content")
                if t:
                    content.append(t)
                    stamps.append(time.monotonic()-begin)
                ids.extend(c.get("token_ids") or [])
                items.extend((c.get("logprobs") or {}).get("content") or [])
                if c.get("finish_reason"):finish.append(c["finish_reason"])
    if done!=1 or len(sequence)!=1 or len(finish)!=1 or len(usage)!=1 or not ids or not len(ids)==len(items)==usage[0]["completion_tokens"]:
        raise ValueError((done,sequence,finish,usage,len(ids),len(items)))
    return dict(ids=ids,text="".join(content),tokens=[i["token"] for i in items],logp=[i["logprob"] for i in items],top5=items[0]["top_logprobs"],usage=usage[0],id=sequence.pop(),finish=finish[0],route=route,stamps=stamps)

def main(path,variants):
    prefix=build_long_code_context()
    prompts=["What is 19 + 23? Return only the number.","Complete this Python function.\ndef multiply(x, y):",
        prefix+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",
        prefix+"Which pd_ratio is configured? Reply only with the ratio."]
    if path.exists():raise FileExistsError(path)
    results=[]
    for order in [[0,1,2,3],[3,2,1,0]]:
        salts={k:uuid.uuid4().hex for k in ["direct"]+variants}
        for i in order:
            text=prompts[i]
            direct=query(8101,text,salts["direct"],"both","bwdiag"+str(i)+uuid.uuid4().hex)
            for variant in variants:
                pd=stream(text,salts[variant],variant,"bwdiag"+str(i)+uuid.uuid4().hex)
                c=compare(direct,pd)
                accounting=all(direct["usage"][k]==pd["usage"][k] for k in ["completion_tokens","prompt_tokens","total_tokens"])
                r=dict(order=order,case=i,direct=direct,pd=pd,variant=variant,accounting=accounting,**c)
                results.append(r)
                path.write_text(json.dumps(results,indent=2))
                print(variant,i,pd["route"],accounting,c,flush=True)
    if not all(r["accounting"] and r["passed"] for r in results):raise ValueError("stream mismatch")

if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2:] or ["both","first"])
