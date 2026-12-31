import argparse,json,uuid,urllib.request,os,math
from pathlib import Path
from verify_server import build_long_code_context

def pin(port,salt):
    rank=os.getenv("BW_DIAG_DP")
    if rank is None or port==8100:return {}
    if int(rank) not in range(4):raise ValueError(rank)
    if port==8101:return {"X-data-parallel-rank":rank}
    return {"X-Session":"diag-"+salt+"-"+rank,"X-Turn":"0"}

def query(port,text,salt,variant,rid):
    obj=dict(model="Qwen4-35B-A3B",temperature=0,return_token_ids=True,max_tokens=24,logprobs=True,top_logprobs=5,
        cache_salt=salt,request_id=rid,chat_template_kwargs={"enable_thinking":False},messages=[dict(role="user",content=text)])
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(obj).encode(),{"Content-Type":"application/json","X-BW-Variant":variant,**pin(port,salt)})
    with urllib.request.urlopen(req,timeout=180) as res:
        result=json.load(res)
    choice=result["choices"][0]
    items=choice["logprobs"]["content"]
    assert len(choice["token_ids"])==len(items)>0
    return dict(ids=choice["token_ids"],text=choice["message"]["content"],tokens=[i["token"] for i in items],logp=[i["logprob"] for i in items],top5=items[0]["top_logprobs"],usage=result["usage"],id=result["id"])

def compare(a,b):
    for obj in (a,b):
        if not len(obj["logp"])==len(obj["ids"])==len(obj["tokens"])==obj["usage"]["completion_tokens"] or not obj["ids"]:
            raise ValueError("incomplete token trace")
        if any(not math.isfinite(k) for k in obj["logp"]):raise ValueError("nonfinite logprob")
    match=a["ids"]==b["ids"] and a["tokens"]==b["tokens"] and a["text"]==b["text"] and bool(a["tokens"])
    delta=max((abs(u-v) for u,v in zip(a["logp"],b["logp"])),default=None) if match else None
    return dict(match=match,max_abs_logp=delta,passed=match and delta is not None and delta<=.001)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("variant")
    args=p.parse_args()
    prefix=build_long_code_context()
    prompts=["What is 19 + 23? Return only the number.","Complete this Python function.\ndef multiply(x, y):",
        prefix+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",
        prefix+"Which pd_ratio is configured? Reply only with the ratio."]
    results=[]
    for i,t in enumerate(prompts):
        salts=[uuid.uuid4().hex for _ in range(4)]
        group={}
        for j,(name,port) in enumerate([("direct",8101),("producer",8100),("pd",8102),("repeat",8101)]):
            rid="bwdiag"+str(i)+uuid.uuid4().hex
            group[name]=query(port,t,salts[j],args.variant,rid)
        group.update(compare(group["direct"],group["pd"]))
        group["repeat_vs_direct"]=compare(group["direct"],group["repeat"])
        group["p_vs_direct"]=compare(group["direct"],group["producer"])
        print(i,group["match"],group["max_abs_logp"],group["p_vs_direct"],group["repeat_vs_direct"],flush=True)
        results.append(group)
        args.out.write_text(json.dumps(results,indent=2))
    print("quality",sum(r["passed"] for r in results),flush=True)

if __name__=="__main__":main()
