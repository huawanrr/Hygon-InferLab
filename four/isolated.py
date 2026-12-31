import json,sys,uuid,urllib.request,urllib.error,math,os
from pathlib import Path
from verify_server import build_long_code_context
prefix=build_long_code_context()
tests=["What is 19 + 23? Return only the number.","Complete this Python function.\ndef multiply(x, y):",prefix+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",prefix+"Which pd_ratio is configured? Reply only with the ratio."]
def query(url,t,salt):
    obj=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=24,logprobs=True,top_logprobs=5,return_token_ids=True,cache_salt=salt,chat_template_kwargs={"enable_thinking":False},messages=[dict(role="user",content=t)])
    req=urllib.request.Request(url+"/v1/chat/completions",json.dumps(obj).encode(),{"Content-Type":"application/json","X-BW-Variant":os.getenv("BW_VARIANT","native")})
    try:
        with urllib.request.urlopen(req,timeout=150) as res: data=json.load(res)
    except urllib.error.HTTPError as ex:
        print(ex.code,ex.read()[:350])
        raise
    c=data['choices'][0]
    items=c['logprobs']['content']
    ids=c['token_ids']
    assert len(items)==len(ids)==data['usage']['completion_tokens']>0
    assert all(math.isfinite(i['logprob']) for i in items)
    return dict(ids=ids,text=c['message']['content'],logp=[i['logprob'] for i in items],top5=items[0]['top_logprobs'],usage=data['usage'],finish=c['finish_reason'])
def compare(a,b):
    eq=a['ids']==b['ids'] and a['text']==b['text']
    delta=max(abs(u-v) for u,v in zip(a['logp'],b['logp'])) if eq else None
    return dict(equal=eq,delta=delta,passed=eq and delta<=.001)
def check_repeat(rows,performance_only=False):
    if len(rows)!=4:raise ValueError("incomplete direct test")
    for way in ("first","repeat"):
        text=[r[way]["text"].strip() for r in rows]
        if text[0]!="42" or not text[1] or "X-BW1000-CANARY-7492" not in text[2] or "4P4D" not in text[3]:
            raise ValueError(("direct answer",way))
    for i,row in enumerate(rows):
        if "performance_only" in row and row["performance_only"] is not performance_only:raise ValueError(("test mode",i))
        a,b=row["first"],row["repeat"]
        for sample in (a,b):
            if (not len(sample["ids"])==len(sample["logp"])>0 or not all(math.isfinite(x) for x in sample["logp"])):
                raise ValueError(("invalid direct sample",i))
        if a["usage"]["prompt_tokens"]!=b["usage"]["prompt_tokens"] or compare(a,b)!={k:row[k] for k in ("passed","equal","delta")}:
            raise ValueError(("direct comparison",i))
        print("first token",i,a["ids"][0],b["ids"][0],a["logp"][0],b["logp"][0],flush=True)
    count=sum(r["passed"] is True for r in rows)
    print("strict",count,"of",len(rows),"performance-only" if performance_only else "quality",flush=True)
    if count!=len(rows) and not performance_only:raise ValueError("direct precision failed")
    return count

def main(argv):
    if len(argv) not in (2,3) or len(argv)==3 and argv[2]!="--performance-only":raise ValueError("test mode")
    performance_only=len(argv)==3
    root=Path(argv[0])
    for url in argv[1].split(','):
        rows=[]
        for i,t in enumerate(tests):
            salt=[uuid.uuid4().hex for _ in range(2)]
            a,b=[query(url,t,s) for s in salt]
            rows.append(dict(first=a,repeat=b,performance_only=performance_only,**compare(a,b)))
            print(url,i,compare(a,b),flush=True)
            (root/('isolated_'+url.split(':')[-1]+'.json')).write_text(json.dumps(rows,indent=2))
        check_repeat(rows,performance_only)

if __name__=='__main__':main(sys.argv[1:])
