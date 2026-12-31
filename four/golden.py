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
if __name__=='__main__':
    root=Path(sys.argv[1])
    for url in sys.argv[2].split(','):
        salt=[uuid.uuid4().hex for _ in range(2)]
        rows=[]
        for i,t in enumerate(tests):
            a,b=[query(url,t,s) for s in salt]
            rows.append(dict(first=a,repeat=b,**compare(a,b)))
            print(url,i,compare(a,b),flush=True)
            (root/('quality_'+url.split(':')[-1]+'.json')).write_text(json.dumps(rows,indent=2))
        assert rows[0]['first']['text'].strip()=='42' and 'X-BW1000-CANARY-7492' in rows[2]['first']['text'] and '4P4D' in rows[3]['first']['text']
