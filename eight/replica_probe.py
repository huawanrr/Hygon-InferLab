cases=[(8101,1,n) for n in (0,48,120,200,512,2000)]+[(8101,i,512) for i in (0,2,3)]+[(8100,0,512)]
import json,urllib.request as u,uuid,math
for port,rank,n in cases:
 req=dict(model="Qwen4-35B-A3B",temperature=0,cache_salt=uuid.uuid4().hex,return_token_ids=True,max_tokens=6,logprobs=True,chat_template_kwargs={"enable_thinking":False},messages=[dict(role="user",content=" red"*n+"\nWhat is 13+5? Reply only with the number.")])
 r=u.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(req).encode(),{"Content-Type":"application/json",**({"X-Data-Parallel-Rank":str(rank)} if port==8101 else {})})
 try:
  with u.urlopen(r,timeout=90) as o:y=json.load(o)
  c=y["choices"][0]
  assert c['message']['content'].strip()=='18' and c["token_ids"]==[16,23,248046],(port,rank,n,c["token_ids"])
  assert all(math.isfinite(t["logprob"]) for t in c["logprobs"]["content"])
  print(port,rank,n,y["usage"]["prompt_tokens"],repr(c["message"]["content"])[:36],c["token_ids"][:6],min(t["logprob"] for t in c["logprobs"]["content"]))
 except u.HTTPError as e:raise RuntimeError((port,rank,n,e.code,e.read()[:85])) from e
print("done")
