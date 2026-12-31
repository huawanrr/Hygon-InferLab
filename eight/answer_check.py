import ast
import json
import math
import re
import sys
import uuid
from pathlib import Path
from urllib.request import Request,urlopen

def score(i,text):
    text=text.strip()
    if i!=1:
        return text.strip(" *\n\t.`。") in {0:{"42"},2:{"X-BW1000-CANARY-7492"},3:{"4P4D"}}[i]
    blocks=re.findall(r"```(?:python|py)?\s*\n(.*?)```",text,re.S|re.I)
    try:tree=ast.parse(blocks[0] if blocks else text)
    except SyntaxError:return False
    funcs=[fn for fn in tree.body if isinstance(fn,ast.FunctionDef) and fn.name=="multiply"]
    if len(funcs)!=1:return False
    fn=funcs[0]
    if fn.decorator_list or [a.arg for a in fn.args.args]!=["x","y"] or fn.args.posonlyargs:return False
    body=list(fn.body)
    if ast.get_docstring(fn) is not None:body=body[1:]
    if len(body)!=1 or not isinstance(body[0],ast.Return):return False
    x=body[0].value
    return (isinstance(x,ast.BinOp) and isinstance(x.op,ast.Mult) and isinstance(x.left,ast.Name)
            and isinstance(x.right,ast.Name) and {x.left.id,x.right.id}=={"x","y"})

def first_difference(a,b):
    i=next((i for i,(u,v) in enumerate(zip(a["ids"],b["ids"])) if u!=v),min(len(a["ids"]),len(b["ids"])))
    same=i==len(a["ids"])==len(b["ids"]) and a["text"]==b["text"]
    delta=max((abs(x-y) for x,y in zip(a["logp"][:i],b["logp"][:i])),default=None)
    def top(items):
        return {(x["token"],tuple(x.get("bytes") or [])):x["logprob"] for x in items}
    p=top(a["candidates"][0])
    q=top(b["candidates"][0])
    shared=p.keys()&q.keys()
    return dict(same=same,first_diff=None if same else i,shared=i,prefix_logp_max=delta,
        top5_common=len(shared),top5_max=max((abs(p[k]-q[k]) for k in shared),default=None),
        strict=same and delta is not None and delta<=.001)

def query(port,idx,text,salt,rank,variant="both",join=None):
    rid="bwdiag"+uuid.uuid4().hex
    data=dict(model="Qwen4-35B-A3B",return_token_ids=True,temperature=0,max_tokens=512,logprobs=True,top_logprobs=5,
        messages=[dict(role="user",content=text)],chat_template_kwargs=dict(enable_thinking=False),request_id=rid,cache_salt=salt)
    headers={"Content-Type":"application/json","X-BW-Variant":variant}
    if join:headers["X-BW-Join"]=join
    if port==8101:headers["X-Data-Parallel-Rank"]=str(rank)
    if port==8102:headers.update({"X-Session":rid+"-"+str(rank),"X-Turn":"0"})
    api=f"http://127.0.0.1:{port}/v1/chat/completions"
    with urlopen(Request(api,json.dumps(data).encode(),headers),timeout=220) as result:
        answer=json.load(result)
    c=answer["choices"][0]
    text=c["message"]["content"]
    items=c["logprobs"]["content"]
    ids=c["token_ids"]
    assert len(ids)==len(items)==answer["usage"]["completion_tokens"] and len(ids)>0
    assert all(math.isfinite(v["logprob"]) and all(math.isfinite(k["logprob"]) for k in v["top_logprobs"]) for v in items)
    from hashlib import sha256
    digest=sha256(json.dumps(answer["prompt_token_ids"]).encode()).hexdigest() if answer.get("prompt_token_ids") else None
    return dict(port=port,rank=rank if port!=8100 else None,id=rid,prompt_hash=digest,usage=answer["usage"],text=text,ids=ids,finish=c["finish_reason"],
        cap=512,answer_match=score(idx,text),correct=score(idx,text) and c["finish_reason"]=="stop",logp=[v["logprob"] for v in items],
        candidates=[v["top_logprobs"] for v in items])

def check(d,label,rank=0,variant="both"):
    if variant not in ("both","first"):raise ValueError(variant)
    from verify_server import build_long_code_context
    root=d/label
    root.mkdir()
    context=build_long_code_context()
    prompts=["What is 19 + 23? Return only the number.","Complete this Python function.\ndef multiply(x, y):",
        context+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",
        context+"Which pd_ratio is configured? Reply only with the ratio."]
    result=[]
    for i,prompt in enumerate(prompts):
        cases={}
        salt=uuid.uuid4().hex
        for name,port in (("direct",8101),("repeat",8101),("warm",8101),("producer",8100),("pd",8102),("pd_repeat",8102)):
            current=salt if name in ("direct","warm") else uuid.uuid4().hex
            record=query(port,i,prompt,current,rank,variant)
            cases[name]=record
            (root/f"{i}_{name}.json").write_text(json.dumps(record,indent=1,allow_nan=False))
            print(i,name,record["correct"],record["finish"],len(record["ids"]),repr(record["text"][:21]),flush=True)
        assert len({r["usage"]["prompt_tokens"] for r in cases.values()})==1
        trials={k:record["correct"] for k,record in cases.items()}
        pairs={a+"__"+b:first_difference(cases[a],cases[b]) for a,b in (
            ("direct","repeat"),("direct","producer"),("direct","pd"),("warm","pd"),("pd","pd_repeat"))}
        result.append(dict(i=i,trials=trials,pairs=pairs))
        (root/"summary.json").write_text(json.dumps(result,indent=1,allow_nan=False))
    (root/"done").touch()
    print("scores",{k:sum(r["trials"][k] for r in result) for k in result[0]["trials"]},flush=True)

if __name__=="__main__":check(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 0,*sys.argv[4:])
