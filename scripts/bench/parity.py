import json, uuid, urllib.request, sys, time, re
from pathlib import Path
from verify_server import build_long_code_context
from compare_tokens import pin,compare

def post(port,text,salt,variant=None):
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=24,logprobs=True,top_logprobs=5,return_token_ids=True,
        cache_salt=salt,chat_template_kwargs={"enable_thinking":False},
        messages=[dict(role="user",content=text)])).encode(),{"Content-Type":"application/json",**pin(port,salt),**({"X-BW-Variant":variant} if variant else {})})
    with urllib.request.urlopen(req,timeout=240) as res:
        obj=json.load(res)
    x=obj["choices"][0]
    items=x["logprobs"]["content"]
    return dict(ids=x["token_ids"],top5=items[0]["top_logprobs"],text=x["message"]["content"],tokens=[i["token"] for i in items],logp=[i["logprob"] for i in items],usage=obj["usage"])

def main(folder,variant=None):
    prefix=build_long_code_context()
    prompts=["What is 19 + 23? Return only the number.",
        "Complete this Python function.\ndef multiply(x, y):",
        prefix+"Which canary_header_value is in config/production_token.yaml? Reply only with the value.",
        prefix+"Which pd_ratio is configured? Reply only with the ratio."]
    pairs=[]
    direct=uuid.uuid4().hex
    remote=uuid.uuid4().hex
    for i,text in enumerate(prompts):
        a=post(8101,text,direct)
        b=post(8102,text,remote,variant)
        comparison=compare(a,b)
        same=comparison["match"]
        diff=comparison["max_abs_logp"]
        accounting=all(a["usage"][k]==b["usage"][k] for k in ("prompt_tokens","completion_tokens","total_tokens"))
        pairs.append(dict(direct=a,pd=b,match=same,max_abs_logp=diff,variant=variant,accounting=accounting,strict=comparison["passed"] and accounting))
        print(i,same,diff,flush=True)
        (folder/("parity.json" if variant is None else f"parity_{variant}.json")).write_text(json.dumps(pairs,indent=2))
    sends=[tuple(map(int,m)) for m in re.findall(r"BW_SEND (\d+) (\d+) (-?\d+)",(folder/"8100.log").read_text())]
    if (folder/"bridge").exists():
        from trace_parts import events
        traces=list(events(folder))
        transitions=[v for v in traces if v["kind"]=="hetero"]
        assert transitions and all(0<v["external"]<=v["n"] and v["bytes"]>0 and 0<=v["dp_rank"]<4 for v in transitions)
    else:
        assert sends and all(n>0 and size>0 and rc==0 for n,size,rc in sends)
    assert all(x["match"] for x in pairs)
    if variant:assert all(x["strict"] for x in pairs),"logprob tolerance exceeded"

if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
