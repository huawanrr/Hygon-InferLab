import sys,json,time,gzip,re,uuid
from pathlib import Path
from urllib.request import Request,urlopen
from collections import Counter
from verify_server import build_long_code_context

def get(port,endpoint,payload):
    req=Request(f"http://127.0.0.1:{port}/"+endpoint,json.dumps(payload).encode(),{"Content-Type":"application/json"})
    with urlopen(req,timeout=300) as res:
        body=res.read()
        if body and body.strip().startswith(b"{"):return json.loads(body)
        return res.status

def profile(port):
    text=build_long_code_context(15400)
    body=dict(model="Qwen4-35B-A3B",temperature=0,max_tokens=2,ignore_eos=True,
        chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role="user",content=text+"What is pd_ratio?")])
    get(port,"v1/chat/completions",dict(body,cache_salt=uuid.uuid4().hex))
    get(port,"start_profile",{})
    try:
        start=time.monotonic()
        r=get(port,"v1/chat/completions",dict(body,cache_salt=uuid.uuid4().hex))
        print("profile query",port,r["usage"],time.monotonic()-start,flush=True)
    finally:get(port,"stop_profile",{})

def summarize(folder):
    all_rows=[]
    for p in sorted(folder.glob("*.json.gz")):
        kernels=Counter()
        cpu=Counter()
        count=Counter()
        groups=Counter()
        data=json.load(gzip.open(p))
        for e in data["traceEvents"]:
            c=e.get("cat","")
            if e.get("ph")!="X":continue
            n=e.get("name","")
            duration=e.get("dur",0)/1000
            if c in ("kernel","gpu_memcpy","gpu_memset","gpu_kernel"):
                k=re.sub(r"\s+"," ",n)[:180]
                kernels[k]+=duration
                count[k]+=1
                group=next((x for x in ("qsa_sparse","qsa_merge","qsa_mqa","_choose","_qsa","topk","top_k","fused_moe","gemm","rocblas","allreduce","nccl","rccl","chunk_","conv1d","moe","layernorm","sort","rope","copy") if x in n.lower()),"other")
                groups[group]+=duration
            elif c=="cpu_op":cpu[n]+=duration
        report=dict(worker=p.name,total_kernel_ms=sum(kernels.values()),kernels=kernels.most_common(70),count={k:count[k] for k,v in kernels.most_common(70)},group_ms=groups.most_common(),cpu_inclusive_ms=cpu.most_common(25))
        print(p.name[-44:],round(report["total_kernel_ms"],2),[(k,round(v,2)) for k,v in groups.most_common(8)],flush=True)
        all_rows.append(report)
    folder.with_suffix(".json").write_text(json.dumps(all_rows,indent=2))
    if not all_rows or not any(r["total_kernel_ms"] for r in all_rows):raise ValueError("no GPU kernel events")

if __name__=="__main__":
    folder=Path(sys.argv[1])
    if len(sys.argv)>2:profile(int(sys.argv[2]))
    summarize(folder)
