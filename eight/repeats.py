from hashlib import sha256
from pathlib import Path
from collections import Counter
import sys
import json
import time
import uuid

def count(items):
    counts=Counter(items)
    pairs=len(items)*(len(items)-1)//2
    return dict(samples=len(items),unique=len(counts),pairs=pairs,same=sum(x*(x-1)//2 for x in counts.values()))

def summarize(rows):
    from precision import compare
    score={}
    groups=sorted({(r["case"],r["path"]) for r in rows})
    for case,path in groups:
        values=[r for r in rows if (r["case"],r["path"])==(case,path)]
        if len({(r["hash"],r["result"]["usage"]["prompt_tokens"]) for r in values})!=1:raise ValueError("mismatched input")
        if any(r["observed"]!=r["expected"] and r["offset"]>=2 for r in values):raise ValueError("wrong historical window")
        outputs=[x["result"] for x in values]
        pairs=[compare(y,x) for i,x in enumerate(outputs) for y in outputs[:i]]
        stats=count([(v["text"],tuple(v["ids"])) for v in outputs])
        score.setdefault(case,{})[path]=dict(**stats,prompt=outputs[0]["usage"]["prompt_tokens"],
            top=count([tuple(v["token"] for v in r["top5"]) for r in outputs])["same"],
            strict=sum(v["strict"] for v in pairs),offsets=dict(Counter(str(a["offset"]) for a in values)),
            max_delta=max((v["delta"] for v in pairs if v["equal"]),default=None))
    return score

def run(d,loc,n):
    from run_live_agent_bench import build_sessions
    from verify_server import build_long_code_context
    from compare_tokens import query
    from precision import trace
    if n<2:raise ValueError("expected at least two passes")
    path=d/(loc+".json")
    if path.exists():raise FileExistsError(path)
    prompts=build_sessions(1,8,8000,1600,.125,42)[0]
    cases={"agent":prompts[0]["prompt"],"compact":prompts[2]["prompt"],
        "q4":build_long_code_context()+"Which pd_ratio is configured? Reply only with the ratio."}
    rows=[]
    for key,txt in cases.items():
        cache=uuid.uuid4().hex
        for i in range(n):
            for role in (["fresh","hit","pd"] if i%2==0 else ["pd","hit","fresh"]):
                salt=cache if role=="hit" else uuid.uuid4().hex
                start=time.monotonic()
                value=query(8102 if role=="pd" else 8101,txt,salt,"both","bwdiag"+uuid.uuid4().hex)
                row=dict(case=key,path=role if role!="hit" or i else "prime",result=value,iteration=i,
                    hash=sha256(txt.encode()).hexdigest(),seconds=time.monotonic()-start)
                rows.append(row)
                print(key,role,i,round(row["seconds"],3),round(value["logp"][0],6),flush=True)
                path.write_text(json.dumps(dict(rows=rows),indent=2,allow_nan=False))
    _,grams,_=trace(d)
    for r in rows:
        rid=r["result"]["id"]
        m,=[a for a in grams if a["tid"]==rid or a["tid"].startswith(rid+"-")]
        r.update({k:m[k] for k in ("offset","observed","expected")})
        if r["path"] in ("prime","fresh") and r["offset"]!=0:raise ValueError("cold request hit")
    stats=summarize(rows)
    path.write_text(json.dumps(dict(rows=rows,summary=stats),indent=2,allow_nan=False))
    print(loc,len(rows),"done",flush=True)
    (d/(loc+".done")).touch()

if __name__=="__main__":run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
