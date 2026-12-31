import json
import math
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"results"/"r4"

def loads(f):
    return json.loads(f.read_text(encoding="utf8"))

def compare(a,b):
    for v in (a,b):
        if not len(v["tokens"])==len(v["ids"])==len(v["logp"])==v["usage"]["completion_tokens"] or not v["ids"]:
            raise ValueError("incomplete output")
        if not all(math.isfinite(i) for i in v["logp"]):raise ValueError("invalid output")
    equal=all(a[k]==b[k] for k in ("tokens","ids","text"))
    diff=max(abs(x-y) for x,y in zip(a["logp"],b["logp"])) if equal else None
    top=lambda v:[(x["token"],x["logprob"]) for x in v["top5"]]
    same_top=[x for x,y in top(a)]==[x for x,y in top(b)]
    top_diff=max(abs(u[1]-v[1]) for u,v in zip(top(a),top(b))) if same_top else None
    return dict(equal=equal,delta=diff,strict=equal and diff<=.001,top=same_top,top_delta=top_diff)

def trace(d):
    groups=defaultdict(lambda:defaultdict(list))
    ngrams=[]
    routes=[]
    for name in ("8100","8101","router"):
        for line in (d/(name+".log")).open(encoding="utf8",errors="replace"):
            if "BW_TRACE " not in line:continue
            e=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
            if e["kind"]=="ngram":
                if name=="8101":ngrams.append(e)
                continue
            if e["kind"]=="router":routes.append(e)
            for tid in e["tid"] if isinstance(e["tid"],list) else [e["tid"]]:
                groups[tid][e["kind"]].append(e)
    return groups,ngrams,routes

def join(v,events,d):
    groups,ngrams,routes=events
    if not ngrams:return None
    obs,=[x for x in ngrams if x["tid"].startswith(v["id"]+"-") or x["tid"]==v["id"]]
    route,=[x for x in routes if x["begin"]<=obs["stamp"]<=x["stop"] and x["tid"][1]=="v"]
    g=groups[route["tid"]]
    n=v["usage"]["prompt_tokens"]
    local=g["D_hit"][-1]["local"]
    external=g["D_alloc"][0]["external"]
    offset=obs["offset"]
    if offset!=external+local:raise ValueError((d,route["tid"],offset,external,local))
    if offset>=2 and obs["observed"]!=obs["expected"]:raise ValueError((d,"bad PLE state"))
    hashes={x["rank"]:x["bytes"] for x in g["digest"]}
    if external and (sorted(hashes)!=[0,1,2,3] or not all(hashes.values()) or len(g["digest"])!=4):raise ValueError((d,"digest coverage"))
    return dict(tid=route["tid"],path=route["path"],n=n,local=local,external=external,offset=offset,
                tail=n-offset+(route["path"]=="first"),observed=obs["observed"],expected=obs["expected"],
                checked=offset>=2 and obs["observed"]==obs["expected"],bytes_per_rank=hashes)

def main():
    data={}
    lines=["# 交接时的输入窗口和已传输字节","","按返回请求 ID 查找 D 端首个 n-gram 记录，再按诊断时间段关联唯一传输 ID。偏移至少为 2 时，比较 PLE 接收的两个 ID 与调度器输入中的前两个真实历史 ID。设备校验覆盖实际发送的字节段，表中列出单个 rank 的最小校验字节数。独立测试第 4 题的前五名按顺序和概率复核，最大偏差仅对候选与排序全相同时计算。","","|原始数据|严格通过|第 4 题前五名同序|前五名最大差|D 起点|D 尾部|PLE 观测|历史 ID|已校验 rank|每 rank 字节|","|---|---:|---|---:|---:|---:|---|---|---:|---:|"]
    for d in sorted(ROOT.iterdir()):
        if not (d/"router.log").exists() or not (d/"8101.log").exists():continue
        events=None
        for path in sorted([d/"isolated.json",d/"first_check.json",*d.glob("quality_*.json")]):
            if not path.exists():continue
            raw=loads(path)
            if len(raw)!=4 or "pd" not in raw[0]:continue
            if events is None:events=trace(d)
            key=path.relative_to(ROOT).as_posix()
            rows=[]
            for v in raw:
                metrics={k:compare(v["direct"],v[k]) for k in ("pd","repeat","producer")}
                if metrics["pd"]["strict"]!=v["passed"]:raise ValueError(("bad verdict",key))
                rows.append(dict(**metrics,trace=join(v["pd"],events,d)))
            data[key]=rows
            last=rows[-1]
            stats=last["pd"]
            tr=last["trace"]
            passed=sum(r["pd"]["strict"] for r in rows)
            info=[f"[{key}]({key})",f"{passed}/4","是" if stats["top"] else "否",f'{stats["top_delta"]:.6f}' if stats["top"] else "—"]
            if tr:
                info+=[tr["offset"],tr["tail"],tr["observed"],tr["expected"],len(tr["bytes_per_rank"]),min(tr["bytes_per_rank"].values(),default=0)]
            else:info+=["—"]*6
            lines.append("|"+"|".join(map(str,info))+"|")
    (ROOT/"precision.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    (ROOT/"PRECISION.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(data),"precision groups")

if __name__=="__main__":main()
