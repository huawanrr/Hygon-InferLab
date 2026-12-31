import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean
if __package__:
    from .audit import pct,short
else:
    from audit import pct,short

ROOT=Path(__file__).resolve().parents[1]/"results"/"r4"

def load(p):
    return json.loads(p.read_text(encoding="utf8"))

def summary(rows):
    def q(name,level=95):
        return pct([r[name] for r in rows if r.get(name) is not None],level)
    def total(name):
        a=[r[name] for r in rows if r.get(name) is not None]
        return sum(a) if a else None
    brief=dict(n=len(rows),ok=sum(r["ttft_s"]<2 and r["tpot_s"]<.05 for r in rows),
        ppd=sum(r.get("path")=="ppd" for r in rows),ttft50=q("ttft_s",50),ttft95=q("ttft_s"),
        ttft_max=q("ttft_s",100),tpot99=pct([r["tpot_s"]*1e3 for r in rows],99),
        gap99=q("peak_gap_ms",99),first_gap95=q("first_gap_ms"),prompt=total("prompt_tokens"),
        output=total("completion_tokens"),local=total("d_local"),external=total("d_external"),
        tail=total("d_tail"),local_p=total("p_local"),complete95=q("total_s"))
    brief["p_planned"]=sum(r.get("d_local",0)+r.get("d_external",0)-(r.get("p_local") or 0)
        for r in rows if r.get("path")=="pd" and r.get("p_local") is not None)
    for k in ("gate_wait","p_before","p_queue","p_service","ipc_before_first","d_residual","d_queue","d_tail","p_inflight","d_inflight"):
        brief[k]=q(k)
    return brief

def classify(r):
    if not r["turn"]:return "new"
    return "rewrite" if r["is_break"] else "follow"

def group_records(records):
    result=defaultdict(list)
    sessions=defaultdict(list)
    for r in records:
        result[classify(r)].append(r)
        result["all"].append(r)
        sessions[r["session"]].append(r)
    counts={k:summary(v) for k,v in result.items()}
    times=[sum(r["total_s"] for r in g) for g in sessions.values()]
    exposure=[sum(r["ttft_s"]<2 and r["tpot_s"]<.05 for r in g) for g in sessions.values()]
    counts["sessions"]=dict(n=len(times),zero=sum(x==0 for x in exposure),median_ok=pct(exposure,50),
        min_ok=min(exposure),max_ok=max(exposure),min_elapsed=pct(times,0),median_elapsed=pct(times,50),
        max_elapsed=pct(times,100),mean_elapsed=round(mean(times),5))
    return counts

def inspect(p):
    audit=short(p)
    base=load(p)
    source=p.with_suffix(".parts.json")
    records=base["records"]
    if source.exists():
        detailed=load(source)["records"]
        mapping={(r["session"],r["turn"]):r for r in detailed}
        if len(mapping)!=len(records) or len(mapping)!=len(detailed):raise ValueError(("bad coverage",p))
        for r in records:
            a=mapping[r["session"],r["turn"]]
            if any(a[k]!=r[k] for k in r):raise ValueError(("mismatched split",p))
        records=detailed
    groups=group_records(records)
    if groups["all"]["ok"]!=audit["ok"]:raise ValueError(("bad slo",p))
    if "follow" in groups and groups["follow"]["ttft95"]!=audit["follow95"]:raise ValueError(("bad p95",p))
    return dict(audit=audit,detailed=source.exists(),**groups)

def number(n,d=2):
    return "—" if n is None else f"{n:.{d}f}"

def frac(g):
    return str(g["ok"])+"/"+str(g["n"])

def main(root):
    data={}
    for p in sorted(root.glob("*/*/c*.json")):
        if not p.stem[1:].isdigit() or load(p)["summary"]["failed"]:continue
        data[p.relative_to(root).as_posix()]=inspect(p)
    (root/"admission.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    lines=["# 新请求、历史重写和续轮的延迟","","首轮、重写轮和连续前缀轮互斥。所有等待均从原始客户端发请求开始计时，包含入口限流。每一组显示 SLO 通过数和首字 P95 秒。会话用时按该会话的请求总时长求和，包含入口等待，忽略相邻请求之间的客户端开销。零通过表示该会话没有一轮同时达到两个门槛。","","|原始数据|首轮达标|首轮 P95|重写达标|重写 P95|续轮达标|续轮 P95|最大首字|零通过会话|会话用时中位数|最慢会话|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def link(k):
        return "["+k[:-5]+"]("+k+")"
    for k,v in data.items():
        s=v["sessions"]
        items=[link(k)]
        for kind in ("new","rewrite","follow"):
            g=v.get(kind)
            items.extend([frac(g),number(g["ttft95"],3)] if g else ["—","—"])
        items.extend([number(v["all"]["ttft_max"]),str(s["zero"]),number(s["median_elapsed"]),number(s["max_elapsed"])])
        lines.append("|"+"|".join(items)+"|")
    lines.extend(["","## 连续前缀轮的分项","","仅列请求轨迹齐全的分离组。时间列取各分项 P95，不能相加。引擎入口指提交 P HTTP 到 P 调度器接收之间的时长。D 剩余含服务间的 HTTP、队列及计算，异步执行会产生重叠。D 本地、外部和尾部按调度器提交的 token 数加权。D 旁路只计核验通过的请求。","","|原始数据|限流 秒|P 入口 秒|P 排队 秒|P 服务 秒|首字前 IPC 毫秒|D 剩余 秒|D 本地|外部|尾部|旁路|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for k,v in data.items():
        if not v["detailed"] or "follow" not in v:continue
        g=v["follow"]
        denom=g["local"]+g["external"]+g["tail"]
        items=[link(k)]+[number(g[h],3) for h in ("gate_wait","p_before","p_queue","p_service")]
        items.extend([number(g["ipc_before_first"]*1000),number(g["d_residual"],3)])
        items.extend([number(g[h]/denom*100,1)+"%" for h in ("local","external","tail")])
        items.append(str(g["ppd"])+"/"+str(g["n"]))
        lines.append("|"+"|".join(items)+"|")
    (root/"ADMISSION.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(data),"groups",sum(s["all"]["n"] for s in data.values()),"records")

if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
