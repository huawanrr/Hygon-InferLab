from collections import Counter
from statistics import median
import json
import sys
from pathlib import Path
from report import root,number,load,link
from trace_parts import events,index
from audit import pct

def assess(d,label,grouped,routes):
    data=load(d/f"{label}.tier.json")
    rows=data["rows"]
    keyed={(r["sid"],r["turn"]):r for r in rows}
    calls={r["tid"]:r for r in routes.values()}
    wakes=[]
    backups=[]
    probes=[]
    for r in rows:
        tid=r["tid"]
        trace=grouped[tid]
        if trace["load_invalid"] or trace["store_failed"] or trace["transfer_error"]:raise ValueError(("transfer error",tid))
        if r["saved"]:
            c=trace["tier_commit"]
            if len(c)!=1 or not c[0]["success"] or not c[0]["current"]:raise ValueError(("bad commit",tid))
            call=calls[tid]
            second=call.get("second")
            put=trace["store_put"][0]
            freeze=trace["save_snapshot"]
            pressure=trace["save_backpressure"]
            if len(pressure)+len(freeze)>1:raise ValueError(("ambiguous save mode",tid))
            if c[0]["stamp"]<put["stamp"]:raise ValueError("commit before save")
            backups.append(dict(tid=tid,backpressure=bool(pressure),bytes=put["bytes"],put=put["seconds"]*1000,
              snapshot=freeze[0]["seconds"]*1000 if freeze else None,
              gap=1000*(second-call["first"]) if second and call.get("first") else None,
              early=bool(second and second<put["stamp"]),started=bool(trace["D_rank_batch"] and
                  trace["D_rank_batch"][0]["host_start"]<put["stamp"])))
        if r["phase"]=="ordinary":
            observation=ordinary(r,trace)
            if observation:probes.append(observation)
        if r["phase"]!="wake":continue
        prior=keyed[r["sid"],r["visit"]["seed"]]
        if prior["phase"]!="save":raise ValueError("missing snapshot seed")
        k=grouped[prior["tid"]]["tier_seed"]
        length=k[0]["n"] if k else None
        delta=r["tokens"]-length if length else None
        valid=bool(length and not r["expired"] and delta>0)
        direct=any(t.get("direct") for t in trace["wake_plan"])
        closed=[t["computed"] for t in trace["probe_closed"]]
        if any(closed) or len(closed)>1 or (closed and (r["path"]!="first" or direct)):
            raise ValueError(("unsafe retry",tid))
        if r["loaded"] and (not valid or r["path"]!="store" or not 0<delta<=1024 or r["external"]!=length):
            raise ValueError(("bad restore",tid))
        if trace["tier_preserve"] and trace["tier_evict"]:raise ValueError("protected pages were evicted")
        wakes.append(dict(sid=r["sid"],turn=r["turn"],tid=tid,n=r["tokens"],seed=length,delta=delta,eligible=valid and delta<=1024,
            valid=valid,compact=r["compact"],path=r["path"],loaded=r["loaded"],local=r["local"],removed=r["removed"],
            direct=direct,retried=bool(closed),preserved=bool(trace["tier_preserve"]),ok=r["ok"]))
    if len(wakes)!=data["visits"]:raise ValueError("wake count")
    good_delta=[r["delta"] for r in wakes if r["valid"]]
    def q(k):
        v=[r[k] for r in backups if r[k] is not None]
        return [median(v),pct(v,95)] if v else None
    result=dict(n=len(wakes),valid=len(good_delta),delta=[min(good_delta),median(good_delta),max(good_delta)] if good_delta else [],
        eligible=sum(v["eligible"] for v in wakes),reads=sum(v["loaded"] for v in wakes),writes=len(backups),
        bytes=sum(v["bytes"] for v in backups),early=sum(v["early"] for v in backups),started=sum(v["started"] for v in backups),
        backpressure=sum(v["backpressure"] for v in backups),frozen=sum(v["snapshot"] is not None for v in backups),
        gap=q("gap"),copy=q("snapshot"),put=q("put"),paths=dict(Counter(v["path"] for v in wakes)),
        retried=sum(v["retried"] for v in wakes),direct=sum(v["direct"] for v in wakes),removed=sum(v["removed"] for v in wakes),
        protected=sum(v["preserved"] for v in wakes))
    result.update(probed=len(probes),local_probed=sum(v["local"]>0 for v in probes),
        ppd=sum(v["admitted"] for v in probes),closed=len(probes)-sum(v["admitted"] for v in probes),
        suffix_min=min((v["delta"] for v in probes),default=None),
        suffix_limits=sorted(set(v["limit"] for v in probes)))
    return dict(summary=result,wakes=wakes,backups=backups,probes=probes)

def ordinary(r,g):
    plans=g["wake_plan"]
    if not plans:
        if r["path"]=="ppd" or g["probe_closed"]:raise ValueError(("missing ordinary plan",r["tid"]))
        return
    p=plans[-1]
    n,local,delta,limit=(p[k] for k in ("n","local","delta","limit"))
    closed=[e["computed"] for e in g["probe_closed"]]
    admitted=r["path"]=="ppd"
    if (n!=r["tokens"] or not 0<=local<n or delta!=n-local or not 0<=limit<=3072 or
            (admitted and (p["route"]!="local" or not local or delta>limit or 4*local<3*n or closed or g["P_in"])) or
            (not admitted and (r["path"]!="first" or p["route"]!="first" or closed!=[0] or not g["P_in"]))):
        raise ValueError(("invalid ordinary fallback",r["tid"]))
    return dict(tid=r["tid"],n=n,local=local,delta=delta,limit=limit,admitted=admitted,ok=r["ok"])

def paired(d,label,data):
    from audit import records
    ref=root/"hfinal"/"long_B1"
    tag=d/label
    if d.name not in ("hfinal","hclean","hbalance","hbal64","mtp") or label not in ("long_B3","long_B4","long_B5"):
        return []
    source=records(ref.with_suffix(".jsonl"))
    target=records(tag.with_suffix(".jsonl"))
    observed=load(tag.with_suffix(".tier.json"))["rows"]
    base={(r["sid"],r["turn"]):r for r in load(ref.with_suffix(".tier.json"))["rows"]}
    chosen={r["tid"]:r for r in data["probes"] if r["admitted"]}
    comparisons=[]
    for r in observed:
        if r["tid"] not in chosen:continue
        k=r["sid"],r["turn"]
        x,y=source[k],target[k]
        other=base[k]
        if (other["path"]!="first" or other["phase"]!="ordinary" or r["phase"]!="ordinary" or r["path"]!="ppd"
            or x["prompt_hash"]!=y["prompt_hash"] or x["event"]!=y["event"] or r["tokens"]!=other["tokens"]
            or x["history_from"]!="reference" or y["history_from"]!="reference"
            or x["ttft_s"]!=other["ttft"] or y["ttft_s"]!=r["ttft"]):
            raise ValueError(("unmatched PPD",k))
        comparisons.append(dict(sid=k[0],turn=k[1],tid=r["tid"],hash=x["prompt_hash"],n=r["tokens"],delta=chosen[r["tid"]]["delta"],
            first=other["ttft"],ppd=r["ttft"],tpot=r["tpot"],original=other["ok"],now=r["ok"],faster=r["ttft"]<other["ttft"]))
    if len(comparisons)!=len(chosen):raise ValueError("missing PPD pair")
    return comparisons

def pair_rows(lines,reports):
    lines+=["","## 固定历史中实际留在 D 的普通请求","","按会话、轮次、提示哈希和 token 数，与 hfinal B1 对齐。首字和新增量按该子集取中位数。前序缓存状态与实时排队可能不同，这里只描述观测结果。没有本地执行记录的组不计算快慢。","",
        "|负载|配对|实际新增 token|B1 首字秒|本地首字秒|本地更快|B1 达标|本地达标|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,(p,_) in reports.items():
        pairs=load(p)["paired_ordinary"]
        if not pairs:continue
        nums=lambda key:sum(v[key] for v in pairs)
        mid=lambda key:number(median(v[key] for v in pairs),3)
        lines.append(row(link(p,k),len(pairs),median(v["delta"] for v in pairs),
            mid("first"),mid("ppd"),nums("faster"),nums("original"),nums("now")))

def row(*values):
    return "|"+"|".join(map(str,values))+"|"

def main():
    reports={}
    for d in sorted(root.iterdir()):
        if not (d/"first_idle.json").exists():continue
        files=[p for p in sorted(d.glob("long_*.tier.json")) if p.with_name(p.name.removesuffix(".tier.json")+".done").is_file()]
        if not files:continue
        g,r=index(events(d))
        for p in files:
            key=p.name.removesuffix(".tier.json")
            data=assess(d,key,g,r)
            data['paired_ordinary']=paired(d,key,data)
            out=d/f"{key}.wake.json"
            out.write_text(json.dumps(data,indent=1,allow_nan=False),encoding="utf8")
            reports[d.name+"/"+key]=out,data["summary"]
    lines=["# 长轨迹唤醒与归档复核","","只统计完成并通过整组校验的首字交接回放。以保存时的实际物理边界为起点，先剔除前缀摘要不匹配和无快照的请求，再计算唤醒新增 token。D 侧新增上限为 1,024。命中 HBM 或成本判断也可能免去读回。仅统计真实的 store_get。零读回组只能衡量回退与归档开销。","",
        "|服务与负载|唤醒|有效前缀|增量最小 / 中位 / 最大|增量合格|读回|先探测再回 P|直接走 P|定向驱逐页数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,(p,v) in reports.items():
        lines.append(row(link(p,k),v["n"],v["valid"]," / ".join(f"{x:g}" for x in v["delta"]) or "—",v["eligible"],v["reads"],v["retried"],v["direct"],v["removed"]))
    lines+=["","## 普通续轮的实际后缀","","这里只统计实际发到 D 的普通探测，不含保存与唤醒轮。入口处的估算只决定是否探测。实际后缀使用 D 端调度时的命中 token 数重算。回 P 前须有唯一的零计算关闭记录。","",
        "|服务与负载|探测|本地命中|最短实际后缀|出现过的 token 预算|留在 D|零计算回 P|",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k,(p,v) in reports.items():
        if not v["probed"]:continue
        lines.append(row(link(p,k),v["probed"],v["local_probed"],v["suffix_min"]," / ".join(map(str,v["suffix_limits"])),v["ppd"],v["closed"]))
    pair_rows(lines,reports)
    lines+=["","## 首两片段间隔与后台归档","","第二片段按网关发出时间判断。D 启动指第一次接续批次的主机提交开始。两项均与同一请求的 Store 写完事件比较。所有延迟为毫秒，中位数 / P95。独立副本计入复制开销。遇到缓冲预算或剩余显存限制时，请求等待原页保存结束。表内分别统计复制成功和退回等待的次数。未启用该策略的旧版两项均为零。","",
        "|服务与负载|保存|GiB|独立副本|退回等待|写完前启动 D|写完前已发第二片段|快照复制|Store 写入|首两片段间隔|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,(p,v) in reports.items():
        if not v["writes"]:continue
        fmt=lambda a:" / ".join(number(x) for x in a) if a else "—"
        lines.append(row(link(p,k),v["writes"],number(v["bytes"]/2**30),v["frozen"],v["backpressure"],v["started"],v["early"],fmt(v["copy"]),fmt(v["put"]),fmt(v["gap"])))
    (root/"WAKE.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("wake audits",len(reports))

if __name__=="__main__":main()
