import json
from report import root,load,rel,number,link
from trace_parts import index,events
from audit import records,pct

def line(*args):
    return "|"+"|".join(map(str,args))+"|"

def clipped(rows,name,k=50):
    return pct([r[name] for r in rows if r.get(name) is not None],k)

def combine(folder,source,ref):
    path=folder/(source+".jsonl")
    base=folder/(ref+".jsonl")
    original=records(base)
    current=records(path)
    if current.keys()!=original.keys():raise ValueError("unmatched keys")
    refdata={(r["sid"],r["turn"]):r for r in load(base.with_suffix(".tier.json"))["rows"]}
    results=[]
    g,_=index(events(folder))
    observed=load(path.with_suffix(".tier.json"))["rows"]
    sources={(r["sid"],r["turn"]):r["tid"] for r in observed if r["saved"]}
    for r in observed:
        if r["phase"]!="wake":continue
        k=(r["sid"],r["turn"])
        a=refdata[k]
        x,y=original[k],current[k]
        if x["prompt_hash"]!=y["prompt_hash"] or x["event"]!=y["event"] or x["visit"]!=y["visit"] or a["tokens"]!=r["tokens"]:raise ValueError("unmatched wake")
        flow=g[r["tid"]]
        if flow["store_failed"] or flow["tier_gc_absent"]:raise ValueError("incomplete lifecycle")
        if r["blocked"] and (flow["tier_miss"][0]["reason"]!="different prefix" or r["loaded"]):raise ValueError("stale reuse")
        item=flow["store_get"][0] if r["loaded"] else None
        reason="changed" if r["blocked"] else "restore" if r["loaded"] else "held_first" if r["hot"] and r["path"]=="first" else "local" if r["hot"] else "cost_skip" if r["cost_skip"] else r["path"]
        if item and (item["n"]!=r["external"] or item["bytes"]!=r["archive_out"]):raise ValueError("bytes mismatch")
        if item and bool(item.get("verified")):raise ValueError("timed request includes full verification")
        decision=r["decision"] or {}
        ms=item["seconds"]*1000 if item else None
        hit=flow["P_hit"][-1]["local"] if flow["P_hit"] else None
        origin=sources.get((k[0],y["visit"]["seed"]))
        kept=[v["boundary"]for v in g[origin]["keep"]if v["role"]=="P"] if origin else []
        last=kept[-1] if kept else None
        results.append(dict(p_saved=last,d_saved=decision.get("n"),sid=k[0],turn=k[1],tid=r["tid"],tokens=r["tokens"],reason=reason,sleep=y["visit"]["seconds"],
            prev=a["ttft"],ttft=r["ttft"],delta=r["ttft"]-a["ttft"],tpot=r["tpot"],d_tail=r["tail"],
            prompt_hash=x["prompt_hash"],old_tail=a["tail"],extra=r["tail"]-a["tail"],prev_ok=a["ok"],ok=r["ok"],
            saved_ms=ms,backend_ms=1000*item["timing"]["storage"] if item else None,d_batches_ms=sum(e["gpu_ms"] for e in flow["D_rank_batch"]),
            claimed_warm=decision.get("predicted_warm"),p_local=hit,amount=r["archive_out"],same_reply=x["reply_hash"]==y["reply_hash"],
            predict=decision.get("prediction",decision.get("restore")),allowed=decision.get("restore"),limit=decision.get("limit"),suffix=decision.get("delta"),read=decision.get("read_ms"),selector=decision.get("load_ms"),pd=decision.get("direct_ms")))
    if len(results)!=sum(bool(q.get("visit") and q["visit"]["phase"]=="wake")for q in original.values()):raise ValueError("wake count")
    return results

def controlled(lines):
    from suffix_cost import group
    data=[]
    for f in sorted(root.glob("*/suffix_cost*/audited.json")):
        x=group(load(f))
        for (c,rep,tail,rank),obs in sorted(x.items()):
            w,a,s=[obs[v] for v in ("warm","cold","store")]
            data.append(dict(source=rel(f),deployment=f.parents[1].name,c=c,rep=rep,delta=tail,rank=rank,warm=w["ttft_ms"],
                cold=a["ttft_ms"],store=s["ttft_ms"],p_delta=w["usage"]["prompt_tokens"]-w["p_local"],kv=s["external"],
                warm_tail=w["tail"],store_tail=s["tail"],fetch=s["load_ms"],tokens=w["usage"]["prompt_tokens"],
                d_ms=s["d_batches_ms"],equal=w["ids"]==a["ids"]==s["ids"],wins=s["ttft_ms"]<w["ttft_ms"],
                cold_wins=s["ttft_ms"]<a["ttft_ms"],cold_gate=a["gate"]))
    if data:
        lines+=["","## 在相同提示上改变后缀长度","","每次使用新会话，分别测量 P 端已有复用、两端都冷、D 从打包快照恢复。首轮约 3 万 token。P 热和恢复组先写入相同前缀，在 D 上先移除目标快照对应的块。恢复组写入使用打包格式，读回强制走 Store。冷组使用独立缓存盐。检查 P 的真实命中、D 的加载范围、金丝雀与回收，分开列出 P 冷启动准入等待。两轮反向执行，时间为中位数，单位毫秒。","","|来源|并发|追加重复词次数|配对数|P 热|P 冷|冷组准入|Store 首字|其中取回|D 续算 token|快于 P 热|快于 P 冷|三路 token 一致|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for file,c,delta in sorted({(r["source"],r["c"],r["delta"]) for r in data}):
            z=[r for r in data if (r["source"],r["c"],r["delta"])==(file,c,delta)]
            if len(z)!=c*2:raise ValueError("missing repetition")
            lines.append(line(link(root/file,z[0]["deployment"]),c,delta,len(z),*(number(clipped(z,k),1)for k in ("warm","cold","cold_gate","store","fetch","store_tail")),
                *(sum(r[k]for r in z)for k in ("wins","cold_wins","equal"))))
    return data

def main():
    rows={}
    lines=["# 恢复后还要算多少","","同一轮工具返回后，D 可以取回离开时的快照再算新增内容，也可以让 P 处理新增内容，再取回到最近的交接边界。两者的 D 侧计算量通常不同。下表将每条唤醒与同一部署的 B1 同轮配对，仅比较输入摘要、提示长度和等待计划相同的请求。两个回放中的实时排队可能不同。","","|路径|唤醒动作|样本|较快|达标|B1 首字 秒|本组首字 秒|逐对差 P50 秒|D 尾部 token|多算 token|取回 毫秒|后端 毫秒|D 批次 毫秒|","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names={"changed":"历史变化，拒绝旧页","restore":"实际恢复","local":"本地保留","cost_skip":"恢复未放行，回 P","held_first":"HBM 保留，回 P","first":"P 出首字","pd":"常规分池","ppd":"本地旁路"}
    for folder,source in [(root/name,f"long_B{k}") for name in ("hcore","hfinal") for k in range(2,6)]:
        p=folder/(source+".tier.json")
        if not p.exists() or not (folder/(source+".done")).is_file():continue
        s=combine(folder,source,"long_B1")
        label=folder.name+"/"+source
        rows[label]=s
        for reason in sorted({r["reason"] for r in s}):
            z=[r for r in s if r["reason"]==reason]
            lines.append(line(link(p,label),names.get(reason,reason),len(z),sum(r["delta"]<0 for r in z),sum(r["ok"] for r in z),
                *(number(clipped(z,k),3) for k in ("prev","ttft","delta")),*(number(clipped(z,k),1)for k in ("d_tail","extra","saved_ms","backend_ms","d_batches_ms"))))
    lines+=["","差值按本组减 B1 逐条计算，负值表示更快。各列使用各自中位数，先求中位数再作差可能产生不同结果。取回包含解包或搬运。后端为存储取数或命中提前预取时的主机复制。D 批次是该请求所在批次的设备事件时长，无法独占归因给单个请求。"]
    if "hfinal/long_B5" in rows:
        a=rows["hfinal/long_B5"]
        choices=[v for v in a if v["predict"] is not None]
        if choices:
            lines+=["","## B5 的代价判断","","只列 hfinal B5 记录了代价事件的请求。先取模型原始建议，再查真实预算、准入与读回。预测耗时未计完整前端和交接开销。没有实际读回时，模型选择和硬上限同时生效，无法从这些样本测出恢复收益。","","|模型建议|次数|超出上限|允许恢复|实际恢复|预测 P 热|可查实际 P 命中|实际 P 有命中|模型回 P 毫秒|模型恢复 毫秒|首字 秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for flag in (True,False):
                z=[r for r in choices if r["predict"]==flag]
                if not z:continue
                lines.append(line("恢复" if flag else "回 P",len(z),sum(r["suffix"]>r["limit"] for r in z),sum(bool(r["allowed"]) for r in z),sum(bool(r["amount"]) for r in z),sum(bool(r["claimed_warm"]) for r in z),
                    sum(r["p_local"] is not None for r in z),sum(bool(r["p_local"]) for r in z),number(clipped(z,"pd")),number(clipped(z,"selector")),number(clipped(z,"ttft"),3)))
            lines+=["","## P 端预测和真实命中的差异","","以同一保存请求的 P 端 keep 事件和 D 端快照配对。P 以 528 token 记录检查点，D 的快照粒度是 1,056。P 在保存时的边界只作为估计，唤醒时是否命中以当次 P_hit 为准。以下是固定组运行中的原始记录。","",
                "|P 边界减 D 边界|唤醒|原预测为热|P 实际命中覆盖该边界|模型建议恢复|",
                "|---|---:|---:|---:|---:|"]
            groups={}
            for r in choices:
                difference=r["p_saved"]-r["d_saved"] if r["p_saved"] is not None else "未知"
                groups.setdefault(difference,[]).append(r)
            for delta,z in sorted(groups.items(),key=lambda x:str(x[0])):
                lines.append(line(delta,len(z),sum(bool(r["claimed_warm"]) for r in z),
                    sum(r["p_local"] is not None and r["p_saved"] is not None and r["p_local"]>=r["p_saved"] for r in z),sum(r["predict"] for r in z)))
            lines+=["","这批大增量请求进入 D 端代价检查时，网关已经决定由 P 发首字。表中模型建议只用于复盘。实际恢复次数见上表。"]
    for p in sorted(root.glob("*/frontiers.audit.json")):
        from frontier_probe import assess
        proof=assess(p.parent)
        if proof!=load(p) or load(p.parent/"manifest.json")["env"].get("BW_FRONTIER_COST")!="1":raise ValueError("frontier source")
        lines+=["","## 变更后的跨粒度核验","","另起服务启用独立代价估算。两次保存后分别追加长后缀，均保持 1,024 token 的恢复上限。表内是新服务的决策输入，不能替代固定组的数据。","",
            "|部署|P 检查点|D 快照|P 当轮实际命中|P 估计补算|D 估计补算|回收字节|",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for x in proof:
            lines.append(line(link(p,p.parent.name),x["p_boundary"],x["d_boundary"],x["actual"],x["p_work"],x["d_work"],x["released"]))
    observations=controlled(lines)
    (root/"RESTORE.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"restore.json").write_text(json.dumps(dict(replays=rows,controlled=observations),indent=1,allow_nan=False),encoding="utf8")
    print("wake-ups",sum(map(len,rows.values())),"controlled triples",len(observations))

if __name__=="__main__":main()
