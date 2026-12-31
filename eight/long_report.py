import json
from pathlib import Path
from collections import Counter
from audit import pct,records,good,replay
from report import root,rel,link,load,number

def categorise(r):
    if not r["event"]["turn"]:return "initial"
    if r["event"]["prefix_break"]:return "change"
    return "limit" if r["compact"] else "follow"

def cells(line):
    return "|"+"|".join(str(v) for v in line)+"|"

def priority_records(p,data,parts,ev):
    relevant={r["tid"]:categorise(data[k]) for k,r in parts.items()}
    batches=[]
    yielding=[]
    admitted={}
    for r in ev:
        key=r["tid"]
        if r["kind"]=="P_batch":
            if not set(key)&relevant.keys():continue
            if not set(key)<=relevant.keys():raise ValueError(("foreign batch",p))
            batches.append(r)
        elif r["kind"]=="P_alloc" and key in relevant:admitted.setdefault(key,r["stamp"])
        elif r["kind"]=="P_yield" and key in relevant:yielding.append(r)
    if not batches:return
    mixed=[r for r in batches if any(relevant[t]!="follow" for t in r["tid"])]
    waits=[]
    for k,r in parts.items():
        tid=r["tid"]
        if relevant[tid]!="follow" or tid not in admitted:continue
        hi=admitted[tid]
        lo=hi-r["p_queue"]
        cold=[b["step"] for b in mixed if lo<b["scheduled"]<=hi]
        waits.append(dict(tid=tid,queued=r["p_queue"],during=cold))
    if not waits:return
    actors={r["tid"]:r for r in parts.values()}
    for z in yielding:
        if not ((z["consecutive"] in (1,2) or z["consecutive"]==3 and 0<z.get("remaining",0)<=528)
                and z["ahead"] in relevant and actors[z["ahead"]]["growing"] and
                not actors[z["tid"]]["growing"] and 0<z["used"]<z["prompt"]):
            raise ValueError(("bad interleave",z))
    if yielding and not all(r.get("interleave",False) for r in data.values()):raise ValueError("unrequested yield")
    slow=[r for r in waits if r["queued"]>.1]
    cold=[r for r in data.values() if categorise(r)!="follow"]
    return dict(batches=len(batches),mixed=len(mixed),gpu_s=sum(r["gpu_ms"] for r in batches)/1000,
        cold_gpu_s=sum(r["gpu_ms"] for r in mixed)/1000,follow=len(waits),slow=len(slow),
        overlaps=sum(bool(r["during"]) for r in slow),peak=max(r["queued"] for r in waits),events=len(yielding),
        yielding=len(set(r["tid"] for r in yielding)),p95=pct([r["queued"] for r in waits],95),
        cold95=pct([x["ttft_s"] for x in cold],95),waits=waits)

def priority(lines,runs):
    from trace_parts import events
    records={}
    for folder in sorted({p.parent for p in runs}):
        if not (folder/"runtime.json").is_file() or not (folder/"router.log").is_file():continue
        ev=[r for r in events(folder) if r["kind"] in ("P_batch","P_alloc","P_yield")]
        for p,(stat,data,parts) in runs.items():
            if p.parent!=folder or not parts:continue
            r=priority_records(p,data,parts,ev)
            if r:records[rel(p)[:-6]]=r
    if not records:return
    lines+=["","## 长请求分块与续轮排队","","仅统计真正进入 P 的续轮。从进入 P 到首次分配计算资源的时间超过 100 毫秒记为排队。期间若调度了至少一个含首轮或历史变更的批次，记为同时调度。设备耗时以批次去重，混合批也计入含冷请求的时间。两者同时出现不能单独证明因果。让行只在已运行的冷请求下一分块之前发生，最多连续两步。最后一列检查冷请求是否被拖慢。","","|路径|续轮|排队|同时调度冷批|P 排队 P95 秒|P 最长等待 秒|全部 P 批次 秒|含冷请求 秒|让行步次|涉及请求|冷首字 P95 秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,v in records.items():
        lines.append(cells([link(root/(name+".parts.json"),name),v["follow"],v["slow"],v["overlaps"],number(v["p95"],3),
            number(v["peak"],3),number(v["gpu_s"]),number(v["cold_gpu_s"]),v["events"],v["yielding"],number(v["cold95"],3)]))
    probes=[]
    for f in sorted(root.glob("*/priority_*/audited.json")):
        for _,cold,warm in load(f):
            probes.append(cells([link(f,rel(f.parent)),cold["rep"]+1,cold["mode"],len(cold["yielding"]),number(warm["queue"],3),number(warm["ttft_ms"]/1000,3),number(cold["ttft_ms"]/1000,3)]))
    if probes:
        lines+=["","## 独立排队对照","","先热身一个会话，再启动另一条长前缀请求，在首次分配约 200 毫秒后追加原会话。两次交换顺序。检查两条回答各自包含对应配置值。","","|组|轮|模式|让行次数|续轮排队 秒|续轮首字 秒|冷首字 秒|","|---|---:|---|---:|---:|---:|---:|"]+probes
    (root/"prefill_wait.json").write_text(json.dumps(records,indent=1,allow_nan=False),encoding="utf8")

def small_replays(lines):
    from live_probe import check
    for label,kind in (("cold_repeat","B2"),("smoke_live",None),("smoke_live_B1","B1")):
        rows=[]
        for path in sorted(root.glob(f"*/{label}.audit.json")):
            d=path.parent
            test=kind or {"ep8live":"ep8","duallive":"dual"}.get(d.name,"B5")
            audit=check(d,test)
            if audit!=load(path):raise ValueError(("stale live probe",d))
            hist=load(d/(label+".history.json"))["audit"]
            if kind=="B2":
                for role,k in (("固定组首轮","initial_tpot"),("补测首轮","repeat_tpot")):
                    times=audit[k]
                    rows.append(cells([link(path,d.name),role,len(times),number(min(times)),number(max(times)),sum(t>=50 for t in times)]))
            else:rows.append(cells([link(path,d.name),test,audit["n"],hist["verified_waits"],hist["writes"],hist["full_prior"],audit.get("retired","—")]))
        if not rows:continue
        if kind=="B2":
            lines+=["","## B2 首轮尖峰复测","","单独重复 8 会话的前两轮。仅首轮使用相同输入，第二轮写回当次输出。复测换用独立缓存盐，在 B3 之后使用同一进程。固定组 282 条的原始数值保留。","","|服务|测量|请求|TPOT 最低毫秒|TPOT 最高毫秒|TPOT ≥ 50 毫秒|","|---|---|---:|---:|---:|---:|"]+rows
        else:
            lines+=["","## 自由回写小样本","","每组 2 个会话，每个会话先跑 3 轮。逐轮重算历史摘要与工具等待。分层组还核对保存与回收对象及字节。","","|服务|配置|请求|核验等待|回写|完整保留|回收字节|","|---|---|---:|---:|---:|---:|---:|"]+rows

def pauses(rows):
    import math
    valid=[]
    for r in rows.values():
        a,b=r.get("first_gap_ms"),r.get("peak_gap_ms")
        if "peak_gap_window" in r:
            span=r["peak_gap_window"]
            if span is None:
                if a is not None or b is not None or r["visible_chunks"]!=1:raise ValueError("missing gap interval")
            elif not (len(span)==2 and r["visible_chunks"]>=2 and r["start"]+r["ttft_s"]-1e-6<=span[0]<=span[1]<=r["stop"]
                and b is not None and math.isclose(1000*(span[1]-span[0]),b,abs_tol=1e-6)):
                raise ValueError("invalid gap interval")
        if a is None and b is None:continue
        if (a is None or b is None or not math.isfinite(a) or not math.isfinite(b)
                or not 0<=a<=b<=1000*r["total_s"]+.001):raise ValueError("visible chunk timing")
        valid.append(r)
    delayed=[r for r in valid if r["peak_gap_ms"]>500]
    return dict(n=len(rows),measured=len(valid),first95=pct([r["first_gap_ms"] for r in valid],95),
        peak99=pct([r["peak_gap_ms"] for r in valid],99),over500=len(delayed),passed=sum(map(good,valid)),
        over500_passed=sum(map(good,delayed)),over1000=sum(r["peak_gap_ms"]>1000 for r in valid))

def pause_table(lines,runs):
    out={}
    lines+=["","## 首字之后的停顿","","客户端记录每个非空文本片段的到达时刻。先取每条回复中相邻片段的最大间隔，再统计这些最大值的 P99。一次传输可能含多枚 token。半秒和一秒是补充观察阈值，不改变原来的 SLO。末列只看首字和 TPOT 同时达标且可测间隔的请求。","","|负载|可测 / 全部|首两片段 P95 毫秒|最长间隔 P99 毫秒|超过半秒|超过一秒|达标中超过半秒|","|---|---:|---:|---:|---:|---:|---:|"]
    for p,(info,rows,_) in runs.items():
        a=pauses(rows)
        if a["first95"]!=info["first_gap95_ms"] or a["peak99"]!=info["peak_gap99_ms"]:raise ValueError("gap metrics mismatch")
        out[rel(p)]=a
        lines.append(cells([link(p,rel(p)[:-6]),f'{a["measured"]}/{a["n"]}',number(a["first95"]),number(a["peak99"]),
            a["over500"],a["over1000"],f'{a["over500_passed"]}/{a["passed"]}' if a["passed"] else "—"]))
    (root/"pauses.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n",encoding="utf8")
    lines+=["","[逐组停顿统计](pauses.json)"]

def live_table(lines,runs):
    cohort={p:v for p,v in runs.items() if p.stem.startswith("long_live")}
    if not cohort:return
    fixed,base,_=runs[root/"hfinal"/"long_B1.jsonl"]
    stages={"hfinal":"B5","ep8live":"EP8","duallive":"双 TP4"}
    seen={r["salt"] for p,(_,rows,_) in runs.items() if p not in cohort for r in rows.values()}
    reviewed={}
    for p,(info,rows,_) in sorted(cohort.items()):
        audit=load(p.with_suffix(".history.json"))["audit"]
        if (set(rows)!=set(base) or len(base)!=282 or info["sessions"]!=8 or info["settings"]!=fixed["settings"]
                or info["histories"]!={"live":282} or info["salt_count"]!=1 or audit["verified_waits"]!=274
                or audit["writes"]!=274 or audit["history"]!="live"):
            raise ValueError(("mismatched free writeback",p))
        salt=next(iter(rows.values()))["salt"]
        if not salt or salt in seen or any(r["salt"]!=salt for r in rows.values()):raise ValueError("cache salt collision")
        seen.add(salt)
        matched=0
        for k,x in rows.items():
            b=base[k]
            if x["event"]!=b["event"] or x["salt"]==b["salt"]:raise ValueError("changed event or reused salt")
            same=x["prompt_hash"]==b["prompt_hash"]
            if k[1]==0 and not same:raise ValueError("initial prompt changed")
            matched+=int(same)
        reviewed[rel(p)]=dict(name=p.stem.removeprefix("long_live_") if p.stem!="long_live" else stages.get(p.parent.name,p.parent.name),
            same=matched,all=info["n"],ok=info["ok"],long=info["long50k"],max=info["max_input"],retained=audit["full_prior"],
            writes=audit["writes"],output=info["tokens"],good_tps=info["good_tps"],follow95=info["follow95"],tpot99=info["tpot99"],
            wall=info["wall"],prompt_tokens=audit["prompt_tokens"])
    proof=root/"live.json"
    proof.write_text(json.dumps(reviewed,indent=1,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    lines+=["","## 当次真实回复写入下一轮","","8 个会话，282 次流式生成，274 次实际等待与历史更新。各配置都使用相同的首轮输入、事件和生成预算。每个部署从自身回复构造下一轮。表中统计与固定历史 B1 提示一致的请求数，包含 8 条首轮。后续输入允许分叉，不能按相同提示解释系统间的时延差。", "",
        "|部署|同提示|完整保留|达到 50K|最长输入|输出 token|达标|达标 token/s|连续首字 P95 秒|TPOT P99 毫秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for path,x in reviewed.items():
        lines.append(cells([link(root/path,x["name"]),x["same"],x["retained"],x["long"],x["max"],x["output"],
            f'{x["ok"]}/{x["all"]}',number(x["good_tps"]),number(x["follow95"],3),number(x["tpot99"])]))
    lines+=["","[自由回写逐组统计](live.json)"]

def main():
    lines=["# 海光八卡长轨迹复核","","固定输入对照重放 8 个代码会话。固定轨迹使用同一批参考回复写入后续输入。在每一轮实际流式生成新回复，另外保留本次输出。自由回写使用当次回复构建下一轮。会话中工具等待按轨迹时长实际执行，吞吐分母包括等待。历史更新包含上下文裁剪和显式改写。完整保留要求前次提示、回复和工具标记组成的全部 token 都在下轮开头逐一匹配。早期记录没有跟踪完整保留数。合成轨迹用于负载实验，不含私有仓库和生产用户记录。","","|结果|回写|会话|记录|提示总 token|达到 50K|首轮|连续|显式重写|上限裁剪|核验历史更新 / 完整保留|与双 TP4 相同输入|与双 TP4 相同回复|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    runs={}
    base=root/"dual"/"long8.jsonl"
    for p in sorted(root.glob("*/long*.jsonl")):
        if not p.with_suffix(".done").exists():continue
        fixed=Path(str(p)+".generated").is_file()
        ref=Path(__file__).with_name("reference.jsonl") if fixed else None
        stat=replay(p,base if p!=base and fixed else None,ref)
        data=records(p)
        pinfo=p.with_suffix(".parts.json")
        parts={(z["key"],z["turn"]):z for z in load(pinfo)["records"]} if pinfo.is_file() else {}
        if parts and (parts.keys()!=data.keys() or len(parts)!=len(data)):raise ValueError(("incomplete joins",p))
        hist=p.with_suffix(".history.json")
        history=load(hist)["audit"] if hist.is_file() else None
        if history and history["verified"]!=len(data):raise ValueError(("missing writeback checks",p))
        pair=stat.get("vs_base",{})
        c=Counter(categorise(r) for r in data.values())
        lines.append(cells([link(p,rel(p)[:-6]),"固定" if fixed else "自由",stat["sessions"],len(data),f'{sum(r["usage"]["prompt_tokens"] for r in data.values()):,}',stat["long50k"],c["initial"],c["follow"],c["change"],c["limit"],
            link(hist,str(history["writes"])+" / "+str(history.get("full_prior","未计"))) if history else "—",pair.get("paired","—"),pair.get("reply_matches","—")]))
        runs[p]=stat,data,parts
    live_table(lines,runs)
    pause_table(lines,runs)
    lines+=["","## 轮次分布","","显式重写由轨迹事件触发。上限裁剪表示既有历史已放不下本轮预算，回放器退回较短前缀。两类都从连续前缀轮移出，全部仍计入整体 SLO。最后两类长度分组与轮次分组有交集。","","|结果|组别|达标|首字 P50 秒|首字 P95 秒|TPOT P99 毫秒|首两片段间隔 P95 毫秒|",
        "|---|---|---:|---:|---:|---:|---:|"]
    details=[]
    for p,(stat,data,parts) in runs.items():
        for kind,desc in [("all","全部"),("initial","首轮"),("follow","续轮"),("change","显式重写"),("limit","上限裁剪"),("long","50K 以上"),("longfollow","50K 以上续轮")]:
            def include(r):
                if kind in ("long","longfollow"):return r["usage"]["prompt_tokens"]>=50000 and (kind=="long" or categorise(r)=="follow")
                return kind=="all" or categorise(r)==kind
            keys=[k for k,x in data.items() if include(x)]
            rows=[data[k] for k in keys]
            if not rows:continue
            def q(k,f=95):return pct([v[k] for v in rows if v.get(k) is not None],f)
            lines.append(cells([link(p,rel(p)[:-6]),desc,f'{sum(good(r) for r in rows)}/{len(rows)}',number(q("ttft_s",50),3),number(q("ttft_s"),3),
                number(q("tpot_ms",99)),number(q("first_gap_ms"))]))
            if not parts or kind not in ("all","follow","longfollow","limit"):continue
            points=[parts[k] for k in keys]
            nr=sum(r["usage"]["prompt_tokens"] for r in rows)
            def frac(col):
                value=sum(x[col]-int(col=="d_tail" and x["path"]=="first") for x in points)
                return number(100*value/nr,1)+"%"
            def quant(name,unit=1):return number(pct([r[name]*unit for r in points if r.get(name)!=None],95),3)
            details.append(cells([link(p.with_suffix(".parts.json"),rel(p)[:-6]),desc,len(rows),sum(x["path"]=="ppd" for x in points),
                sum(x["path"]=="store" for x in points),frac("d_local"),frac("d_external"),frac("d_tail"),quant("gate_wait"),quant("p_queue"),
                quant("p_service"),quant("ipc",1000),quant("d_residual")]))
    lines+=["","## 缓存复用与耗时","","本地、外部和尾部的分母为该组提示 token 总数。外部含从 P 或共享存储取得的 KV。首 token 交接的生成词从提示尾部扣除，IPC 发生在首字送出后。IPC 时间对无搬运请求记零。D 剩余时间含存储恢复、调度、网络和尾部计算。全部时间列为单项 P95。","","|路径明细|组别|请求|旁路|存储恢复|D 本地|外部|D 尾部|入口等待 秒|P 排队 秒|P 服务 秒|IPC 毫秒|D 剩余 秒|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]+details
    tiers=[]
    for p in runs:
        f=p.with_suffix(".tier.json")
        if f.exists():tiers.append((p,f,load(f)))
    if tiers:
        lines+=["","## 相同长轨迹下的定向回收","","在送入请求时提供合成的工具等待预告。优先选择至少 20 秒的停顿，每个会话另选两次 2–5 秒的短停顿。写入与唤醒成对出现，不重叠。预告不会提供下一轮文本或命中结果。B4/B5 接收提前 2 秒的唤醒通知。B2/B3 在消费后延迟释放，B4/B5 立即申请释放。一次性快照只保留到下一次回访。数据按独立请求 ID 核对写入和读取字节、物理命中、恢复来源及逐对象回收。","","|明细|写入|其中含本地旧块|唤醒|保护|回收块|实际恢复|预取命中|重写失效|已回收快照|写入 GiB|恢复 GiB|决策恢复|决策重算|唤醒首字 P95 秒|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p,f,raw in tiers:
            s=raw["summary"]
            a=s["all"]
            lines.append(cells([link(f,rel(p)[:-6]),a["saved"],a["local_initial"],s["wake"]["n"],a["hot"],a["removed"],a["loaded"],a["prefetched"],a["blocked"],a["released"],number(a["archive_in"]/2**30),number(a["archive_out"]/2**30),a["cost_restore"],a["cost_skip"],number(s["wake"]["ttft95"],3)]))
    priority(lines,runs)
    small_replays(lines)
    (root/"LONG.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("long runs",len(runs),"with storage audit",len(tiers))

if __name__=="__main__":main()
