from statistics import median
import json
from audit import pct
from report import root,load,link,number
from trace_parts import index,events

def spans(rows,groups):
    out={}
    for r in rows:
        if r["path"] not in ("ppd","store"):continue
        for e in groups[r["tid"]]["D_rank_batch"]:
            if e["rank"]!=r["rank"] or r["tid"] not in e["tid"]:raise ValueError("wrong D rank")
            if e["counts"][e["tid"].index(r["tid"])]<2:continue
            start=e["host_start"]
            if not start<=e["host_stop"]<=e["stamp"] or e["gpu_ms"]<=0:raise ValueError("invalid batch timing")
            k=(e["rank"],start)
            v=dict(rank=e["rank"],start=start,finish=e["stamp"],gpu_ms=e["gpu_ms"],step=e["step"],batch=e["n"],
                tids=e["tid"])
            if k in out and v!=out[k]:raise ValueError("conflicting batch")
            out[k]=v
    return list(out.values())

def assess(p,g):
    dataset=load(p)
    rows=dataset["rows"]
    cfg=dataset["settings"]
    expected={(i,j) for i in range(cfg["n"]) for j in range(3)}
    if (len(rows)!=len(expected) or {(r["i"],r["turn"])for r in rows}!=expected or
        not all(r["ok"] and r["verified"] and r["tid"] and r["key"]==cfg["salt"]+"-"+str(r["i"]) for r in rows)):
        raise ValueError(("incomplete cycles",p))
    batches=spans(rows,g)
    timed=[]
    for r in rows:
        if r["turn"]!=1:continue
        ts=r["visible"]
        if not (len(ts)>=2 and sorted(ts)==ts and ts[0]==r["ttft_s"] and r["begin"]+ts[-1]<=r["end"]):
            raise ValueError("invalid output time")
        a,b=max(zip(ts,ts[1:]),key=lambda z:z[1]-z[0])
        gap=(b-a)*1000
        if abs(gap-r["peak_gap_ms"])>.001:raise ValueError("gap changed")
        a+=r["begin"]
        b+=r["begin"]
        candidates=[]
        for t in batches:
            if t["rank"]==r["rank"] or r["tid"] in t["tids"]:continue
            overlap=max(0,min(t["finish"],b)-max(t["start"],a))*1000
            if overlap>0:candidates.append(dict(**t,overlap_ms=overlap))
        other=max(candidates,key=lambda z:z["overlap_ms"],default=None)
        load_events=g[r["tid"]]["store_get"]
        if len(load_events)!=int(r["path"]=="store"):raise ValueError("unmatched load")
        timed.append(dict(i=r["i"],tid=r["tid"],rank=r["rank"],cold=r["cold"],route=r["path"],
             start=a,stop=b,peak_ms=gap,concurrent=other,load_ms=1000*load_events[0]["seconds"] if load_events else None,
             ttft=r["ttft_s"],tpot=r["tpot_ms"]))
    reads=[x for x in timed if x["route"]=="store"]
    late=[x for x in timed if x["tpot"]>=50]
    concurrent=[x for x in late if x["concurrent"] and x["concurrent"]["overlap_ms"]>.80*x["peak_ms"]]
    last=[r for r in rows if r["turn"]==2]
    return dict(dataset=p.parent.name,verified=len(rows),wakes=len(timed),late=len(late),concurrent=len(concurrent),
        read=len(reads),read_p50=median(v["load_ms"] for v in reads) if reads else None,
        hot=sum(x["route"]=="ppd" for x in timed),last=sum(r["path"]=="ppd" for r in last),
        resume95=pct([x["ttft"]for x in timed],95),tpot99=pct([x["tpot"]for x in timed],99),
        last95=pct([x["ttft_s"]for x in last],95),all_tpot99=pct([x["tpot_ms"]for x in rows],99),
        max_gap=max(x["peak_ms"] for x in timed),points=timed)

def comparisons(lines):
    from guard_probe import compare
    groups=[]
    for d in sorted(root.iterdir()):
        if not d.is_dir():continue
        for n in (2,8):
            file=d/f"ppd_compare_c{n}.json"
            if file.is_file():
                checks=compare(d,n)
                if checks!=load(file):raise ValueError(("stale PPD comparison",d,n))
                groups.append((file,n,checks))
    if not groups:return
    lines+=["","## 普通旁路的独立验证","","同一服务逐条核对输入摘要与提示 token 数。每个对照使用独立缓存盐。只改第三轮的普通旁路判断，第二轮的恢复策略保持原样。保护开启时，若已有 D 请求或探测，第三轮回到 P。空闲时仍按 D 端实际后缀复核，最多 1,024 token。窗口只看当次判断，后续到达仍会改变负载。","",
        "|会话 / 顺序|逐 token 相同 / 总计|第三轮旁路数|因忙跳过探测|第三轮首字中位秒|第三轮首字 P95 秒|第三轮 TPOT P99 毫秒|唤醒 TPOT P99 毫秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p,n,checks in groups:
        for q in checks:
            order="先保护" if "_b_" in q["guard"]["name"] else "先对照"
            fmt=lambda key,fn:" / ".join(f"{fn(q[t][key]):.3f}" for t in ("control","guard"))
            paired=lambda key:" / ".join(str(q[t][key]) for t in ("control","guard"))
            cols=[link(p,f"{n} · {order}"),f"{q['same']}/{q['pairs']}",paired("local"),q["guard"]["busy"],
                fmt("ttft",median),fmt("ttft",lambda a:pct(a,95)),fmt("third_tpot",lambda a:pct(a,99)),fmt("wake_tpot",lambda a:pct(a,99))]
            lines.append("|"+"|".join(map(str,cols))+"|")
    lines+=["","成对指标均为对照 / 保护。2 会话只核查短增量功能，8 会话改变运行顺序各复测一次。样本有限，P99 只描述本次尾部。若两组都没有普通旁路，不能据此判断旁路快慢。"]

def main():
    entries=[]
    for name in ("hfinal","hclean","hsimple","hpacked"):
        d=root/name
        trials=[x for x in sorted(d.glob("*_B*_c*/cycle.json")) if x.with_name("done").exists()]
        if not trials:continue
        g,_=index(events(d))
        for p in trials:
            if not p.parent.name.startswith(("cycle_","stack_","smoke_","guard_","control_")):continue
            info=assess(p,g)
            out=p.with_name("gaps.json")
            out.write_text(json.dumps(info,indent=1,allow_nan=False),encoding="utf8")
            entries.append((name,out,info))
    cells=lambda *args:"|"+"|".join(map(str,args))+"|"
    lines=["# 唤醒后解码停顿","","同一请求按客户端收到的相邻可见片段统计最长间隔。解码超时指按完整输出 token 计算的 TPOT ≥50 毫秒。仅在预填批次含多个输入 token、来自不同 D rank，且从提交到确认完成的时间窗覆盖该间隔 80% 以上时，计为同时发生。覆盖率只说明时间相关性。设备耗时单独来自该批 GPU 计时。","",
        "|运行|已核对请求|唤醒|本地|读回|读回中位毫秒|唤醒首字 P95 秒|唤醒 TPOT P99 毫秒|解码超时|其中跨卡同时发生|最长停顿毫秒|第三轮旁路|第三轮首字 P95 秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,p,x in entries:
        lines.append(cells(link(p,name+"/"+x["dataset"]),x["verified"],x["wakes"],x["hot"],x["read"],number(x["read_p50"]) if x["read"] else "—",
            number(x["resume95"],3),number(x["tpot99"]),x["late"],x["concurrent"],number(x["max_gap"]),x["last"],number(x["last95"],3)))
    lines+=["","## B5 首次 8 会话小测中解码超时的读回请求","","每行点击可查看片段开始和结束时间、其他卡的批次及相交区间。空白批次以横线标出。","",
        "|会话|D 卡|读回毫秒|TPOT 毫秒|最长停顿毫秒|同一时段其他 D 卡|批次 token|GPU 毫秒|时间窗重叠毫秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,p,x in entries:
        if name!="hfinal" or x["dataset"]!="smoke_B5_c8":continue
        for v in x["points"]:
            if v["route"]!="store" or v["tpot"]<50:continue
            t=v["concurrent"]
            fields=(t["rank"],t["batch"],number(t["gpu_ms"]),number(t["overlap_ms"])) if t else ("—",)*4
            lines.append(cells(link(p,str(v["i"])),v["rank"],number(v["load_ms"]),number(v["tpot"]),number(v["peak_ms"]),*fields))
    comparisons(lines)
    (root/"GAPS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("wake gaps",len(entries))

if __name__=="__main__":main()
