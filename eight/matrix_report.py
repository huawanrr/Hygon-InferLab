import json
from pathlib import Path
from report import load,rel,link,number,root
from audit import pct
from collections import Counter

def cycle_data():
    out={}
    for path in sorted(root.glob("*/*/cycle.json")):
        raw=load(path)
        meta=raw["settings"]
        n=meta["n"]
        rows=raw["rows"]
        if len(rows)!=n*3 or {(r["i"],r["turn"]) for r in rows}!={(i,t) for i in range(n) for t in range(3)}:raise ValueError(rel(path))
        signature=tuple(sorted((r["i"],r["turn"],r["cold"],r["usage"]["prompt_tokens"],r["input_hash"]) for r in rows))
        for r in rows:
            if r["stage"]!=meta["stage"] or r["usage"]["completion_tokens"]!=len(r["ids"]) or r["ttft_s"]<0:raise ValueError(rel(path))
        indices={(r["i"],r["turn"]):r for r in rows}
        for i in range(n):
            a,b=indices[i,0],indices[i,1]
            gap=b["begin"]-a["end"]
            expected=meta["cold" if b["cold"] else "hot"]
            if not expected-.01<=gap:raise ValueError(("short sleep",rel(path),gap,expected))
        m=raw["metrics"]
        for key,sub in (("all",rows),("save",[r for r in rows if r["turn"]==0]),("resume",[r for r in rows if r["turn"]==1]),("next",[r for r in rows if r["turn"]==2])):
            data=m[key]
            if len(sub)!=data["n"] or data["ttft95"]!=pct([r["ttft_s"] for r in sub],95) or data["tpot99"]!=pct([r["tpot_ms"] for r in sub],99):
                raise ValueError((key,rel(path)))
            if data["verified"]!=sum(r["verified"] for r in sub) or data["ok"]!=sum(r["ttft_s"]<2 and r["tpot_ms"]<50 for r in sub):
                raise ValueError((key,rel(path)))
        out[path]=dict(n=n,stage=meta["stage"],signature=signature,rows=rows,m=m,passed=(path.parent/"done").exists())
    return out

def compactions():
    lines=[]
    reference=None
    for p in sorted(root.glob("*/compact_*_c64/compact.json")):
        if not (p.parent/"done").is_file():continue
        result=load(p)
        cfg=result["settings"]
        changed=set(cfg["changed"])
        rows={(r["i"],r["turn"]):r for r in result["rows"]}
        if len(changed)!=16 or len(result["rows"])!=192 or set(rows)!={(i,t) for i in range(64) for t in range(3)}:
            raise ValueError(("compaction coverage",p))
        sig=[(k,r["input_hash"],r["usage"]["prompt_tokens"],r["cold"],k[0] in changed) for k,r in sorted(rows.items())]
        if reference is None:reference=sig
        if sig!=reference:raise ValueError(("compaction pair",p))
        for r in rows.values():
            if not r["verified"] or not r["ok"] or r["stage"]!=cfg["stage"]:raise ValueError(("invalid compaction trace",p))
        changed_lag=[]
        delayed=[]
        restored=0
        for i in range(64):
            a,b,c=[rows[i,t] for t in range(3)]
            g=b["events"]
            gc,=g["tier_gc"]
            obj,=a["events"]["store_put"]
            if gc["remaining"] or gc["origin"]!=a["tid"] or gc["bytes"]!=obj["bytes"] or gc["count"]!=obj["objects"]:
                raise ValueError(("incorrect retirement",p,i))
            if b["begin"]-a["end"]+.01<(21 if b["cold"] else 2):raise ValueError(("short wait",p,i))
            if bool(g.get("tier_miss"))!=(i in changed):raise ValueError(("miss classification",p,i))
            lag=max(gc["stamp"]-b["end"],0.)
            delayed.append(lag)
            if i in changed:
                old=f"X-HGU-{1501+i}"
                new=f"X-HGU-{9501+i}"
                if b["restored"] or b["prefetch"] or any(old in v["text"] or new not in v["text"] for v in (b,c)):
                    raise ValueError(("stale response",p,i))
                changed_lag.append(lag)
            restored+=int(bool(b["restored"]))
        good=[r for r in rows.values() if r["ttft_s"]<2 and r["tpot_ms"]<50]
        wall=max(r["end"] for r in rows.values())-min(r["begin"] for r in rows.values())
        wakes=[rows[i,1] for i in range(64)]
        cells=[link(p,rel(p.parent)),f"{len(good)}/192",number(sum(len(r["ids"]) for r in good)/wall),
            number(pct([r["ttft_s"] for r in wakes],95),3),number(pct([r["tpot_ms"] for r in rows.values()],99)),
            restored,sum(r["protected"] for r in wakes),sum(r["prefetch"] for r in wakes),
            f"{sum(x<=1 for x in changed_lag)}/16",f"{sum(x<=1 for x in delayed)}/64",number(pct(delayed,95),3)]
        lines.append("|"+"|".join(map(str,cells))+"|")
    if not lines:return []
    return ["","## 64 路压缩和旧快照回收","",
        "每组 64 路同时起步，16 路在唤醒前改写上下文和预期答案，各 rank 都覆盖短暂停顿和长休眠。逐条验证这 16 路拒绝旧前缀、未消费旧数据、连续两次答出新值。检查全部快照的对象数、字节和剩余引用。回收时间从唤醒回复结束算起，提前释放计 0。B3 使用延时 8 秒的对照清理策略，B4 消费即回收。","",
        "|组别|SLO 达标|达标 tok/s|唤醒 P95 秒|TPOT P99 毫秒|恢复|保护|预取|改写后 1 秒内回收|全部 1 秒内回收|回收 P95 秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]+lines

def table():
    data=cycle_data()
    lines=["# 海光八卡休眠与唤醒对照","","每路有写入、回访、短续写三次请求。首轮并发提交。按每四个会话分组轮流等待 2 或 21 秒，每个组均覆盖四个 D rank。长休眠在回访前 2 秒发出可预取通知。计时含初次写入，达标吞吐的分母含等待。重复实验用独立缓存盐。输入比对逐条检查文本哈希、提示 token 数、会话、轮次和间隔类别。","",
    "B0 为同机原生 TP8+EP8，双 TP4 另作参照。两者使用自身 APC。B1–B5 使用 TP4 预填与 TP1×DP4+EP4 解码，在唤醒时向缓存管理器施加定向回收。旧 hgraph 开启 EPLB，hcore 关闭 EPLB，balance 组重新开启 EPLB。归档模式以各轮 settings 和 store_lane 事件为准。B1 仅记录物理块号，D 失去前缀后向 P 请求。B2 加入 Mooncake 保存和恢复。B3 给短续写加入 D 端实际命中判断。B4 保护近期仍驻留的块，过期后回收，并在收到通知时尝试预取。B5 把小块聚合成包，按校准后的恢复代价做选择。","",
    "每个独立部署内，B1–B5 共用加载了存储组件的一对引擎，逐请求开关功能。B1 不读写共享存储，其显存预算含已分配的缓冲区。回收压力由测试显式触发。该对照不代表长轨迹自然驱逐率。","",
    "|数据|档位|并发|同组输入|答对|路径核验|SLO 达标|达标 tok/s|总 tok/s|首轮 P95 秒|唤醒 P95 秒|短续写 P95 秒|全量 TPOT P99 毫秒|",
    "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline={}
    for p,d in data.items():
        if d["stage"]=="B1" and d["passed"]:baseline[d["n"]]=d
    ordered=sorted(data.items(),key=lambda z:(z[1]["n"],z[1]["stage"],str(z[0])))
    for p,d in ordered:
        n=d["n"]
        s=d["m"]
        t=s["all"]
        same="—" if n not in baseline else "是" if d["signature"]==baseline[n]["signature"] else "否"
        cells=[link(p,rel(p.parent)),d["stage"],n,same,f'{t["answers"]}/{t["n"]}',f'{t["verified"]}/{t["n"]}',f'{t["ok"]}/{t["n"]}',number(t["good_tps"]),number(t["total_tps"]),*[number(s[name]["ttft95"],3) for name in ("save","resume","next")],number(t["tpot99"])]
        lines.append("|"+"|".join(map(str,cells))+"|")
    lines+=["","## 实际执行的操作","","常驻列只统计唤醒时仍受保护且物理块有效的会话，旁路列仅统计第三轮。预取命中指恢复直接使用了提前读到的字节，代价决策列只统计实际执行过模型判断的次数。","",
        "|数据|热回访 P95 秒|长休眠回访 P95 秒|显存保护|回收块|预取命中|写入 MiB|恢复 MiB|代价决策|短续写旁路|与 B1 相同 token ID|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p,d in ordered:
        n=d["n"]
        s=d["m"]
        t=s["all"]
        same="—"
        if n in baseline and baseline[n]["signature"]==d["signature"]:
            refs={(r["i"],r["turn"]):r["ids"] for r in baseline[n]["rows"]}
            count=sum(refs[r["i"],r["turn"]]==r["ids"] for r in d["rows"])
            same=f'{count}/{t["n"]}'
        cells=[link(p,rel(p.parent)),*[number(s.get(k,{}).get("ttft95"),3) for k in ("hot","cold")],t["protected"],t["removed"],t["prefetch"],number(t["stored"]/1048576,1),number(t["restored"]/1048576,1),t["cost"],s["next"]["paths"].get("ppd",0),same]
        lines.append("|"+"|".join(map(str,cells))+"|")
    lines+=compactions()
    if data:(root/"MATRIX.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(data),"measured",sum(x["passed"] for x in data.values()),"audited")
if __name__=="__main__":table()
