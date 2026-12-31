import json
import sys
from pathlib import Path
from audit import short,replay

root=Path(__file__).resolve().parents[1]/"results"/"r4"
def load(p):
    return json.loads(p.read_text(encoding="utf8"))

def rel(p):
    return p.relative_to(root).as_posix()

def link(p,label):
    return f"[{label}]({rel(p)})"

def number(x,d=2):
    return "—" if x is None else f"{x:.{d}f}"

def short_runs():
    results={}
    for p in sorted(root.glob("*/*/c*.json")):
        if not p.stem[1:].isdigit():continue
        records=load(p)
        if records["summary"]["failed"]:continue
        s=short(p)
        a=p.with_suffix(".audit.json")
        if a.exists():
            for k,v in load(a).items():
                if k in s and s[k]!=v:raise ValueError(("audit disagreement",rel(p),k,v,s[k]))
        cfg=records["summary"]["settings"]
        sig=tuple((k,v) for k,v in sorted(cfg.items()) if k in ("model","base_chars","turn_chars","prefix_break_prob","num_sessions","turns","arrival_span","seed","max_tokens","concurrency"))
        sessions={(r["session"],r["turn"]):(r["is_break"],r["prompt_tokens"],r.get("arrival_s")) for r in records["records"]}
        results[p]=s,signature(sig,sessions)
    return results

def signature(sig,sessions):
    return (sig,tuple(sorted(sessions.items())))

def short_table(lines,data):
    lines+=["## 短会话原始结果","","同步与错峰分开对照。每档 8 轮，错峰列为 60 秒参数的指数间隔，实际到达跨度由随机序列决定。首字 P95 仅含连续前缀轮，TPOT P99 含全部请求。同一请求首字低于 2 秒且 TPOT 低于 50 毫秒才算达标。达标 tok/s 只累计达标请求的输出。","","尾延迟通过要求续轮首字 P95 <1.5 秒且全量 TPOT P99 <45 毫秒。对照列要求相同会话与到达序列、相同输入 token 数和生成上限，且达标条数、达标请求每秒、达标 token 每秒均高于双 TP4。严格精度单列。每档一次。","","|部署与路径|到达|会话|达标|达标 req/s|达标 tok/s|总 tok/s|续轮首字 P95 秒|TPOT P99 毫秒|仅首字超时|仅解码超时|都超时|尾延迟|超过基线|","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    def sort_key(item):
        p,(s,_)=item
        return s["span"],s["c"],int(p.parent.parent.name!="dual"),rel(p)
    for p,(s,key) in sorted(data.items(),key=sort_key):
        path=p.parent.relative_to(root).as_posix()
        arrival="错峰" if s["span"] else "同步"
        c=s["c"]
        bp=root/"dual"/("gap" if s["span"] else "burst")/f"c{c}.json"
        comp="—"
        if bp in data and bp!=p:
            b,basekey=data[bp]
            if basekey!=key:comp="输入不齐"
            else:comp="是" if all(s[k]>b[k] for k in ("ok","good_rps","good_tps")) else "否"
        gate="通过" if s["follow95"]<1.5 and s["tpot99"]<45 else "未过"
        metrics=[link(p,path),arrival,c,f'{s["ok"]}/{s["n"]}',number(s["good_rps"],4),number(s["good_tps"]),number(s["total_tps"]),number(s["follow95"],3),number(s["tpot99"]),s["first_only"],s["decode_only"],s["both_late"],gate,comp]
        lines.append("|"+"|".join(map(str,metrics))+"|")

def trace_table(lines,data):
    lines+=["","## 连续前缀轮的请求路径","","前端至 P 入队、P 队列、P 服务、IPC、D 剩余均列 P95。服务时间从分配到请求完成，含批内等待。IPC 为最后完成的 rank 所在拷贝批次，异构交接计入重排。D 剩余为首字时间扣除已计阶段后的余量。分位数不可相加。P 先出首字时，后续传输时间单列在原始记录的 ipc_after_first。","","|路径|会话|已关联/总数|续轮|真实旁路|D 本地中位 tokens|D 补入中位 tokens|入 P 前 秒|P 排队 秒|P 服务 秒|IPC 毫秒|D 剩余 秒|首两片段间隔 毫秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p,(s,_) in data.items():
        parts=p.with_suffix(".parts.json")
        audit=p.with_suffix(".coverage.json")
        if parts.is_file():
            summary=load(parts)["summary"]
            h=summary["follow"]
            length=summary["all"]["n"]
        elif audit.is_file():
            info=load(audit)
            h=info["follow"]
            length=info["joined"]
            parts=audit
        else:continue
        val=lambda k,i=1,m=1:number(h[k][i]*m,3) if k in h else "—"
        metrics=[link(parts,rel(p.parent)),s["c"],f'{length}/{s["n"]}',h.get("n"),h.get("ppd"),val("d_local",0),val("d_external",0),val("p_before"),val("p_queue"),val("p_service"),val("ipc",1,1000),val("d_residual"),val("first_gap_ms")]
        lines.append("|"+"|".join(map(str,metrics))+"|")

def quality_table(lines):
    lines+=["","## 输出质量","","严格通过要求文本与 token 一致且已生成 token 的最大 logprob 绝对差不超过 0.001。文本分歧的题目不计算偏差。独立测试使用不同缓存盐，parity 路径在每个服务内跨题复用。","","|结果|比较|文本及 token 一致|严格通过|一致题最大偏差|","|---|---|---:|---:|---:|"]
    for p in sorted(root.glob("*/*.json")):
        if not p.name.startswith(("isolated","parity_","first_check","quality_","overlap_check","fixed_check")):continue
        rows=load(p)
        if not isinstance(rows,list) or not rows or not isinstance(rows[0],dict):continue
        def add(pairs,kind):
            eq=sum(x.get("match",x.get("equal",False)) for x in pairs)
            passed=sum(x.get("passed",x.get("strict",False)) for x in pairs)
            delta=max((v for x in pairs if (v:=x.get("max_abs_logp",x.get("delta"))) is not None),default=None)
            lines.append(f"|{link(p,rel(p))}|{kind}|{eq}/{len(pairs)}|{passed}/{len(pairs)}|{number(delta,6)}|")
        if "equal" in rows[0]:add(rows,"同入口隔离重复")
        elif "match" in rows[0]:
            add(rows,"D 与网关"+("，跨题" if "strict" in rows[0] else "，独立"))
            for key,desc in [("p_vs_direct","P 与 D 直连"),("repeat_vs_direct","D 隔离重复")]:
                if key in rows[0]:add([r[key] for r in rows],desc)

def long_table(lines):
    lines+=["","## 长会话","","固定历史逐条核对事件、输入文本哈希、提示 token 数、生成预算与返回文本哈希。固定历史使用同一份既有回复构造下轮，不强求本次模型输出与参考文字相同。真实回写使用各自回复，后续输入可以分叉。计时包括会话内工具等待。","","|部署与路径|会话|历史|达标|达标 tok/s|总 tok/s|续轮首字 P95 秒|TPOT P99 毫秒|首两片段间隔 P95 毫秒|最大输入|至少 50K|同基线输入|","|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    baseline=root/"dual"/"long8.jsonl"
    for p in sorted(root.glob("*/long*.jsonl")):
        if not p.with_suffix(".done").exists():continue
        fixed=Path(str(p)+".generated").exists()
        base=baseline if fixed and p!=baseline else None
        s=replay(p,base,Path(__file__).with_name("reference.jsonl") if fixed else None)
        metrics=[link(p,rel(p)),s["sessions"],"固定" if fixed else "真实回写",f'{s["ok"]}/{s["n"]}',number(s["good_tps"]),number(s["total_tps"]),number(s["follow95"],3),number(s["tpot99"]),number(s["first_gap95_ms"]),s["max_input"],s["long50k"],s.get("vs_base",{}).get("paired","—")]
        lines.append("|"+"|".join(map(str,metrics))+"|")

def main():
    runs=short_runs()
    lines=["# 海光八卡原始数据复核","",f"短测共 {len(runs)} 档，{sum(x['n'] for x,_ in runs.values()):,} 条请求。仅计客户端完整并通过轮次校验的测量。点击行名查看原始记录。",""]
    short_table(lines,runs)
    trace_table(lines,runs)
    from graph_audit import audit as paired_graph,graph_table
    graph_table(lines,{p.parent.parent.name:paired_graph(p.parent.parent) for p in sorted(root.glob("*/graph_pair/done"))})
    quality_table(lines)
    long_table(lines)
    (root/"SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(lines[2])

if __name__=="__main__":main()
