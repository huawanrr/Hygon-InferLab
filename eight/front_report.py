from pathlib import Path
import json
from audit import short,pct
from report import load,root,rel
from trace_parts import events,index

GROUPS=[("单池 EP8","ep8/burst"),("双 TP4","dual/burst"),("等宽 TP4 + TP4","pulse/cad12"),
        ("原异构","hcore/both"),("P 首字","hfront2/first"),("初版首字图与冷分块","hjoin/first")]

CURRENT=[("归档与回退修订","hfinal"),("EPLB 65 槽","hbalance"),("EPLB 64 槽","hbal64"),("MTP 动态验证","hclean"),("MTP FP32 归约","hfp32")]
def complete(folder,label):
    return all((root/folder/label/f"c{c}.audit.json").exists() for c in (16,32)) and (root/folder/f"front_{'gap' if label=='first_gap' else 'short'}.done").exists()

def rows_by_key(path):
    rows=load(path)["records"]
    return {(r["session"],r["turn"]):r for r in rows}

def measure(path,reference):
    out=short(path)
    saved=load(path.with_suffix(".audit.json"))
    for key in ("peak_gap99_ms","first_gap95_ms"):
        if out[key] is None:saved.setdefault(key,None)
    if saved!=out:raise ValueError(("stale metrics",path))
    rows=rows_by_key(path)
    if rows.keys()!=reference.keys():raise ValueError(("different sessions",path))
    checked=0
    for k,r in rows.items():
        ref=reference[k]
        if (r["prompt_tokens"],r["is_break"])!=(ref["prompt_tokens"],ref["is_break"]):raise ValueError(("different workload",k))
        if r.get("prompt_sha256"):
            if r["prompt_sha256"]!=ref["prompt_sha256"]:raise ValueError(("different digest",k))
            checked+=1
    follow=[r for r in rows.values() if r["turn"] and not r["is_break"]]
    out["hashes"]=checked
    out["continuous"]=len(follow)
    out["continuous_good"]=sum(r["ttft_s"]<2 and r["tpot_s"]<.05 for r in follow)
    out["decode_good"]=sum(r["tpot_s"]<.05 for r in rows.values())
    out["sla"]=out["follow95"]<1.5 and out["tpot99"]<45
    out["source"]=rel(path)
    return out

def details(folder,label,c,groups):
    f=root/folder/label/f"c{c}.parts.json"
    rows=load(f)["records"]
    follow=[r for r in rows if r["turn"] and not r["is_break"]]
    if len(rows)!=c*8 or len({r["tid"] for r in rows})!=len(rows):raise ValueError("bad records")
    out=dict(source=rel(f),requests=len(rows),continuous=len(follow),hits=sum(r["d_local"]>0 for r in follow),
        imported=sum(r["d_external"] for r in follow),local=sum(r["d_local"] for r in follow),
        tail_max=max(r["d_tail"] for r in rows),ipc95=pct([r["ipc"]*1000 for r in follow],95),
        p95=pct([r["p_service"]*1000 for r in follow],95),gap95=pct([r["first_gap_ms"] for r in rows if r["first_gap_ms"] is not None],95))
    if groups:
        timers={}
        joined=0
        for r in rows:
            g=groups[r["tid"]]
            graph=g["first_graph"] or g["draft_join"]
            joined+=int(len(graph)==1 and graph[0]["graph"])
            if label=="first" and not (r["path"]=="first" and r["d_tail"]==1 and len(g["release"])==1
                    and not g["release"][0]["expired"] and not g["load_invalid"]):
                raise ValueError(("incomplete handoff",r["tid"]))
            for e in g["D_rank_batch"]:
                timers[e["rank"],e["step"]]=e["gpu_ms"]
        out.update(joined=joined,batches=len(timers),admission_median=pct(timers.values(),50),admission95=pct(timers.values(),95))
    else:
        gate=root/folder/label/"gate.json"
        if gate.is_file():out["joined"]=load(gate)["runs"][str(c)]["graphs"]
    return out

def main():
    report={}
    runs={}
    lines=["# 八卡同步短测与首字交接","","16、32 个会话同时开始，每个会话 8 轮，温度 0，输出上限 128 token。达标请求要求首字低于 2 秒且 TPOT 低于 50 毫秒。达标吞吐用达标请求输出 token 数除以整场时间，包含首轮和历史重写。","","|配置|并发|达标 / 全部|达标 token/s|总 token/s|连续首字 P95 秒|TPOT P99 毫秒|仅首字超时|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    current=[(n,f) for n,f in CURRENT if complete(f,"first")]
    for c in (16,32):
        ref=rows_by_key(root/"hjoin/first"/f"c{c}.json")
        for name,folder in GROUPS+[(n,f+"/first") for n,f in current]:
            f=root/folder/f"c{c}.json"
            a=measure(f,ref)
            report[rel(f)]=a
            lines.append(f'|[{name}]({rel(f)})|{c}|{a["ok"]}/{a["n"]}|{a["good_tps"]:.1f}|{a["total_tps"]:.1f}|{a["follow95"]:.3f}|{a["tpot99"]:.2f}|{a["first_only"]}|')
    lines+=["","进入长测的条件是两档连续前缀轮 TTFT P95 都低于 1.5 秒，全量 TPOT P99 都低于 45 毫秒。首轮和重写轮计入总达标率。旧双 TP4 与 EP8 数据按会话、轮次、请求长度和重写标记配对，旧记录缺少正文摘要。其余组还校验逐条提示摘要。","","## 首字交接与 D 端执行","","|部署|并发|续轮 D 命中|续轮 IPC P95 毫秒|D 尾段最大 token|图回放请求|接入批次中位毫秒|首两字间隔 P95 毫秒|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for folder,label in [("hcore","both"),("hfront2","first"),("hjoin","first")]+[(f,"first") for n,f in current]:
        d=root/folder
        groups=index(events(d))[0] if all((d/f).is_file() for f in ("8100.log","8101.log","router.log")) else None
        for c in (16,32):
            a=details(folder,label,c,groups)
            runs[a["source"]]=a
            value=a.get("admission_median")
            med="—" if value is None else f"{value:.1f}"
            lines.append(f'|[{folder}]({a["source"]})|{c}|{a["hits"]}/{a["continuous"]}|{a["ipc95"]:.1f}|{a["tail_max"]}|{a.get("joined","—")}|{med}|{a["gap95"]:.1f}|')
    lines+=["","P 完成整个提示并输出首 token，D 使用这个 token 和已接收的状态继续生成。图回放计数来自运行时 FULL 描述符。批次时间取每个 rank 的设备事件，同一批次按 rank 与步号去重。IPC 发生在 P 出首字之后，不能与首字时间相加。","","新版同时启用了单 token 图回放和 1,584 token 冷请求分块。两版整场差值属于组合结果。达标吞吐仍需对照等宽分池，长轨迹单列。","","[长轨迹消融](ABLATION.md) · [原始统计](front_report.json)"]
    gap=[(n,f+"/first_gap") for n,f in current if complete(f,"first_gap")]
    if gap:
        lines+=["","## 错峰到达","","同一组会话的首轮分布在 60 秒窗口内。每条会话后续仍按响应结束后续写。达标吞吐使用实际起止时间，保留错峰的空闲段。","","|配置|并发|达标 / 全部|达标 token/s|连续首字 P95 秒|TPOT P99 毫秒|","|---|---:|---:|---:|---:|---:|"]
        for c in (16,32):
            ref=rows_by_key(root/"hjoin/first"/f"c{c}.json")
            for name,folder in [("单池 EP8","ep8/gap"),("双 TP4","dual/gap")]+gap:
                f=root/folder/f"c{c}.json"
                a=measure(f,ref)
                if a["span"]!=60:raise ValueError("different arrival window")
                report[rel(f)]=a
                lines.append(f'|[{name}]({rel(f)})|{c}|{a["ok"]}/{a["n"]}|{a["good_tps"]:.1f}|{a["follow95"]:.3f}|{a["tpot99"]:.2f}|')
    (root/"FRONT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"front_report.json").write_text(json.dumps(dict(short=report,admission=runs),indent=1,allow_nan=False),encoding="utf8")
    print("verified",len(report),len(runs))

if __name__=="__main__":main()
