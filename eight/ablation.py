import json
from pathlib import Path
from audit import good,pct,records,replay
from report import root,load,rel,number,link
from idle import schedule
import sys
sys.path.insert(0,str(root.parents[1]/"benchmarks"/"trace_replayer"))
from trace_gen import generate_trace

def cohort(rows,idx):
    v=[rows[k] for k in idx]
    if not v:return None
    return dict(n=len(v),ok=sum(good(x) for x in v),ttft95=pct([x["ttft_s"] for x in v],95),
        tpot99=pct([x["tpot_ms"] for x in v],99),gap99=pct([x["peak_gap_ms"] for x in v if x.get("peak_gap_ms") is not None],99))

def paired(a,b,idx):
    x=[(a[k],b[k]) for k in idx]
    if not x:return None
    if any(i["prompt_hash"]!=j["prompt_hash"] or i["event"]!=j["event"] for i,j in x):raise ValueError("unpaired prompts")
    d=[j["ttft_s"]-i["ttft_s"] for i,j in x]
    return dict(n=len(x),faster=sum(z<0 for z in d),median=pct(d,50),p95=pct(d,95),
        became_good=sum(good(j) and not good(i) for i,j in x),became_late=sum(good(i) and not good(j) for i,j in x),
        same_replies=sum(i["reply_hash"]==j["reply_hash"] for i,j in x))

def line(values):return "|"+"|".join(map(str,values))+"|"

def stage(path):
    if path.parent.name in ("ep8","ep8live"):return "B0"
    f=path.with_suffix(".tier.json")
    if f.is_file():return load(f)["stage"]
    return "对照"

def label(path,stack):
    stage_id=stage(path)
    if stage_id!="B5" or path.parent.name not in stack:return stage_id
    group=stack[path.parent.name]
    item=group["jobs"].get(path.stem)
    if not item:return "组合待核"
    flags=item["proof"]
    if flags["complete"]:return "B6"
    return "B5 + "+("、".join(n for k,n in (("eplb","均衡"),("kernel","算子"),("mtp","验证"),("dynamic","动态")) if flags[k]) or "组合待核")

def main():
    stack=load(root/"stack.json") if (root/"stack.json").exists() else {}
    ref=Path(__file__).with_name("reference.jsonl")
    baseline=root/"dual"/"long8.jsonl"
    lines=["# 端到端长轨迹消融","","固定回复组以双 TP4 为输入对照。先逐轮核验工具轨迹、提示摘要与输入长度，再计算延迟。自由回写组单列，后续输入会受模型输出影响。总时间包含工具等待和首轮。SLO 达标要求首字小于 2 秒且 TPOT 小于 50 毫秒。达标吞吐以达标请求的输出 token 数除以整场秒数。","","B0 为单池 TP8+EP8，B1 为 P 端 TP4 与 D 端 DP4+EP4，core 组关闭 EPLB。B2 启用双 NUMA 上的共享缓存恢复，B3 增加真实驻留旁路，B4 启用短暂停顿的保护与长暂停顿的提前预取及消费回收，B5 增加打包和恢复代价判断。B0 到 B1 同时改变并行方式与缓存策略。其余阶段逐项看实际触发记录。B6 沿用 B5 的分层方式，仅当实测专家跨卡迁移、四卡设备采样命中定制算子、真卡超限后有在途请求继续验证、长测有实际接受 token 且出现四卡一致的关断与恢复，才标为完整组合。见[组合证据](STACK.md)。","","|阶段|路径|回写|会话|达标数|达标率|达标 tok/s|总 tok/s|秒|续轮首字 P95 秒|TPOT P99 毫秒|50K 续轮首字 P95 秒|首字单超时|解码单超时|两项超时|","|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats={}
    runs={}
    paths=[p for p in sorted(root.glob("*/long*.jsonl")) if p.with_suffix(".done").exists()]
    paths.sort(key=lambda p:(not Path(str(p)+".generated").is_file(),stage(p)=="对照",stage(p),dict(hfinal=0,hbalance=1,hbal64=1,mtp=2,hclean=3,hcore=4).get(p.parent.name,4),p))
    for p in paths:
        fixed=Path(str(p)+".generated").exists()
        control=baseline if fixed and p!=baseline else None
        info=replay(p,control,ref if fixed else None)
        name=rel(p)[:-6]
        xs=records(p)
        helpers=schedule(generate_trace(info["sessions"],seed=info["settings"]["seed"],arrival_span_s=0))
        sets={b:[k for k,r in helpers.items() if r["phase"]=="wake" and r["cold"]==flag] for b,flag in [("hot",False),("cold",True)]}
        sets["wake"]=sets["hot"]+sets["cold"]
        sets["all"]=list(xs)
        sets["ordinary"]=[k for k in xs if k not in helpers]
        sets["follow"]=[k for k in xs if k[1] and not xs[k]["compact"]]
        if not set(helpers)<=set(xs):raise ValueError("invalid wake subset")
        if "stage" in next(iter(xs.values())):
            if not p.with_suffix(".tier.json").exists():continue
            if any(x["stage"]!=stage(p) or x["visit"]!=helpers.get(k) for k,x in xs.items()):raise ValueError("incorrect stage")
        if not info["n"]==info["ok"]+info["first_only"]+info["decode_only"]+info["both_late"]:raise ValueError("invalid counts")
        s=stage(p)
        shown=label(p,stack)
        stats[name]=dict(fixed=fixed,stage=s,display=shown,info=info,cohorts={k:cohort(xs,v) for k,v in sets.items()})
        runs[p]=xs,sets
        lines.append(line([shown,link(p,name),"固定" if fixed else "自由",info["sessions"],f'{info["ok"]}/{info["n"]}',number(info["rate"])+"%",
            number(info["good_tps"]),number(info["total_tps"]),number(info["wall"]),number(info["follow95"],3),number(info["tpot99"]),
            number(info["ge50k_follow95"],3),info["first_only"],info["decode_only"],info["both_late"]]))
    if "hclean" in stack and not any(s["display"]=="B6" for s in stats.values()):
        lines+=["","**B6 暂无合格长回放。** [hclean 对拍](hclean/graph_pair/summary.json)的代码题跨路径未对齐。边界输入也有概率误差超限。保留 8 卡小负载和 [D 池独立解码数据](STACK.md)，不将这两类数字填入 282 轮结果。"]
    lines+=["","## 相同轮次的唤醒","","每轮按预先设定的会话与轮次配对。双 TP4 和 B0 按同一时间表抽取，对这两种配置不额外驱逐缓存。短暂停顿为 2–5 秒，长暂停顿至少 20 秒。表格给出这些轮次的首字 P95。","","|路径|回访|达标|全部 秒|短停顿 秒|长停顿 秒|其他轮次 秒|","|---|---:|---:|---:|---:|---:|---:|"]
    changes=[]
    for p,(xs,sets) in runs.items():
        name=rel(p)[:-6]
        v=stats[name]
        if not v["fixed"]:continue
        s=v["cohorts"]
        lines.append(line([link(p,name),s["wake"]["n"],s["wake"]["ok"]]+[number(s[k]["ttft95"],3) for k in ("wake","hot","cold","ordinary")]))
        prior=None
        if v["stage"] in ("B2","B3","B4","B5"):prior=p.with_name("long_B"+str(int(v["stage"][1:])-1)+".jsonl")
        if p.parent.name in stack and v["stage"]=="B5":
            prior=next((root/loc/p.name for loc in ("hfinal","hjoin","hcore") if root/loc/p.name in runs),None)
        if p.stem.endswith("_yield"):prior=p.with_name(p.stem.removesuffix("_yield")+".jsonl")
        if p.stem=="long_match" and p.parent.name=="hcore":prior=root/"hgraph"/"long8.jsonl"
        if prior not in runs:prior=baseline
        if p==prior:continue
        v["prior"]=rel(prior)[:-6]
        v["pairs"]={k:paired(runs[prior][0],xs,m) for k,m in sets.items()}
        for k,desc in [("all","全部"),("wake","唤醒"),("follow","连续")]:
            z=v["pairs"][k]
            changes.append(line([link(prior,v["prior"]),link(p,name),desc,z["n"],z["faster"],number(z["median"],3),number(z["p95"],3),z["became_good"],z["became_late"],z["same_replies"]]))
    lines+=["","## 逐请求差值","","每一行的首字差值先按相同请求计算后组减前组，再取分位数，负值表示更快。回复相同仅按完整文本摘要判断。","","|前组|后组|范围|配对数|更快|首字差 P50 秒|首字差 P95 秒|转为达标|转为超时|回复相同|","|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]+changes
    if runs:
        (root/"ABLATION.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        (root/"ablation.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf8")
    print(len(runs),"long scenarios",len(changes)//3,"paired comparisons")

if __name__=="__main__":main()
