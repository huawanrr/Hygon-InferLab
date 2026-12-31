import json
import sys
from collections import defaultdict
from pathlib import Path
from audit import pct
from report import load,root,link,rel,number

def extract(f):
    indexed=defaultdict(list)
    events={}
    match={}
    for line in f.open(encoding="utf8",errors="replace"):
        if "BW_TRACE " not in line:continue
        event=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
        if event["kind"]=="P_hit":
            match[event["tid"]]=event["n"]-event["local"]
        if event["kind"]!="P_batch":continue
        if (event["step"] in events or event["gpu_ms"]<=0 or event["rank"]!=0
            or len(set(event["tid"]))!=len(event["counts"]) or len(event["tid"])!=len(event["counts"])
            or sum(event["counts"])>event["n"]):raise ValueError(("invalid batch",event))
        events[event["step"]]=event
        for tid,n in zip(event["tid"],event["counts"]):
            if n<=0:raise ValueError("bad slot")
            indexed[tid].append((event,n))
    return indexed,match

def group(records,steps,match):
    covered=[]
    missing=[]
    idle=0
    for rec in records:
        if rec["path"] not in ("first","pd"):
            idle+=1
            continue
        tid=rec["tid"]
        turns=steps[tid]
        total=sum(k for _,k in turns)
        if not total or total!=match.get(tid):
            missing.append(dict(tid=tid,expected=match.get(tid),seen=total))
            continue
        gpu=sum(b["gpu_ms"] for b,_ in turns)
        host=sum(b["host_stop"]-b["host_start"] for b,_ in turns)
        shared=sum(b["n"]>m for b,m in turns)
        first=turns[0][0]
        covered.append(dict(tid=tid,steps=[b["step"] for b,_ in turns],n=total,shared=shared,
            gpu_s=gpu*.001,host_s=host,first_dispatch_s=first["host_start"]-first["scheduled"],
            steps_n=len(turns),service_s=rec["p_service"],p_wait=rec["p_queue"],gate=rec["gate_wait"],
            p_http=rec["p_before"],ipc=rec["ipc_before_first"],d=rec["d_residual"]))
    stats=dict(n=len(records),skipped=idle,measured=len(covered),missing=len(missing))
    for k in ("n","steps_n","service_s","gpu_s","host_s","first_dispatch_s","shared","p_wait","p_http","gate","ipc","d"):
        stats[k+"_p95"]=pct([r[k] for r in covered],95)
        stats[k+"_p50"]=pct([r[k] for r in covered],50)
    return dict(summary=stats,rows=covered,incomplete=missing)

def main():
    lines=["# 预填执行时间","","在 P 的 TP rank 0 上用 HIP 事件记录模型主流前向执行区间。异步查询事件完成状态，不给每一批额外加同步。对一条请求只加总有它参与的模型前向区间，同时记录整段服务时间。若多条请求同批，都会看到这一批的时长，不能当作每条独占的卡时。设备区间可能包括集合通信、依赖等待和主机提交间隔。记录了服务窗口内前向实际处理的 token 数，须与新提交的长度完全相符。表中只列连续前缀请求，直接旁路和恢复从 P 样本中移除。","","|原始结果|覆盖/需 P|跳过 P|计算 token 中位|批次 P95|共享批 P95|入口延迟 P95 秒|P 排队 P95 秒|P 服务 P95 秒|前向流区间 P95 秒|IPC P95 毫秒|D 剩余 P95 秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sorted(root.iterdir()):
        manifest=d/"manifest.json"
        if not manifest.exists() or load(manifest)["env"].get("BW_STEPS")!="1":continue
        if not (d/"8100.log").exists():continue
        steps,match=extract(d/"8100.log")
        for path in sorted([*d.glob("*/c*.parts.json"),*d.glob("long*.parts.json")]):
            rows=load(path)["records"]
            follow=[r for r in rows if r["turn"] and not r.get("compact",r.get("is_break",False))]
            result={kind:group(sample,steps,match) for kind,sample in [("all",rows),("follow",follow)]}
            target=path.with_name(path.name.replace(".parts.json",".forward.json"))
            target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
            s=result["follow"]["summary"]
            value=lambda k,m=1:number(s[k+"_p95"]*m,3) if s[k+"_p95"] is not None else "—"
            nums=[link(target,rel(path)[:-11]),str(s["measured"])+"/"+str(s["n"]-s["skipped"]),s["skipped"],
                number(s["n_p50"],0),number(s["steps_n_p95"],1),number(s["shared_p95"],1),value("p_http"),value("p_wait"),
                value("service_s"),value("gpu_s"),value("ipc",1000),value("d")]
            lines.append("|"+"|".join(map(str,nums))+"|")
    (root/"FORWARD.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(lines)-6,"forward paths")

if __name__=="__main__":main()
