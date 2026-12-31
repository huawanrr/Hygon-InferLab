import json
from pathlib import Path
from collections import defaultdict
from audit import pct
from report import root,load,link,number,rel

def trace(p):
    ids=defaultdict(list)
    seen=set()
    for line in p.open(encoding="utf8",errors="replace"):
        if "BW_TRACE " not in line or '"D_batch"' not in line:continue
        item=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
        if (item["kind"]!="D_batch" or item["step"] in seen or item["gpu_ms"]<=0 or
            len(item["tid"])!=len(item["counts"]) or len(set(item["tid"]))!=len(item["counts"])
            or not 0<sum(item["counts"])<=item["n"]):raise ValueError(("bad D batch",item))
        seen.add(item["step"])
        for x,k in zip(item["tid"],item["counts"]):
            if k<1:raise ValueError("invalid tail")
            ids[x].append((item,k))
    return ids

def analyze(ids,rows):
    missing=[]
    data=[]
    for r in rows:
        tid=r["tid"]
        sample=ids[tid]
        total=sum(n for step,n in sample)
        if total!=r["d_tail"]:
            missing.append(dict(tid=tid,seen=total,expected=r["d_tail"]))
            continue
        data.append(dict(tid=tid,steps=[s["step"] for s,n in sample],tail=total,ppd=r["path"]=="ppd",
            gpu=sum(s["gpu_ms"] for s,n in sample)*.001,host=sum(s["host_stop"]-s["host_start"] for s,n in sample),
            dispatch=sample[0][0]["host_start"]-sample[0][0]["scheduled"],d=r["d_residual"],
            n=max(s["n"] for s,n in sample),prefills=max(len(s["tid"]) for s,n in sample),
            other=max(s["n"]-sum(s["counts"]) for s,n in sample)))
    summary=dict(n=len(rows),measured=len(data),missing=len(missing))
    for name in ("tail","gpu","host","d","dispatch","n","prefills","other"):
        for q in (50,95):summary[name+str(q)]=pct([r[name] for r in data],q)
    return dict(summary=summary,rows=data,missing=missing)

def main():
    lines=["# D 端首字前的设备执行","","在 D 的 TP rank 0 上记录仍有提示 token 未处理的批次。按请求 ID 逐项核对尾部实际处理量与调度器的本地命中及跨池接收量。前向时间为该请求参与的主流设备事件跨度之和，共享批内多条请求都计入同一段时间。其他 token 包含已进入解码的会话及当前样本之外的工作。最后一个未完成事件和无法对齐的记录单列排除。","","|样本|实测/应测|尾长中位|尾长 P95|全批 token P95|同批预填数 P95|其他 token P95|设备中位 秒|设备 P95 秒|D 剩余 P95 秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sorted(root.iterdir()):
        if not (d/"manifest.json").exists() or load(d/"manifest.json")["env"].get("BW_D_STEPS")!="1":continue
        if not (d/"8101.log").exists():continue
        ids=trace(d/"8101.log")
        for p in sorted([*d.glob("*/c*.parts.json"),*d.glob("long*.parts.json")]):
            raw=load(p)["records"]
            follow=[r for r in raw if r["turn"] and not r.get("compact",r.get("is_break",False))]
            result=dict(all=analyze(ids,raw),follow=analyze(ids,follow))
            target=p.with_name(p.name.replace(".parts.json",".consumer.json"))
            target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
            y=result["follow"]["summary"]
            cells=[link(target,rel(p)[:-11]),f'{y["measured"]}/{y["n"]}']
            cells.extend(number(y[k],1) for k in ("tail50","tail95","n95","prefills95","other95"))
            cells.extend(number(y[k],3) for k in ("gpu50","gpu95","d95"))
            lines.append("|"+"|".join(cells)+"|")
    if len(lines)>6:(root/"CONSUMER.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(lines)-6,"consumer reports")

if __name__=="__main__":main()
