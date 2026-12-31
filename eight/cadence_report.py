from collections import Counter,defaultdict
import json
import re
from report import root,link,rel,load,number
from audit import pct

def groups(folder):
    released={}
    prompts={}
    batches={}
    for line in (folder/"8101.log").open(encoding="utf8",errors="replace"):
        if "BW_TRACE " not in line:continue
        event=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
        if event["kind"]=="D_batch":
            if event["step"] in batches:raise ValueError("duplicate batch")
            batches[event["step"]]=event
            for tid in event["tid"]:prompts.setdefault(tid,event["step"])
        if event["kind"]!="cadence":continue
        for tid in event["tid"]:
            if tid in released:raise ValueError(("duplicate KV release",tid))
            r=event["wait"][tid]
            if not 1<=r["period"]<=40 or r["delay"]<0:raise ValueError("invalid time")
            if event["reason"]=="idle" and event["running"]!=0:raise ValueError("false idle")
            if event["reason"]=="steps" and event["free"]<r["period"]:raise ValueError("early cadence")
            released[tid]=event
    return released,prompts,batches

def analyze(records,group):
    released,prompts,batches=group
    rows=[]
    steps=set()
    for r in records:
        if not re.fullmatch("cad[1-9][0-9]?",r["variant"]):raise ValueError("mixed policy")
        tid=r["tid"]
        actual=prompts.get(tid)
        if actual is not None:steps.add(actual)
        if not r["d_external"]:
            if tid in released:raise ValueError("unexpected local release")
            continue
        if tid not in released:raise ValueError(("missing D admission",tid))
        e=released[tid]
        m=e["wait"][tid]
        same=actual is not None and e["step"]==actual
        if m["period"]!=int(r["variant"][3:]):raise ValueError("period mismatch")
        rows.append(dict(tid=tid,step=actual,tick=e["sequence"],free=e["free"],reason=e["reason"],
            running=e["running"],delay=m["delay"],same=same))
    if not rows:raise ValueError("no waiting samples")
    size=[len(batches[s]["tid"]) for s in steps]
    info=dict(n=len(records),waiting=len(rows),same=sum(r["same"] for r in rows),batches=len(steps),
        batch_avg=sum(size)/len(size) if size else None,batch95=pct(size,95),
        delay50=pct([x["delay"] for x in rows],50),delay95=pct([x["delay"] for x in rows],95),
        delay_max=max(x["delay"] for x in rows),reasons=dict(Counter(x["reason"] for x in rows)))
    return dict(summary=info,rows=rows)

def main():
    lines=["# D 池合批核验","","仅对 IPC 已经完成、调度器仍在等待恢复的请求调整时机。没有解码任务时立即放行，否则优先给运行中会话保留若干解码步，达到规定步数或距离上次预填调度达 620 毫秒即可安排下一批。这里的额外等待从调度器首次观察到远端完成开始计。实际延迟仍由客户端计时。","","放行批与执行批用 D 设备事件的 step 交叉核对。预填批均值以批次为分母，时间兜底按放行请求计。","","|路径|等待远端/请求|同批执行|预填批数|每批平均预填请求|等待 P50 秒|等待 P95 秒|最长等待 秒|空闲|步数|时间兜底|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sorted(root.iterdir()):
        if not (d/"manifest.json").exists() or load(d/"manifest.json")["env"].get("BW_D_CADENCE")!="1":continue
        group=groups(d)
        for p in sorted([*d.glob("*/c*.parts.json"),*d.glob("long*.parts.json")]):
            records=load(p)["records"]
            if not records or not records[0]["variant"].startswith("cad"):continue
            result=analyze(records,group)
            target=p.with_name(p.name.replace(".parts.json",".cadence.json"))
            target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
            z=result["summary"]
            row=[link(target,rel(p)[:-11]),f'{z["waiting"]}/{z["n"]}',z["same"],z["batches"],number(z["batch_avg"])]
            row.extend(number(z[k],3) for k in ("delay50","delay95","delay_max"))
            row.extend(z["reasons"].get(k,0) for k in ("idle","steps","time"))
            lines.append("|"+"|".join(map(str,row))+"|")
    if len(lines)>8:(root/"CADENCE.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(lines)-8,"cadence records")

if __name__=="__main__":main()
