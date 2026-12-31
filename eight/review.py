import json
import math
from pathlib import Path
from audit import pct
from report import load,root,link,rel,number

def score(a,b):
    match=a["text"]==b["text"] and a["tokens"]==b["tokens"] and a.get("ids")==b.get("ids") and bool(a["tokens"])
    if not match:return False,None,False
    if len(a["tokens"])!=len(a["logp"]) or len(a["logp"])!=len(b["logp"]):raise ValueError("logprob length mismatch")
    if not all(math.isfinite(v) for v in a["logp"]+b["logp"]):raise ValueError("nonfinite logprob")
    d=max(abs(x-y) for x,y in zip(a["logp"],b["logp"]))
    return True,d,d<=.001

def check(lines):
    lines+=["","## 第四题的首步","",
        "表中写出前三个入口与 D 重复请求的前两名。完整前五名、逐 token 概率、ID 与计数在行内原始文件中。各入口独立缓存盐。通常的 IPC 路径会截断 P 的提示，再由 D 处理尾部，因此 P 的直连值取自相同完整提示。P 先给首 token 的路径另列。","",
        "|结果|直连 D|直连 P|网关|直连 D 复测|严格通过|","|---|---|---|---|---|---:|"]
    for pattern in ("*/isolated.json","*/first_check.json","*/overlap_check.json","*/quality_*.json"):
        for p in sorted(root.glob(pattern)):
            rows=load(p)
            if len(rows)!=4 or "producer" not in rows[0]:continue
            passed=0
            for r in rows:
                s=score(r["direct"],r["pd"])
                if (r["match"],r["max_abs_logp"],r["passed"])!=s:raise ValueError(rel(p))
                passed+=s[2]
            cells=[link(p,rel(p))]
            for k in ("direct","producer","pd","repeat"):
                candidates=rows[3][k]["top5"]
                cells.append(" / ".join(f"`{it['token']}` {it['logprob']:.4f}" for it in candidates[:2]))
            lines.append("|"+"|".join(cells)+f"|{passed}/4|")
    lines+=["","## 流式重放","","正序与倒序分别共用一份会话前缀，每个入口独立缓存盐。除文本、token ID、逐 token logprob 外，另核对三个 token 计数、SSE 结束信号和单一请求 ID。","","|文件|路径|样本|文本与 ID 一致|严格通过|计数通过|最大绝对差|","|---|---|---:|---:|---:|---:|---:|"]
    for p in sorted(root.glob("*/stream*.json")):
        items=load(p)
        if not items or not isinstance(items,list) or "accounting" not in items[0]:continue
        for var in sorted(set(x["variant"] for x in items)):
            rows=[x for x in items if x["variant"]==var]
            scores=[score(r["direct"],r["pd"]) for r in rows]
            counts=sum(all(r["direct"]["usage"][k]==r["pd"]["usage"][k] for k in ("prompt_tokens","completion_tokens","total_tokens")) for r in rows)
            lines.append(f"|{link(p,rel(p))}|{var}|{len(rows)}|{sum(x[0] for x in scores)}|{sum(x[2] for x in scores)}|{counts}|{number(max((x[1] for x in scores if x[0]),default=None),6)}|")

def tier(lines):
    lines+=["","## 休眠与唤醒","","每组使用独立缓存盐。先写入，再让同一组会话等待指定时长，最后提问。常驻使用 D 的本地前缀，恢复先定向回收未引用块再从 Mooncake 读回，重算则回收后交给 P。写入时间独立计入 save。P95 可用于多请求，1 路单条仅作计时。","","|实验|并发|等待 秒|路径|验证|答对|传输 MiB|回收块|首字 P95 秒|TPOT P99 毫秒|和常驻相同的 ID|相同 ID 最大概率对数差|",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in sorted(root.glob("*/*/summary.json")):
        x=load(p)
        if "same_ids" not in x or "rows" not in x:continue
        rows=x["rows"]
        ref={r["i"]:r for r in rows if r["policy"]=="resident"}
        for mode,s in x["summary"].items():
            selected=[r for r in rows if r["policy"]==mode]
            if len(selected)!=s["n"] or sum(r["verified"] for r in selected)!=s["verified"]:raise ValueError(rel(p))
            times=[r["ttft_s"] for r in selected]
            if pct(times,95)!=s["ttft95"]:raise ValueError(rel(p))
            equal=[r for r in selected if mode!="save" and r["ids"]==ref[r["i"]]["ids"]]
            delta=max((abs(a-b) for r in equal for a,b in zip(r["logp"],ref[r["i"]]["logp"])),default=None)
            cells=[link(p,rel(p.parent)),x["concurrency"],x["gap"],mode,f'{s["verified"]}/{s["n"]}',s["correct"],number(s["bytes"]/1048576,1),s["reclaimed"],number(s["ttft95"],3),number(s["tpot99"]),len(equal) if mode!="save" else "—",number(delta,6)]
            lines.append("|"+"|".join(map(str,cells))+"|")

def main():
    lines=["# 海光八卡精度与回收验证","","严格通过要求回复文本与 token 一致、已输出 token 的最大 logprob 绝对差 ≤0.001。不同批形、不同并行拓扑和不同算子策略的结果分别保留。"]
    check(lines)
    tier(lines)
    (root/"REVIEW.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(lines),"lines")
if __name__=="__main__":main()
