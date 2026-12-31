import json
from report import root,load,link,number,rel
from precision import compare

def pair(reference,candidate):
    if len(reference)!=len(candidate) or len(candidate) not in (4,8):raise ValueError("incomplete comparison")
    scores=[]
    for a,b in zip(reference,candidate):
        if a["usage"]["prompt_tokens"]!=b["usage"]["prompt_tokens"]:raise ValueError("different prompt lengths")
        both="tokens" in a and "tokens" in b
        x=compare(a if both else dict(a,tokens=a["ids"]),b if both else dict(b,tokens=b["ids"]))
        if len(a["top5"])!=5 or len(b["top5"])!=5:raise ValueError("incomplete top5")
        start=next((i for i,(u,v) in enumerate(zip(a["ids"],b["ids"])) if u!=v),min(len(a["ids"]),len(b["ids"])))
        account=all(a["usage"][k]==b["usage"][k] for k in ("prompt_tokens","completion_tokens","total_tokens"))
        scores.append(dict(**x,prefix=start,account=account,both_tokens=both))
    return dict(n=len(scores),same=sum(s["equal"] for s in scores),strict=sum(s["strict"] and s["account"] for s in scores),
        top=sum(s["top"] for s in scores),delta=max((s["delta"] for s in scores if s["equal"]),default=None),
        rows=scores)

def main():
    a=root/"wide"/"isolated.json"
    b=root/"wide"/"multi_admit.json"
    if not a.exists() or not b.exists():return
    tests=[x["direct"] for x in load(a)]
    prompts=load(b)["rows"]
    multi=[x["direct"] for x in prompts]
    lines=["# 不同内核与并行方式的输出对照","","固定参考为 [wide 独立四题](wide/isolated.json) 与 [wide 连续八轮](wide/multi_admit.json) 的 D 端直连。四题使用同一组固定文本和 24 token 上限，另核对计数。八轮核对每轮输入正文 SHA-256、轮次和重写标记，生成上限 32。不同进程的缓存盐不同。第一组分别列出直连与跨池，每个服务的严格交接验收仍见 [逐项结果](SCORECARD.md)。","","相同要求输出文本和 token ID 逐一一致，有两侧 token 字符串时一并检查。严格还要求计数一致和已选 token 最大概率对数绝对差不超过 0.001。前五按首 token 的候选和顺序比较。差值仅从输出相同的题中计算。原生引擎自身也可能漂移，表中差异不直接代表回答质量。","","|数据|对象|相同|严格|前五同序|最大差|","|---|---|---:|---:|---:|---:|"]
    out={}
    def add(p,key,other,ref=tests):
        result=pair(ref,other)
        out.setdefault(rel(p),{})[key]=result
        values=[link(p,rel(p)[:-5]),key]+[f'{result[k]}/{result["n"]}' for k in ("same","strict","top")]
        values.append(number(result["delta"],6))
        lines.append("|"+"|".join(values)+"|")
    for p in sorted([*root.glob("*/isolated.json"),*root.glob("*/isolated_81??.json"),*root.glob("*/quality_*.json")]):
        data=load(p)
        if not isinstance(data,list) or len(data)!=4:continue
        for k in ("first","direct","pd"):
            if k in data[0] and "top5" in data[0][k]:add(p,k,[x[k] for x in data])
    for p in sorted(root.glob("*/multi_*.json")):
        data=load(p)
        if not data.get("summary"):continue
        if [(s["input_hash"],s["turn"],s["reset"]) for s in data["rows"]]!=[(s["input_hash"],s["turn"],s["reset"]) for s in prompts]:
            raise ValueError(("unmatched history",p))
        for k in ("direct","pd"):add(p,k,[x[k] for x in data["rows"]],multi)
    (root/"cross_quality.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    (root/"CROSS_QUALITY.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(out),"cross comparisons")

if __name__=="__main__":main()
