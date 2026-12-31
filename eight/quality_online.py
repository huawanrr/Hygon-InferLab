import json
import sys
from collections import Counter
from report import load,number,root,link
from answer_check import score,first_difference
from precision import compare

def rank_pairs(rows,late=None):
    left={(v["case"],v["rank"]):v["result"] for v in rows if v["repeat"]==0}
    right={(v["case"],v["rank"]):v["result"] for v in (rows if late is None else late) if v["repeat"]==int(late is None)}
    assert set(left)==set(right)=={(c,r) for c in range(2) for r in range(4)}
    return dict(repeat=[compare(left[k],right[k]) for k in left],
        across=[compare(item,left[k[0],0]) for k,item in left.items() if k[1]!=0])

def combine(rows):
    return dict(n=len(rows),same=sum(r["equal"] for r in rows),strict=sum(r["strict"] for r in rows),
        top=sum(r["top"] for r in rows),max_delta=max((r["delta"] for r in rows if r["equal"]),default=None),
        top_max=max((r["top_delta"] for r in rows if r["top"]),default=None))

def cell(*x):return "|"+"|".join(map(str,x))+"|"

def inspect(d):
    record=dict(compare={},layers=[],long=[],graded=[],first_graded=[])
    for name in ("rank_drift","rank_early","rank_late"):
        f=d/(name+".json")
        if not f.exists() or len(load(f))!=16:continue
        for k,v in rank_pairs(load(f)).items():record["compare"][name+"/"+k]=combine(v)
    if "rank_late/repeat" in record["compare"] and "rank_early/repeat" in record["compare"]:
        record["compare"]["early_late"]=combine(rank_pairs(load(d/"rank_early.json"),load(d/"rank_late.json"))["repeat"])
    for path,prefix in (("isolated",""),("first_check","首 token 交接 / ")):
        f=d/(path+".json")
        if not f.exists():continue
        data=load(f)
        if len(data)!=4:raise ValueError(("incomplete comparison",f))
        for x,y in (("direct","pd"),("direct","producer"),("direct","repeat"),("producer","pd")):
            record["compare"][prefix+x+"→"+y]=combine([compare(q[x],q[y]) for q in data])
    if (d/"layer_early/summary.json").exists():
        for r in load(d/"layer_early/summary.json"):
            record["layers"].append(dict(rank=r["rank"],sample=r["sample"],same_rank=r["within"]["diverged"],
                different=r["across"]["diverged"],first=r["across"]["first"]))
    if (d/"trajectory/summary.json").exists():
        for t in load(d/"trajectory/summary.json"):
            for k,c in t["comparisons"].items():
                layers=c["layers"]
                if len(layers)!=40:raise ValueError("missing trajectory layers")
                first,second=k.split("__")
                shapes=[t["requests"][n]["meta"]["shape"] for n in (first,second)]
                sources=[t["requests"][n]["sample"] for n in (first,second)]
                if not all(t["requests"][n]["meta"]["finite"] for n in (first,second)):raise ValueError("nonfinite layer")
                record["long"].append(dict(sid=t["session"],turn=t["turn"],n=t["n"],pair=k,batch=c["same_batch"],
                    shape=[(v["first"],v["batch"]) for v in shapes],first=c["first_change"],logits=compare(*sources),
                    rel=c["relative_max"],peak=max(layers,key=lambda v:v["relative"])["layer"],
                    norm=max((abs(v["norm_ratio"]-1) for v in layers)),final=layers[-1]["relative"]))
    for path,group in (("answers","graded"),("first_answers","first_graded")):
        f=d/path
        if not (f/"done").exists():continue
        for v in load(f/"summary.json"):
            idx=v["i"]
            samples={k:load(f/f"{idx}_{k}.json") for k in v["trials"]}
            if not all((score(idx,r["text"]) and r["finish"]=="stop")==v["trials"][k] for k,r in samples.items()):raise ValueError("wrong score")
            for key,summary in v["pairs"].items():
                if summary!=first_difference(*(samples[k] for k in key.split("__"))):raise ValueError("stale logits")
            v["content"]={k:bool(score(idx,r["text"])) for k,r in samples.items()}
            v["cap"]=samples["pd"].get("cap",128)
            v["finish"]={k:s["finish"] for k,s in samples.items()}
            record[group].append(v)
    if (d/"graph_pair/done").exists():
        from graph_audit import audit
        record["paired_graph"]=audit(d)
    return record

def main(folders):
    data={}
    for name in folders:
        d=root/name
        if not d.exists():continue
        data[name]=inspect(d)
    summary=["# 异构数值与答案复核","","四题旧协议限 24 token。文本、逐 token ID 和 token 字符串全部相同才统计最大 logprob 差，严格通过还要求差值不超过 0.001。Top-5 为首个生成位置，候选和次序相同才统计差值。对比同一 rank 的重复、不同 rank 的重复和长测前后。不同 rank 的对照始终以该组 rank 0 为参照。","",
        "|服务|对照|样本|文本与 token 一致|严格|最大 Δ logp|Top-5 同序|Top-5 最大 Δ|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in data.items():
        for label,v in r["compare"].items():
            summary.append(cell(name,label,v["n"],v["same"],v["strict"],number(v["max_delta"],6),v["top"],number(v["top_max"],6)))
    summary+=["","## 允许完整回答的四题","","答案正确和回答自然停止分别检查。早期上限 128 token，存在乘法函数完整、后面的示例截断的情况，后续组提高到 512。数字、配置值、金丝雀只去除两端空白、Markdown 强调和句号。乘法题静态解析函数，要求返回两个形参的乘积。仅表示这四题的表现。","",
        "|服务|路径|上限|内容正确|正确且自然停止|总题|","|---|---|---:|---:|---:|---:|"]
    for name,r in data.items():
        for group,folder,desc in (("graded","answers",""),("first_graded","first_answers"," 首 token 交接")):
            trials=r[group]
            if not trials:continue
            if sorted(q["i"] for q in trials)!=[0,1,2,3]:raise ValueError("incomplete answers")
            for key in trials[0]["trials"]:
                summary.append(cell(link(root/name/folder/"summary.json",name+desc),key,trials[0]["cap"],sum(q["content"][key] for q in trials),sum(q["trials"][key] for q in trials),4))
    for name,info in data.items():
        d=root/name
        trial=d/"q4_chunks"/"audit.json"
        if not trial.is_file():continue
        from chunk_ab import assess
        a=assess(d,trial.parent)
        if load(trial)!=a:raise ValueError("stale first-token ablation")
        info["chunks"]=a
        summary+=["","## 第四题首 token 与 P 端分块","",
            f'{link(trial,name)} 使用相同的 {a["n"]:,} 个输入 token。每组单请求，P、D 均无本地前缀命中。P 端直连首 token 的 logprob 为 {a["producer"]:.6f}，D 端直连为 {a["direct"]:.6f}。分块上限为 0 时由服务调度器决定实际批长。',"",
            "|分块上限|P 实际批长|首 token logprob|与 P 直连的最大 Δ logp|与 D 直连的最大 Δ logp|与 D 文本及 token 一致|",
            "|---:|---|---:|---:|---:|---|"]
        for v in a["rows"]:
            summary.append(cell(v["chunk"]," + ".join(map(str,v["sizes"])),number(v["first"],6),
                number(v["producer"]["prefix_logp_max"],6),number(v["direct"]["prefix_logp_max"],6),"是" if v["direct"]["same"] else "否"))
        summary+=["","P 端在交接前已生成首 token。分块改变时，该位置的分数随之改变，不能将它归因于 D 端的状态搬运。此单题没有分离张量并行、内核形状和浮点累积各自的影响。"]
    from graph_audit import graph_table
    graph_table(summary,{name:v["paired_graph"] for name,v in data.items() if "paired_graph" in v},True)
    summary+=["","## 逐层核查","","35 token 短题记录各层输入输出、PLE、线性注意力、稀疏注意力和 MoE 内部可观察张量的逐行摘要。表中同 rank 比较以该 rank 的首个样本为准，跨 rank 比较以 rank 0 首个样本为准。","",
        "|服务|样本|rank|同 rank 差异数|相对 rank 0 差异数|首个差异层与张量|","|---|---:|---:|---:|---:|---|"]
    for name,r in data.items():
        for v in r["layers"]:
            e=v["first"]
            summary.append(cell(name,v["sample"],v["rank"],v["same_rank"],v["different"],str(e["layer"])+" / "+e["name"] if e else "—"))
    summary+=["","长轨迹读取同一会话三个位置的真实回放输入，取提示末位置在 40 层的输出与残差，以 FP64 计算相对 L2 差和范数比偏差。A/A 为连续两次直连热命中或连续两次桥接，A/B 另列冷、热前缀形状。形状列为末批起始 token 与实际批长。只对采样位置作判断。","",
        "|服务|提示长度|对照|形状 A / B|同形|首次差异层|峰值层|最大相对 L2|末层相对 L2|最大范数比偏差|生成一致|","|---|---:|---|---|---|---:|---:|---:|---:|---:|---|"]
    for name,r in data.items():
        for v in r["long"]:
            summary.append(cell(link(root/name/"trajectory/summary.json",name),v["n"],v["pair"].replace("__"," → ")," / ".join(map(str,v["shape"])),
                "是" if v["batch"] else "否",v["first"] if v["first"] is not None else "—",v["peak"] if v["rel"]>0 else "—",
                number(v["rel"],6),number(v["final"],6),number(v["norm"],6),"是" if v["logits"]["equal"] else "否"))
    (root/"NUMERIC.md").write_text("\n".join(summary)+"\n",encoding="utf8")
    (root/"numeric.json").write_text(json.dumps(data,indent=1,allow_nan=False),encoding="utf8")
    print(len(data),"numeric reports",sum(len(r["long"]) for r in data.values()),"trajectory pairs")

if __name__=="__main__":main(sys.argv[1:] or ["hgraph","harc","hcore","hacc","hfront","hfront2","hjoin","hroute","hfinal","heplb","dgate","hbalance","hbal64","mtp","hclean","hfp32"])
