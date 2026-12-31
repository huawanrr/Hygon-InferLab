import json
import sys
import statistics
from pathlib import Path
from report import root,load,rel,link,number

def profile_info(source):
    records=load(source)
    if not records or not all(e.get("total_kernel_ms") for e in records):return []
    rows=[]
    for r in records:
        groups=dict(r["group_ms"])
        total=r["total_kernel_ms"]
        if abs(total-sum(groups.values()))>1e-3:raise ValueError("unclassified time")
        rows.append(dict(total=total,**{k:groups.get(k,0) for k in ("qsa_sparse","qsa_mqa","fused_moe","allreduce","topk","_choose")}))
    return rows

def exact_choice(r):
    variants={k:v for k,v in r["groups"].items() if "median" in v}
    if not variants or "w2_n64" not in variants:raise ValueError("missing attention reference")
    ref=variants["w2_n64"]["median"]
    for k,v in variants.items():
        if (len(v["ms"])!=7 or any(x<=0 for x in v["ms"]) or v["median"]!=statistics.median(v["ms"])
            or abs(ref/v["median"]-v["speedup"])>1e-5 or v["divergent"]>v["size"]):raise ValueError(("bad attention timing",k))
    if variants["w2_n64"]["divergent"] or not variants["w2_n64"]["stable"]:raise ValueError("bad attention reference")
    equal={k:v for k,v in variants.items() if v["stable"] and not v["divergent"] and not v["max_diff"]}
    best=min(variants,key=lambda k:variants[k]["median"])
    safe=min(equal,key=lambda k:equal[k]["median"])
    return dict(tp=r["tp"],block=r["block"],rows=r["rows"],seq=r["seq"],baseline=ref,choice=safe,
        safe_speedup=equal[safe]["speedup"],best=best,speedup=variants[best]["speedup"],
        changed=variants[best]["divergent"],maximum=variants[best]["max_diff"],exact=list(equal))

def report():
    lines=["# 海光八卡预填热点与设备测试","","## 实际模型的前向热点","",
        "取 Torch Profiler 中各工作进程的设备事件，按内核名称归类。分母为该 rank 各设备事件耗时之和，可能含流间重叠。每个进程单列，不把四卡相加当作请求耗时。采集包含同步和写文件，采集请求不参加吞吐比较。","","|采样/rank|设备合计 毫秒|稀疏注意力|索引打分|融合专家|AllReduce|Top-K 及并列处理|","|---|---:|---:|---:|---:|---:|---:|"]
    evidence={}
    for p in sorted(root.glob("*/profile81??.json")):
        rows=profile_info(p)
        if not rows:continue
        evidence[rel(p)]=rows
        for i,r in enumerate(rows):
            cells=[link(p,p.parent.name+"/"+str(i)),number(r["total"])]
            cells.extend(number(x/r["total"]*100,2)+"%" for x in (r["qsa_sparse"],r["qsa_mqa"],r["fused_moe"],r["allreduce"],r["topk"]+r["_choose"]))
            lines.append("|"+"|".join(cells)+"|")
    for d in sorted(root.iterdir()):
        if not (d/"kernels.done").is_file():continue
        w=d/"window.json"
        if w.exists() and w.with_suffix(".done").exists():
            rows=load(w)
            if not rows or any(len(r["different"])!=4 or any(r["different"]) for r in rows):raise ValueError("unexpected QSA mismatch")
            lines.extend(["","## "+link(w,d.name+" 索引可见区间"),"",
                f"检查 {len(rows)} 组输入、每轮共 {sum(r['rows'] for r in rows):,} 行。随机值和全零并列分数均与全宽确定性结果逐位置核对，重复 4 次。包含已覆盖所有块、刚跨过 2,048、多个请求混排和失效请求槽。无须打分时列数记为 0。速度比为原全宽中位数除以裁剪后中位数。表内只列随机分数，明细含并列分数。","",
                "|页长|最大长度|行数|原始列|使用列|原始 毫秒|裁剪 毫秒|速度比|","|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for r in rows:
                if r["pattern"]!="random":continue
                values=[r[k] for k in ("page","n","rows","columns","trim")]+[number(r["ref"],3),number(r["opt"],3),number(r["speedup"])]
                lines.append("|"+"|".join(map(str,values))+"|")
        s=d/"sparse.json"
        if s.exists() and s.with_suffix(".done").is_file():
            variants=list(map(exact_choice,load(s)))
            evidence[rel(s)]=variants
            lines.extend(["","## "+link(s,d.name+" 稀疏注意力"),"",
                "以相同的 BF16 Q、分页 K/V、逻辑下标和请求映射交错测试。基线为原生预填内核的 2 个 wavefront、64 列。w 表示 wavefront 数，n 为列数，m 为填充后的查询头维度。每项 7 组，每组 4 次。逐值一致限定本次输入和重复，最快项的偏差单列。","",
                "|TP|页长|行数|键长|原始 毫秒|最快逐值一致|速度比|全组最快|速度比|不同元素数|最大偏差|","|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|"])
            for r in variants:
                cells=[r[k] for k in ("tp","block","rows","seq")]+[number(r["baseline"],3),r["choice"],number(r["safe_speedup"]),r["best"],number(r["speedup"]),r["changed"],number(r["maximum"],6)]
                lines.append("|"+"|".join(map(str,cells))+"|")
        p=d/"rows.json"
        if p.exists() and p.with_suffix(".done").is_file():
            rows=load(p)
            lines.extend(["","## "+link(p,d.name+" 相同查询在不同批量中的差异"),"",
                "对同一批查询取最后 n 行运行，与完整 1,056 行中对应的输出逐元素比较。各自重复验证是否稳定。输入为合成张量，这个实验只回答分块方式能否改变数值，无法独立定位某一道题。","",
                "|TP|页长|键长|相同批复算稳定|跨批有差的形状|总形状|最大偏差|","|---:|---:|---:|---:|---:|---:|---:|"])
            for key in sorted({(r["tp"],r["block"],r["length"]) for r in rows}):
                subset=[r for r in rows if (r["tp"],r["block"],r["length"])==key]
                cells=[*key,sum(r["stable"] for r in subset),sum(bool(r["affected"]) for r in subset),len(subset),number(max(r["max_abs"] for r in subset),6)]
                lines.append("|"+"|".join(map(str,cells))+"|")
        p=d/"picks.json"
        if p.is_file():
            rows=load(p)
            lines.extend(["","## "+link(p,d.name+" BF16 专家调参"),"",
                "直接调用镜像的 fused_experts_impl，用 8 路激活、隐层宽 2,048 的合成输入。TP 侧是 256 个局部专家、单分片宽 128。DP 侧是 64 个局部专家、单分片宽 512。先核对默认结果和重复，再用设备图交错计时。均匀和偏斜采样均逐值一致且速度比都 ≥1.08 才替换。下表只列入选项，完整文件含未替换项。","",
                "|角色|行数|逐值一致配置数|候选数|所选配置|均匀速度比|偏斜速度比|","|---|---:|---:|---:|---|---:|---:|"])
            for r in rows:
                if r["choice"]=="default":continue
                cells=[r[k] for k in ("role","m","exact","tested","choice")]+[number(r["gains"][k]) for k in ("uniform","skew")]
                lines.append("|"+"|".join(map(str,cells))+"|")
    (root/"KERNELS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"kernels_summary.json").write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding="utf8")
    print(len(evidence),"kernel reports")

if __name__=="__main__":report()
