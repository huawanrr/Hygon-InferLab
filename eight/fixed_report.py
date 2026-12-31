import json
from pathlib import Path
import statistics
from report import load,link,root,rel,number

def inspect(r):
    names=set(r["accuracy"])
    keys=[x["n"] for x in r["groups"]]
    if keys!=[1,4,8,16,32,64,96,123,256,336,512,513,528,1056] or len(r["ref_rows"])!=10:raise ValueError("missing group")
    by_name={}
    for m in r["accuracy"]:
        accuracy=r["accuracy"][m]
        if accuracy["elements"]!=10*256*16//r["tp"]:raise ValueError("reference coverage")
        perf={}
        diffs=0
        native=0
        for g in r["groups"]:
            if set(g["stats"])!=names:raise ValueError("missing method")
            z=g["stats"][m]
            base=g["stats"]["native"]["median"]
            if len(z["ms"])!=5 or statistics.median(z["ms"])!=z["median"] or any(t<=0 for t in z["ms"]):
                raise ValueError("bad timing")
            if z["self_reference"]["values"]!=g["n"]*256*16//r["tp"]:raise ValueError("bad size")
            perf[g["n"]]=dict(ms=z["median"],ratio=base/z["median"])
            diffs+=bool(z["self_reference"]["affected"])
            native+=bool(z["native"]["affected"])
        by_name[m]=dict(self_diff=diffs,native_diff=native,times=perf,**accuracy)
    return by_name

def main():
    lines=["# 固定归约方式复核","","复用部署镜像中相同的 QSA 稀疏注意力内核。每组输入有 1,056 行，使用后缀切片重测 14 个行数，比较相同行的结果。每个行数交错计时 5 组，每组运行 4 次。随机映射物理页，保持所有方法的查询、索引和 K/V 一致。取 10 行用 CPU 双精度重新计算完整 softmax 加权和，报告相对 L2 误差。未把误差小等同于逐值相同。","","native 为镜像按批量自动分块，aligned 为原始头宽、64 列、4 个 wavefront 并且不拆分归约。matrix 后的数值代表列宽，此组将查询头填充到 16、按固定顺序做矩阵运算。速度比为原生中位数除以候选中位数，包含内核启动。","","|样本|TP|页|键长|内核|跨批有差/14|与原生有差/14|相对 L2|最大误差|单行 毫秒|16 行速度比|336 行速度比|1,056 行速度比|","|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats={}
    for marker in sorted(root.glob("*/fixed.done")):
        for done in sorted(marker.parent.glob("*.done")):
            if done==marker:continue
            f=done.with_suffix(".json")
            r=load(f)
            measurements=inspect(r)
            stats[rel(f)]=measurements
            for k,z in measurements.items():
                t=z["times"]
                cells=[link(f,f.stem),r["tp"],r["block"],r["length"],k,z["self_diff"],z["native_diff"],
                    number(z["relative_l2"],6),number(z["max_abs"],6),number(t[1]["ms"],4)]
                cells.extend(number(t[n]["ratio"]) for n in (16,336,1056))
                lines.append("|"+"|".join(map(str,cells))+"|")
    if stats:
        (root/"FIXED.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        (root/"fixed_summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(len(stats),"fixed geometry sets")

if __name__=="__main__":main()
