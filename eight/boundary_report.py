import json
from boundary_check import compare_states
from report import load,root,rel,link,number
from precision import compare

def inspect(path):
    raw=load(path)
    ref={"short":35,"q4":10368,"agent":4334}
    if set(raw)!=set(ref):raise ValueError("missing probes")
    items={}
    for key,n in ref.items():
        group=raw[key]
        if set(group)!={"base","repeat","aligned","tail1","again"}:raise ValueError("missing control")
        if len({v["input_hash"] for v in group.values()})!=1:raise ValueError("different input")
        base=load(path.parent/(key+".base.D.json"))["records"]
        items[key]={}
        for label,v in group.items():
            if v["result"]["usage"]["prompt_tokens"]!=n:raise ValueError("prompt shape")
            score=compare(group["base"]["result"],v["result"])
            if score["strict"]!=v["quality"]["passed"]:raise ValueError("verdict mismatch")
            final=str(n-1)
            output={}
            for side,points in v["points"].items():
                data=load(path.parent/(key+"."+label+"."+side+".json"))["records"]
                if set(map(int,data))!=set(points):raise ValueError("missing slices")
                for k,b in data.items():
                    older=base[k]
                    x=compare_states(older,b)
                    if x!=v["states"][side][k]:raise ValueError("summary mismatch")
                    output[side+"."+k]=x
            items[key][label]=dict(states=output,score=score,cut=v["cut"],n=n)
    return items

def first(a):
    if a is None:return "—"
    if not a["first"]:return "相同"
    v=a["first_numeric"] or a["first"]
    note=" ".join([str(v["layer"]),v["name"]])
    if "changes" in v:note+=f' ({v["changes"]})'
    return note

def main():
    lines=["# 真实输入的层间对照","","此处单独禁用图捕获与编译，按顺序逐一请求。记录 TP rank 0 的 40 个解码器层，抽取同一绝对位置的输入、PLE、线性或稀疏注意力、专家与层输出。每份记录保留各张量的形状、类型与摘要。D 进程另用内存中的直连参考向量核对不等元素数量和相对误差。没有保存原始激活向量。","","以每题第一次 D 直连为参考，repeat 与 again 位于两次跨池请求前后。P 末位置与 D 参考的相同前缀位置比较，D 入口和提示末位置分别比较。位置和层号从 0 开始，括号为有差元素个数。表中只列观测到的首处差异。若首处为某个模块的输入，差异可能来自上游未观察的步骤。此实验用于定位，不能直接代替图模式的精度和性能测试。","","|实验|输入|方式|P 最后一行|D 接手位置|D 最早一行|D 提示最后一行|文本及 ID|已选最大差|","|---|---|---|---|---:|---|---|---|---:|"]
    results={}
    for path in sorted(root.glob("*/*/complete")):
        f=path.parent/"summary.json"
        if not (path.parent/"q4.base.D.json").is_file():continue
        data=inspect(f)
        results[rel(f)]=data
        for key,controls in data.items():
            for label,row in controls.items():
                if label=="base":continue
                states=row["states"]
                score=row["score"]
                p=next((v for k,v in states.items() if k.startswith("P.")),None)
                entry=states.get("D."+str(row["cut"])) if row["cut"] else None
                final=states["D."+str(row["n"]-1)]
                fields=[link(f,rel(path.parent)),key,label,first(p),row["cut"],first(entry),first(final),"同" if score["equal"] else "异",number(score["delta"],6)]
                lines.append("|"+"|".join(map(str,fields))+"|")
    if results:
        (root/"BOUNDARY.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        (root/"boundary.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    print(len(results),"boundary suites")

if __name__=="__main__":main()
