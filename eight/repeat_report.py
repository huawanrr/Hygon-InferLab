import json
from report import root,load,rel,link,number
from repeats import summarize

def main():
    output={}
    lines=["# 独立缓存与重复命中","","对每题采用 3 条路径交错测试。fresh 每次 D 直连新建缓存盐，hit 在首次建缓存后对同一盐再次直连，pd 为每次新建盐的跨池请求。按 D 端第一批实际位置统计起点。比较同一路径的全部两两组合，严格要求完整文本和每个 token 相同且已选概率对数差不超过 0.001。配对共享样本，计数只反映本次复算。","","|试验|输入|提示长度|路径|起点与次数|生成次数|不同输出数|相同全文及 ID|严格|首位前五同序|最大同文差|","|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for p in sorted(root.glob("*/repeat*.json")):
        if not p.with_suffix(".done").exists():continue
        raw=load(p)
        if not isinstance(raw,dict) or "summary" not in raw or "rows" not in raw:continue
        if not raw["rows"] or "offset" not in raw["rows"][0]:continue
        z=summarize(raw["rows"])
        if raw["summary"]!=z:raise ValueError(("repeat mismatch",p))
        output[rel(p)]=z
        for key,items in z.items():
            for route,m in items.items():
                if route=="prime":continue
                desc="，".join(f"{k}×{v}" for k,v in m["offsets"].items())
                cells=[link(p,rel(p)[:-5]),key,m["prompt"],route,desc,m["samples"],m["unique"]]
                cells.extend(f'{m[k]}/{m["pairs"]}' for k in ("same","strict","top"))
                cells.append(number(m["max_delta"],6))
                lines.append("|"+"|".join(map(str,cells))+"|")
    if output:
        (root/"REPEATS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        (root/"repeat_summary.json").write_text(json.dumps(output,indent=2,allow_nan=False),encoding="utf8")
    print(len(output),"serial repeat groups")

if __name__=="__main__":main()
