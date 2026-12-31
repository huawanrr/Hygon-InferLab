from collections import defaultdict
import json
from pathlib import Path
from audit import pct
from report import root,load,link,number,rel
from precision import compare

def quality(folder,variant):
    pair=folder/f"parity_{variant}.json"
    isolated=folder/("isolated.json" if variant=="both" else f"quality_{variant}.json")
    multi=folder/f"multi_{variant}.json"
    report={}
    for k,f in [("isolated",isolated),("reused",pair),("multi",multi)]:
        if not f.is_file():continue
        raw=load(f)
        if k=="multi" and not raw.get("summary"):continue
        rows=raw["rows"] if k=="multi" else raw
        if len(rows)!=(8 if k=="multi" else 4):continue
        if any("pd" not in x or "ids" not in x["pd"] or "top5" not in x["pd"] for x in rows):continue
        observations=[]
        for x in rows:
            measured=compare(x["direct"],x["pd"])
            account=all(x["direct"]["usage"][n]==x["pd"]["usage"][n] for n in ("completion_tokens","prompt_tokens","total_tokens"))
            observations.append(dict(**measured,account=account))
        report[k]=dict(n=len(rows),path=rel(f),tokens=sum(x["equal"] for x in observations),
            passed=sum(x["strict"] and x["account"] for x in observations),top=sum(x["top"] for x in observations),
            max_equal_logprob=max((x["delta"] for x in observations if x["equal"]),default=None))
    return report

def score():
    groups=defaultdict(list)
    for path,e in load(root/"comparison.json").items():
        if not e["variant"] or e.get("policy")!="active" or "dual" not in e:continue
        val=e["metrics"]
        profile=Path(path).parts[0]
        f=root/path
        first=[r["ttft_s"] for r in load(f)["records"] if r["turn"]==0]
        groups[profile,e["variant"]].append(dict(path=path,threads=e.get("omp"),c=e["sessions"],span=e["span"],
            timing=e["qos_latency"],throughput=e["dual"]["higher"],matched=e.get("dualcanon",{}).get("higher"),matrix=e.get("dualm32",{}).get("higher"),
            first95=pct(first,95),rate=val["rate"],good_tps=val["good_tps"],follow=val["follow95"],tpot=val["tpot99"]))
    summary=[]
    for (profile,name),rows in sorted(groups.items()):
        counts={(r["c"],r["span"]) for r in rows}
        full={(16,0),(32,0),(16,60),(32,60)}<=counts
        q=quality(root/profile,name)
        def valid(r):return r["timing"] and r["throughput"] and r["threads"]=="1"
        passed=all(valid(r) for r in rows)
        measurement=full and passed
        quality_pass=all(k in q and q[k]["n"]==q[k]["passed"] for k in ("isolated","reused","multi"))
        summary.append(dict(profile=profile,variant=name,complete=full,workloads=len(counts),runs=len(rows),
            win=sum(r["throughput"] for r in rows),tails=sum(r["timing"] for r in rows),
            passed=sum(valid(r) for r in rows),timing_all=measurement,quality=q,precision=quality_pass,
            all_pass=measurement and quality_pass,all_canonical=measurement and all(r["matched"] for r in rows),all_matrix=measurement and all(r["matrix"] for r in rows),records=rows))
    return summary

def render():
    results=score()
    lines=["# 同一配置的验收结果","","按服务配置和路由策略合并开启物理驻留管理的测试。四档为同步和错峰各 16、32 路。吞吐通过要求达标数、达标请求/秒、达标 token/秒同时超过同机 OMP=1 原生双 TP4。尾延迟通过要求连续前缀首字 P95 <1.5 秒且全量 TPOT P99 <45 毫秒。计入首次执行等完整记录，重复运行单独计数。","","精度按独立四题、复用四题和连续八轮分别对照直连 D。严格通过要求文本、token ID、token 字符串及计数相同，选中 token 最大 logprob 差 ≤0.001。四档齐备、每次计时满足上述要求、三组严格校验都通过才记为全部通过。未测显示为横线。错峰指计划到达，实际峰值在[对照复核](COMPARISON.md)中。","","|服务/路由|负载覆盖|完整场次|胜过基线|尾延迟通过|同时通过|独立|复用|八轮|全部通过|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for e in results:
        label=e["profile"]+"/"+e["variant"]
        values=[link(root/e["records"][0]["path"],label),f'{e["workloads"]}/4',e["runs"],e["win"],e["tails"],e["passed"]]
        for k in ("isolated","reused","multi"):
            m=e["quality"].get(k)
            values.append(link(root/m["path"],f'{m["passed"]}/{m["n"]}') if m else "—")
        values+=["通过" if e["all_pass"] else "未通过" if e["complete"] else "未齐"]
        lines.append("|"+"|".join(map(str,values))+"|")
    lines.extend(["","## 分场复核","","|测试|首轮 P95 秒|续轮 P95 秒|TPOT P99 毫秒|达标率|达标 tok/s|吞吐通过|尾延迟通过|","|---|---:|---:|---:|---:|---:|---|---|"])
    yes=lambda flag:"是" if flag else "否"
    for e in results:
        for z in e["records"]:
            values=[link(root/z["path"],z["path"][:-5]),number(z["first95"],3),number(z["follow"],3),number(z["tpot"]),
                number(z["rate"])+"%",number(z["good_tps"]),yes(z["throughput"]),yes(z["timing"])]
            lines.append("|"+"|".join(values)+"|")
    (root/"SCORECARD.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"scorecard.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    print(len(results),"policies",sum(row["complete"] for row in results),"full",sum(row["all_pass"] for row in results),"complete pass")

if __name__=="__main__":render()
