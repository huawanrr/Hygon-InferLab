from pathlib import Path
import json
from run_live_agent_bench import percentile

root=Path(__file__).resolve().parents[1]/"results"/"four"

def row(path):
    obj=json.loads(path.read_text(encoding="utf8"))
    s=obj["summary"]
    cfg=s["settings"]
    r=obj["records"]
    c=cfg["num_sessions"]
    assert cfg["model"]=="Qwen4-35B-A3B" and cfg["turns"]==8 and cfg["seed"]==42
    assert s["failed"]==0 and len(r)==s["succeeded"]==8*c
    assert {(v["session"],v["turn"]) for v in r}=={(i,j) for i in range(c) for j in range(8)}
    follow=[v["ttft_s"] for v in r if v["turn"] and not v["is_break"]]
    ok=sum(v["ttft_s"]<2 and v["tpot_s"] is not None and v["tpot_s"]<.05 for v in r)
    p95=percentile(follow,95)
    p99=s["tpot_p99_ms"]
    assert abs(s["slo_req_per_s"]-ok/s["wall_s"])<.001
    return dict(name=path.parents[1].name,mode=path.parent.name,c=c,n=len(r),ok=ok,good=s["slo_req_per_s"],tps=s["output_tok_per_s"],p95=p95,p99=p99,hit=s["prefix_cache_hit_rate"],tail=p95<1.5 and p99<45)

def report():
    rows=[row(p) for p in sorted(root.glob("*/*/c*.json")) if p.stem[1:].isdigit()]
    source=Path(__file__).with_name("recorded.json")
    missing=[]
    if source.exists() and (root/"cap96/bypass/c32.json").exists():
        for item in json.loads(source.read_text(encoding="utf8")):
            if not any((r["name"],r["mode"],r["c"])==(item["name"],item["mode"],item["c"]) for r in rows):
                missing.append(item)
    rows.extend(missing)
    lines=["# 海光四卡实测","",f"共 {len(rows)} 档，{sum(r['n'] for r in rows)} 条请求。每档单次，仅统计完整压测。","",
    "单条达标为 TTFT < 2 秒且 TPOT < 50 毫秒。尾延迟通过要求连续前缀轮 TTFT P95 < 1.5 秒且全量 TPOT P99 < 45 毫秒。替换还需同负载的达标数和达标吞吐都高于双 TP2，精度单列。错峰使用指数间隔，标注会话总数。","",
    "|部署|到达|会话|达标|达标 req/s|输出 tok/s|续轮 P95 秒|TPOT P99 毫秒|本地命中|尾延迟|超过双 TP2 两项|",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in sorted(rows,key=lambda x:(x["mode"],x["c"],x["name"])):
        b=next((b for b in rows if b["name"]==("dual96" if r["name"] in ("cap96","dual96") else "dual") and b["mode"]==("burst" if r["mode"]=="bypass" else r["mode"]) and b["c"]==r["c"]),None)
        verdict="—" if b is None or b is r else ("是" if r["ok"]>b["ok"] and r["good"]>b["good"] else "否")
        lines.append("|{name}|{mode}|{c}|{ok}/{n}|{good}|{tps}|{p95}|{p99}|{hit:.2%}|".format(**r)+("通过" if r["tail"] else "未过")+"|"+verdict+"|")
    from parts import sections,legend
    lines[4:4]=[legend,""]
    if missing:
        lines.insert(4,f"dual96 {', '.join(str(x['c']) for x in missing)} 会话来自远端终端汇总转录，缺少逐请求 JSON。其余 {len(rows)-len(missing)} 档有本地原始数据。补齐文件后优先从原始记录计算。")
        lines.insert(5,"")
    lines.extend(sections(root))
    lines.extend(["","## 输出复核","","相同文本、token ID 及最大逐 token logprob 绝对差 ≤ 0.001 才算严格通过。quality 为两遍各自跨题共享缓存盐，isolated 为每题每次单独隔离缓存。",""])
    for f in sorted(root.glob("*/*.json")):
        if f.name.startswith(("quality_","isolated_","parity")):
            data=json.loads(f.read_text(encoding="utf8"))
            n=sum(bool(x.get("match",x.get("equal"))) for x in data)
            lines.append(f"- {f.relative_to(root).as_posix()} 文本与 token 一致 {n}/4，严格通过 {sum(x['passed'] for x in data)}/4，已测 {len(data)} 题")
    (root/"SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(rows),sum(x["n"] for x in rows))
if __name__=="__main__":
    report()
