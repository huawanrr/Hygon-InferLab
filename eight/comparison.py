import hashlib
import json
import sys
from random import Random
from collections import defaultdict
from pathlib import Path
from audit import short,pct
from report import root,rel,load,link,number
sys.path.insert(0,str(root.parents[1]/"four"))
from run_live_agent_bench import build_sessions

def rebuild(cfg):
    rows=build_sessions(cfg["num_sessions"],cfg["turns"],cfg["base_chars"],cfg["turn_chars"],cfg["prefix_break_prob"],cfg["seed"])
    rng=Random(cfg["seed"]+113)
    span=cfg["arrival_span"]
    at=0.
    destination={}
    for i,batch in enumerate(rows):
        if i and span:at+=rng.expovariate(len(rows)/span)
        for x in batch:
            destination[i,x["turn"]]=(x["is_break"],at,hashlib.sha256(x["prompt"].encode()).hexdigest())
    return destination

def evaluate(path):
    values=load(path)
    s=values["summary"]
    cfg=s["settings"]
    expected=rebuild(cfg)
    metrics=short(path)
    clients=set()
    concurrent=[]
    requests=defaultdict(dict)
    slip=[]
    signature=[]
    output={}
    observed=0
    for r in values["records"]:
        key=r["session"],r["turn"]
        changed,at,fingerprint=expected[key]
        if r["is_break"]!=changed or abs(r["arrival_s"]-at)>1e-7:raise ValueError(("arrival",path,key))
        if "prompt_sha256" in r:
            if r["prompt_sha256"]!=fingerprint:raise ValueError(("prompt",path,key))
            if not r.get("reply_sha256"):raise ValueError(("reply",path,key))
            observed+=1
            output[key]=r["reply_sha256"]
        if abs(r["total_s"]-r["ttft_s"]-r["tpot_s"]*(r["completion_tokens"]-1))>1e-6:raise ValueError(("latency identity",path,key))
        if "sent_s" in r:
            start=r["sent_s"]
            end=start+r["total_s"]
            if start<at-.003 or end>s["wall_s"]+.002:raise ValueError(("bounds",path,key,start,at,end))
            if r["turn"]==0:slip.append(start-at)
            concurrent.extend([(start,1),(end,-1)])
            requests[key[0]][key[1]]=(start,end)
        clients.add(key[0])
        signature.append((key,changed,round(at,7),fingerprint,r["prompt_tokens"]))
    peak=None
    avg=None
    if concurrent:
        active=0
        peak=0
        for _,n in sorted(concurrent):
            active+=n
            peak=max(peak,active)
        if active or peak>cfg["concurrency"] or len(concurrent)!=2*metrics["n"]:raise ValueError(("bad concurrency",path))
        avg=sum(r["total_s"] for r in values["records"])/s["wall_s"]
        for rows in requests.values():
            if any(rows[t][0]+1e-5<rows[t-1][1] for t in range(1,len(rows))):raise ValueError(("overlapping session",path))
    if observed not in (0,metrics["n"]):raise ValueError(("mixed evidence",path))
    sig=(cfg["model"],cfg["max_tokens"],cfg["seed"],cfg["concurrency"],cfg["arrival_span"],tuple(sorted(signature)))
    measured=dict(n=metrics["n"],hashes=observed,peak=peak,average=avg,start_lag_p95=pct(slip,95),
                  span=cfg["arrival_span"],last_arrival=max(x[1] for x in expected.values()),
                  omp=load(path.parents[1]/"manifest.json")["env"].get("OMP_NUM_THREADS") if (path.parents[1]/"manifest.json").is_file() else None,
                  policy=s.get("policy"),variant=cfg.get("variant"),sessions=len(clients),metrics=metrics,
                  qos_latency=metrics["follow95"]<1.5 and metrics["tpot99"]<45)
    return measured,sig,output

def baseline_compare(m,base,replies,base_replies):
    scores=m["metrics"]
    control=base["metrics"]
    keys=("ok","good_rps","good_tps")
    return dict(gain={k:scores[k]-control[k] for k in keys},higher=all(scores[k]>control[k] for k in keys),
                reply_overlap=sum(v==base_replies[k] for k,v in replies.items()) if replies and base_replies else None)

def main():
    rows={}
    for path in sorted(root.glob("*/*/c*.json")):
        if not path.stem[1:].isdigit() or load(path)["summary"]["failed"]:continue
        rows[path]=evaluate(path)
    lines=["# 同一负载下的基线比较","","从种子、提示生成参数和客户端代码重建每轮提示与发送计划。新客户端逐条保存输入和回复摘要，旧记录只核对生成参数、请求序号、输入长度与计划到达时间。峰值和平均并发均指客户端实际发出而尚未结束的请求。错峰列的 60 秒是计算指数到达速率的参数。每行对应一次独立运行。","","达标数差和达标吞吐差均为该行减基线。双 TP4 原生配置沿用本轮 OMP=1 计时。另列采用确定性 QSA 选取的双 TP4 对照和采用相同索引与 matrix32 的双 TP4 对照。比较通过需要达标数、每秒达标请求、每秒达标 token 均严格提高。时延通过要求连续前缀首字 P95 <1.5 秒且全量 TPOT P99 <45 毫秒。精度另验。","","|路径|摘要核对|最后计划到达 秒|首轮提交偏差 P95 毫秒|实际峰值|平均在途|达标数差|达标 tok/s 差|超过原生|超过确定性|超过 matrix32|时延|","|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
    result={}
    for path,(info,sig,replies) in rows.items():
        if info["sessions"] not in (16,32):continue
        for name in ("dual","dualcanon","dualm32"):
            baseline=root/name/("gap" if info["span"] else "burst")/path.name
            if baseline not in rows or path==baseline:continue
            base,bkey,old=rows[baseline]
            if bkey!=sig:raise ValueError(("unpaired",rel(path),name))
            info[name]=baseline_compare(info,base,replies,old)
        result[rel(path)]=info
        delta=info.get("dual",{}).get("gain",{})
        def yes(x):return "—" if x is None else "是" if x else "否"
        cells=[link(path,rel(path)[:-5]),f'{info["hashes"]}/{info["n"]}' if info["hashes"] else "未采集",number(info["last_arrival"]),
            number(1000*info["start_lag_p95"] if info["start_lag_p95"] is not None else None,3),
            info["peak"] or "—",number(info["average"]),delta.get("ok","—"),number(delta.get("good_tps")),
            yes(info.get("dual",{}).get("higher")),yes(info.get("dualcanon",{}).get("higher")),yes(info.get("dualm32",{}).get("higher")),yes(info["qos_latency"])]
        lines.append("|"+"|".join(map(str,cells))+"|")
    (root/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    (root/"COMPARISON.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(result),"measured",sum(r["hashes"] for r in result.values()),"prompt hashes matched")

if __name__=="__main__":main()
