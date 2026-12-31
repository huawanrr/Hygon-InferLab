import json
from collections import Counter
from report import root,load,link,number,rel
from audit import records
from sweep import series,validate_counts,KEYS
from decode_probe import valid_tokens
from trace_parts import events
from plot_inputs import sweeps
from device_trace import devices

def row(*values):
    return "|"+"|".join(map(str,values))+"|"

def counters_for(p):
    output=p.with_suffix(".verification.json")
    source=[p.with_suffix(".8101."+side) for side in ("before","after")]
    present=[s.is_file() for s in source]
    if any(present) and not all(present):raise ValueError("one-sided verification metrics")
    if all(present):
        before,after=[series(s.read_text(encoding="utf8")) for s in source]
        if not before or before.keys()!=after.keys():raise ValueError("metric series changed")
        proof=dict(samples=[before,after])
    elif output.is_file():
        proof=load(output)
        if "samples" not in proof:raise ValueError("missing series proof")
        before,after=proof["samples"]
        if not before or before.keys()!=after.keys():raise ValueError("cached series changed")
    else:raise ValueError("missing verification metrics")
    for label in before:
        a,b=validate_counts(before[label]),validate_counts(after[label])
        validate_counts({k:b[k]-a[k] for k in KEYS})
    def totals(z):return validate_counts({k:sum(r[k] for r in z.values()) for k in KEYS})
    a,b=totals(before),totals(after)
    stats=validate_counts({k:b[k]-a[k] for k in KEYS})
    report=dict(samples=[before,after],before=a,after=b,delta=stats)
    if output.is_file():
        if load(output)!=report:raise ValueError("changed metrics")
    else:output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    return stats

def capture(d):
    runs=[]
    for path in sorted(d.glob("ep_profile_*/device.json")):
        if not (path.parent/"done").exists():continue
        sample=load(path.parent/"probe.json")
        records=devices(path)
        if not 0<sample["n"]<=64:raise ValueError("empty EP4 probe")
        from ep_profile import validate
        expected=int(path.parent.name.rsplit("_",1)[1])
        warm=path.parent/"warmup.json"
        if warm.is_file():validate(load(warm),sample,expected)
        elif (sample["n"]!=expected or len(sample["rows"])!=expected or
                any(not valid_tokens(r["ids"]) for r in sample["rows"])):raise ValueError("invalid historical probe")
        hits=[r["hits"].get("EP4_assign",0) for r in records]
        ranks=[r["rank"] for r in records]
        if sorted(ranks)!=list(range(4)):raise ValueError("incomplete device proof")
        runs.append(dict(source=rel(path),rank=ranks,kernels=hits,concurrency=sample["n"],warmup=warm.is_file(),confirmed=warm.is_file() and all(hits)))
    return runs

def recoveries(ticks,limit):
    ranks={}
    for rank in range(4):
        seen=sorted((e for e in ticks if e["rank"]==rank),key=lambda r:r["step"])
        off=[e for e in seen if e["reason"]=="limit" and e["upper"]>limit and not e["enabled"]]
        on=[e for e in seen if off and e["step"]>off[0]["step"] and e["enabled"] and 0<e["upper"]<=limit]
        ranks[rank]=dict(off=off[0]["step"] if off else None,back=on[0]["step"] if on else None,
            active=any(not e["dummy"] and e["local"]>0 for e in on))
    complete=(all(v["back"] for v in ranks.values()) and any(v["active"] for v in ranks.values())
        and len({(v["off"],v["back"]) for v in ranks.values()})==1)
    return dict(complete=complete,ranks=ranks)

def grade(profile,observed,ep_live,metrics,gate):
    eplb=observed["enabled"] and observed["redistributed"]>0
    ep=bool(ep_live and observed["dispatch"])
    mtp=bool(metrics.get(KEYS[1],0)>0 and gate.get("True",0))
    dynamic=bool(mtp and metrics.get(KEYS[2],0)>0 and observed["dynamic"] and gate.get("False",0)
        and observed.get("cycle") and observed.get("pulse") and observed.get("cancel") and observed.get("four_ranks"))
    return dict(profile=profile,eplb=eplb,kernel=ep,mtp=mtp,dynamic=dynamic,complete=bool(profile=="mtp" and eplb and ep and dynamic))

HISTORICAL_COMMITS={"hfp32":"bf398027fb64bbc6d06ee03b6581cab1a57fd12e3b7727f1410d3d270820bff7"}

def historical_commits(d,commits):
    from hashlib import sha256
    manifest=d/"manifest.json"
    if d.name not in HISTORICAL_COMMITS or not manifest.is_file():return False
    digest=sha256(manifest.read_bytes())
    digest.update(json.dumps(commits,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    return digest.hexdigest()==HISTORICAL_COMMITS[d.name]

def transitions(d):
    from trace_parts import index
    pairs={}
    repeated=set()
    for label in ("first_idle","state_replay"):
        p=d/(label+".json")
        rows=load(p)
        src=[json.loads(line) for line in p.with_suffix(".jsonl").read_bytes().splitlines()]
        if (len(rows)!=16 or len(src)!=16 or {(r["i"],r["turn"]) for r in rows}!={(i,t) for i in range(4) for t in range(4)}
            or any(any(y.get(k)!=v for k,v in x.items()) for x,y in zip(src,rows))):raise ValueError("missing canary")
        for r in rows:
            if (r["tid"] in pairs or r["stage"]!=("B1","B2","B4","B5")[r["i"]] or not valid_tokens(r["ids"],len(r["ids"]))
                or not r["ids"] or r["answer"].strip()!="X-HGU-"+str(1410+r["i"])):raise ValueError("wrong canary")
            pairs[r["tid"]]=r
            if label=="state_replay":repeated.add(r["tid"])
    if len({r["sid"] for r in pairs.values()})!=8:raise ValueError("canary session reuse")
    commits=[]
    def selected():
        for e in events(d):
            if e["kind"]=="draft_commit":commits.append(e)
            if e["kind"] in ("D_in","D_out","D_rank_batch","D_hit","D_alloc","router","draft_commit"):yield e
    g,routes=index(selected())
    historical=historical_commits(d,commits)
    covered=set()
    second=[]
    def steps(tid):
        t=g[tid]
        rank=t["D_rank_batch"][0]["rank"]
        for e in t["draft_commit"]:
            if e.get("attribution")!="complete" and not (historical and "attribution" not in e):continue
            if (e["tid"]==[tid] and e["rank"]==rank
                and e["reason"]=="join" and e["n"]==e["drafts"]==1
                and t["D_in"][0]["stamp"]<=e["stamp"]<=t["D_out"][-1]["stamp"]):
                yield (rank,e["step"])
    for tid,r in pairs.items():
        t=g[tid]
        if routes[r["sid"],r["turn"]]["tid"]!=tid:raise ValueError("canary identity")
        if r["turn"]==1:
            if not (0<r["local"]==t["D_hit"][-1]["local"] and 0<r["external"]==t["D_alloc"][0]["external"]
                    and r["local"]+r["external"]==r["n"]):raise ValueError("missing local or transferred pages")
            second.append(r["local"])
        if tid in repeated:covered.update(steps(tid))
    ranks={rank for rank,step in covered}
    smoke=set()
    c4=d/"first"/"c4.parts.json"
    if c4.is_file() and (d/"front_smoke.done").is_file():
        rows=load(c4)["records"]
        if len(rows)!=32 or len({v["tid"] for v in rows})!=32:raise ValueError("invalid smoke window")
        for row in rows:
            if row["path"]!="first" or row["d_tail"]!=1 or row["tid"] in pairs:raise ValueError("unexpected smoke route")
            smoke.update(steps(row["tid"]))
    return dict(exact=len(pairs),covered=sorted(covered),local=second,ranks=sorted(ranks),
        smoke_ranks=sorted({r for r,_ in smoke}),complete=ranks==set(range(4)))

def replay_evidence(path,raw,profile,current,kernel,cycle,metrics,gate,probes):
    from audit import good
    summary=load(path.with_suffix(".audit.json"))
    ok=sum(good(r) for r in raw)
    if (len(raw)!=summary["n"] or summary["n"]!=282 or summary["sessions"]!=8 or summary["ok"]!=ok
        or len({r["event"]["session_id"] for r in raw})!=8 or len({(r["event"]["session_id"],r["event"]["turn"]) for r in raw})!=282):
        raise ValueError("inconsistent long replay totals")
    in_run=dict(both_states=bool(gate.get("True",0) and gate.get("False",0)),
        cycle=cycle["complete"],proposals=metrics.get(KEYS[1],0),accepted=metrics.get(KEYS[2],0))
    flags=grade(profile,dict(current,cycle=cycle["complete"],**probes),kernel,metrics,gate)
    flags["complete"]=bool(flags["complete"] and ok>0 and all(in_run.values()))
    return dict(n=len(raw),ok=ok,gate=dict(gate),metrics=metrics,proof=flags,in_run=in_run,probes=probes,recovery=cycle)

def audit(d,b):
    current=b["observed"]
    captures=capture(d)
    profile=load(d/"manifest.json")["env"].get("BW_HET_PROFILE")
    if profile not in ("balance","mtp"):raise ValueError(profile)
    ticks=[ev for ev in events(d) if ev["kind"] in ("draft_gate","draft_forward")]
    limit=int(load(d/"manifest.json")["env"].get("BW_VERIFY_LIMIT","0"))
    pulse=d/"gate_pulse"/"audit.json"
    verified=False
    cancel=None
    cancelled=d/"gate_cancel"/"clients.json"
    if cancelled.is_file():
        from gate_abort import verify
        cancel=json.loads(json.dumps(verify(d,cancelled),allow_nan=False))
        if cancel!=load(cancelled.with_name("audit.json")):raise ValueError("stale cancellation proof")
    if pulse.is_file():
        from gate_probe import audit as probe
        evidence=load(pulse)
        if not (pulse.parent/"done").is_file() or evidence!=probe(d,pulse.parent,publish=False):raise ValueError("stale pressure proof")
        verified=evidence["passed"]
    native=load(d/"manifest.json")["env"].get("BW_MTP_JOIN")=="1"
    tested=transitions(d) if native and verified and ((d/"front_tier.done").is_file() or any(d.glob("long*.done"))) else None
    jobs={}
    for p in sorted(d.glob("long*.tier.json")):
        path=p.with_name(p.name.removesuffix(".tier.json")+".jsonl")
        tier=load(p)
        if tier["stage"]!="B5" or not path.with_suffix(".done").exists():continue
        raw=list(records(path).values())
        if len(tier["rows"])!=len(raw):raise ValueError("invalid replay count")
        start=min(r["start"] for r in raw)
        stop=max(r["stop"] for r in raw)
        scope=[e for e in ticks if start<=e["stamp"]<=stop]
        gate=Counter(str(e["enable"]) for e in scope if e["kind"]=="draft_gate")
        cycle=recoveries([e for e in scope if e["kind"]=="draft_forward"],limit)
        metrics=counters_for(path) if profile=="mtp" else {}
        probes=dict(pulse=verified,four_ranks=bool(tested and tested["complete"]),cancel=bool(cancel and cancel.get("passed")))
        jobs[path.stem]=replay_evidence(path,raw,profile,current,any(r["confirmed"] for r in captures),cycle,metrics,gate,probes)
    return dict(maps=current["maps"],redistributed=current["redistributed"],ep_shapes=current["dispatch"],captures=captures,
        pulse=load(pulse) if verified else None,transitions=tested,cancellation=cancel,observed_gate=current["gate"],limit=load(d/"manifest.json")["env"].get("BW_VERIFY_LIMIT"),profile=profile,jobs=jobs)

def main():
    bridge=load(root/"bridge.json")
    lines=["# 专家均衡、解码算子与推测验证","","每个部署先检查真实专家归属。设备采样按文件名中的 dp 和 ep 编号交叉核验，要求 0–3 各一份且文件摘要各不相同。旧 heplb 的缺失编号通过[原始文件索引](heplb/ep_profile_8/rank_index.json)复核。旧 heplb 没有留存预热输出，表中列出历史内核数，但排除在完整组合认证之外。长测期间的决策和实际验证量单列。相同服务中探针的执行与长测计时分开。门控位于草稿模型入口。各 rank 统一决定是否运行提议，跳过时只推进已核验请求需要的 KV，在调度器取用前删除占位值。历史不完整时拒绝提议。dgate 只完成局部压力与取消探针，跨轮保留检查未通过，未纳入长测。","","|部署|专家快照组数|跨卡迁移槽位峰值|触发的分派形状|独立采样中四卡定制内核调用次数|验证阈值|","|---|---:|---:|---|---|---:|"]
    jobs=[]
    data={}
    for name,b in bridge.items():
        d=root/name
        if not (d/"manifest.json").is_file():continue
        if load(d/"manifest.json")["env"].get("BW_HET_PROFILE") not in ("balance","mtp"):continue
        info=audit(d,b)
        data[name]=info
        lines.append(row(link(d/"runtime.json",name),info["maps"],info["redistributed"],", ".join(map(str,info["ep_shapes"])) or "—",
            " / ".join(link(root/r["source"],"c"+str(r["concurrency"])+" · "+", ".join(map(str,r["kernels"]))) for r in info["captures"]) or "—",info["limit"] or "—"))
        for k,v in info["jobs"].items():
            g=v["gate"]
            m=v["metrics"]
            flags=v["proof"]
            verified=[k for k,label in (("均衡","eplb"),("算子","kernel"),("验证","mtp"),("动态","dynamic")) if flags[label]]
            jobs.append(row(link(d/(k+".tier.json"),name+"/"+k),f'{v["ok"]}/{v["n"]}',g.get("True",0),g.get("False",0),m.get(KEYS[1],"—"),m.get(KEYS[2],"—"),
                "、".join(verified) or "—","完整" if flags["complete"] else "部分"))
    lines+=["","## 长回放中的验证","","分派形状按服务生命周期的调用记录去重，可能包含构图。定制内核的执行另需同一部署的四卡实际设备记录。门控在切换和每 50 步采样，开关列是事件数。验证和接受列来自 D 服务计数器的前后差。压力、取消和第二批四卡状态提交只用于小测准入，长测须在自身窗口另有门控切换、恢复、验证与接受证据。完整组合不代表通过全部时延或精度要求。","","|回放|实际达标|开|关|验证 token|接受 token|观察到的能力|B6|","|---|---:|---:|---:|---:|---:|---|---|"]+jobs
    lines+=["","## 固定解码负载","","每档预热一次，测三次。每个请求返回 48 个 token，按 rank 轮转。吞吐取三次的中位数，P99 汇总该档全部请求。倍率为本组吞吐除以同并发 hbal64 吞吐。hbal64、mtp 和 hclean 都是每卡 64 个本地专家槽位，分别关闭 MTP、设阈值 32 和设阈值 1。阈值 32 在本组中近似常开，遇到不具备历史证明的请求仍会拒绝推测。mtp_repeat 在相同服务内单独复测，不替换首场。hbalance 含额外冗余槽位，单独列出。","","|部署|并发|总 tok/s|相对无 MTP|TPOT P99 毫秒|提交验证 token|接受 token|接受率|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    extra=[]
    for name,entry in data.items():
        for key,label in (("pulse","4 卡均承压"),("cancellation","1 卡承压并断开客户端")):
            rec=entry.get(key)
            if not rec:continue
            counts=rec["after"] if key=="pulse" else rec["post"]
            steps=rec["steps"]["0"] if key=="cancellation" else [rec["ranks"]["0"]["over"][0],rec["ranks"]["0"]["resume"][0]]
            extra.append(row(name,label,*steps,int(counts[KEYS[1]]),int(counts[KEYS[2]]),number(100*counts[KEYS[2]]/counts[KEYS[1]],1)+"%"))
    measurements=sweeps()
    for name,entry in measurements.items():
        for c,r in sorted(entry["stats"].items(),key=lambda a:int(a[0])):
            ref=measurements.get("hbal64",{}).get("stats",{}).get(c)
            ratio=None if not ref or name not in ("hbal64","mtp","mtp_repeat","hclean") else r["tps"]/ref["tps"]
            lines.append(row(link(root/entry["source"],name),c,number(r["tps"]),number(ratio,3),number(r["tpot99"]),
                int(r["metrics"][KEYS[1]]),int(r["metrics"][KEYS[2]]),number(r["acceptance"]*100,1)+"%" if r["acceptance"] is not None else "—"))
    for name,entry in data.items():
        proof=entry["transitions"]
        if proof:
            lines+=["",f'{name} 的两批四会话回归共 {proof["exact"]} 次，输出均与目标全文一致。八次首个续轮本地复用 {min(proof["local"]):,}–{max(proof["local"]):,} token。第二批中，能够按传输 ID、卡号和时间逐项核对的单请求提交有 {len(proof["covered"])} 步，进程编号为 {proof["ranks"]}。独立 4 路小测的进程编号为 {proof["smoke_ranks"]}，不合并计算。旧日志未记录提交 ID 时无法证明归属。这项统计不含首批启动探针，专家搬迁的先后顺序另行检查。这里只统计调用，未单独读取设备端每一步的接受数。']
    if extra:
        lines+=["","## 超限和中止恢复","","步骤编号取部署内四卡一致的决策步。验证与接受按突发结束或客户端断开后至常驻请求结束之间的计数差统计。单卡承压时其余 3 卡空闲，复核恢复当步的查询宽度为 1，忙卡命中完整图。","","|部署|负载|关断步|恢复步|恢复后验证|恢复后接受|接受率|","|---|---|---:|---:|---:|---:|---:|"]+extra
    (root/"STACK.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"stack.json").write_text(json.dumps(data,indent=1,allow_nan=False),encoding="utf8")
    print("extensions",len(data),"long replays",len(jobs),"sweeps",len(measurements))

if __name__=="__main__":main()
