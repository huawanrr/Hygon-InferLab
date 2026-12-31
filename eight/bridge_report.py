import json
import re
import sys
from collections import Counter
from hashlib import sha256
from report import root,link,number,load
from hetero_report import analyze
from trace_parts import events

def signature(p):
    return sha256(p.read_bytes()).hexdigest() if p.exists() else None

def shapes(text,pattern):
    return sorted([list(map(int,row)) for row in re.findall(pattern,text)])

def observed(d):
    file=d/"runtime.json"
    manifest=d/"manifest.json"
    p=(d/"8100.log").read_text(encoding="utf8",errors="replace")
    s=(d/"8101.log").read_text(encoding="utf8",errors="replace")
    if "BW_HET_LAYOUT " not in s:
        if not file.exists():return None
        v=load(file)
        if v["manifest"]!=signature(manifest):raise ValueError("changed manifest")
        return v
    layouts={}
    for a,text in (("p",p),("d",s)):
        rows=re.findall(r"BW_HET_LAYOUT (\d+) \[([\d, ]+)\] (\d+)",text)
        layouts[a]=[dict(rank=int(j),blocks=list(map(int,b.split(","))),bytes=int(u)) for j,b,u in sorted(rows)]
        layouts[a+"_windows"]=shapes(text,r"BW_QSA_WINDOW (\d+) (\d+) (\d+) (\d+) True")
    shards=shapes(s,r"BW_PLE_PART (\d+) (\d+) (\d+) (\d+)")
    peers=shapes(s,r"BW_PLE_PEERS_OK (\d+) (\d+) (\d+) (\d+)")
    data=dict(manifest=signature(manifest),layouts=layouts,shards=shards,peers=peers,
        async_bridge=sorted(map(int,re.findall(r"BW_BRIDGE_ASYNC (\d+)",s))),
        map_starts=len(re.findall(r"Rearranging experts [^\n]*",s))-len(re.findall(r"Rearranging experts [^\n]*\(profile\)",s)),
        balanced=[float(v) for v in re.findall(r"EPLB step: [^\n]*balancedness=([0-9.]+)",s)],
        assignment=[(int(a),b,int(c)) for a,b,c in re.findall(r"BW_EP_DISPATCH (\d+) (direct|fold) (\d+)",s)],
        plan=sorted(set(re.findall(r"BW_EP_PLAN ([a-f0-9]{64}) ",s))),
        accum=len(re.findall(r"BW_EP_ACCUM torch.bfloat16 ",s)),draft=shapes(s,r"BW_VERIFY_GATE (\d+) (\d+)"),
        numa=shapes(s,r"BW_STORE_BOUND (\d+) (\d+) (\d+) (\d+)"))
    if [v[0] for v in peers]!=list(range(4)) or any(v[2:]!=[384,3] for v in peers):raise ValueError(("peer proof",d))
    if [v[0] for v in shards]!=list(range(4)) or any(x[1]!=4*x[2] for x in shards):raise ValueError(("incomplete shards",d))
    for key in ("p","d"):
        if [r["rank"]for r in layouts[key]]!=list(range(4)):raise ValueError(("HMA ranks",d,key))
    file.write_text(json.dumps(data,indent=1,allow_nan=False),encoding="utf8")
    return data

def line(*cells):
    return "|"+"|".join(map(str,cells))+"|"

def main_migration(obj,slots):
    records=obj["records"]
    if len(records)!=4 or {r["rank"] for r in records}!=set(range(4)):raise ValueError("missing expert rank")
    agreed=len({tuple(sorted(d["sha"] for d in r["details"])) for r in records})==1
    pending=any(d["pending"] for r in records for d in r["details"])
    if (agreed,pending)!=(obj["agree"],obj["pending"]):raise ValueError("expert snapshot status")
    primary=[]
    for record in records:
        main=[d for d in record["details"] if d["layers"]==40]
        if len(main)!=1:raise ValueError("missing target model")
        item=main[0]
        if (item["slots"]!=slots or item["redundant"]!=slots-256 or
                not 0<=item["relocated"]<=item["layers"]*slots):raise ValueError("expert geometry")
        primary.append((item["sha"],item["relocated"]))
    from expert_probe import aligned
    same=aligned(records)
    if obj.get("aligned",same)!=same:raise ValueError("incorrect alignment")
    if pending or not same:return 0
    if not agreed:raise ValueError("unsettled expert mapping")
    if len(set(primary))!=1:raise ValueError("disagreeing target model")
    return primary[0][1]

def position(folder,record):
    flags=load(folder/"manifest.json")["env"] if (folder/"manifest.json").is_file() else {}
    if any(folder.glob("expert_*.rejected")):raise ValueError("failed expert snapshot")
    maps=[load(p) for p in sorted(folder.glob("expert_*.json"))]
    slots=260 if flags.get("BW_REDUNDANT")=="4" else 256
    moved=max((main_migration(m,slots) for m in maps),default=0)
    ranks={int(r[0]) for r in record["draft"]}
    count=Counter()
    for event in events(folder):
        if event["kind"]!="draft_gate":continue
        if event["enable"] and not 0<event["upper"]<=event["limit"]:raise ValueError("bad draft decision")
        if not event["enable"] and not event.get("bypassed"):raise ValueError("unproven forward bypass")
        count[str(event["enable"])]+=1
    partial=dict(maps=len(maps),redistributed=moved,gate=dict(count),dynamic=bool(set(count)=={"True","False"} and ranks==set(range(4))),
        enabled=flags.get("BW_EPLB")=="1",dispatch=sorted(set(v[0]for v in record["assignment"])))
    if partial["dispatch"]:
        slots=65 if flags.get("BW_REDUNDANT")=="4" else 64
        plans=[p for p in folder.parent.glob("ep*/profile.json") if signature(p) in record["plan"] and load(p).get("local")==slots]
        if not plans:raise ValueError("unverified EP plan")
        plan=plans[0]
        choices=load(plan)["choices"]
        if any(choices[str(a)]!=b for a,b,_ in record["assignment"]):raise ValueError("unverified kernel")
    return partial

def main(names):
    lines=["# 异构传输和解码","","## 运行时核验","","P 使用 4 个 TP rank，D 使用 4 个 DP rank 并共同进行 EP。各 rank 的 PLE 只保存四分之一行。每个 rank 对 128 片各抽取首、中、末 3 行，包含本地和跨卡读取。窗口列是通过全长索引对照的 P 端候选宽度，0 表示有效索引不超过 512 个。","","|部署|每卡 PLE GiB|四卡抽检行次|物理页 P / D|P 端窗口|异步接收 rank 数|EPLB 重排启动|实测跨卡迁移槽位峰值|定制分派形状数|双向验证门控|","|---|---:|---:|---|---|---:|---:|---:|---:|---|"]
    copy=[]
    service=[]
    facts={}
    for name in names:
        d=root/name
        if not (d/"router.log").is_file():continue
        record=observed(d)
        if not record:continue
        state=position(d,record)
        facts[name]=dict(proof=record,observed=state)
        layouts=record["layouts"]
        sizes=[max(layouts[k][0]["blocks"]) for k in ("p","d")]
        widths=sorted(set(r[1] for r in layouts["p_windows"]))
        lines.append(line(link(d/"runtime.json",name),number(record["shards"][0][-1]/2**30,3),
            sum(p[2] for p in record["peers"])," / ".join(map(str,sizes)),", ".join(map(str,widths)) or "—",
            len(record["async_bridge"]),record["map_starts"],state["redistributed"] if state["maps"] else "—",len(state["dispatch"]),
            "开关均观察到" if state["dynamic"] else "未观察到"))
        data=load(d/"breakdown.json") if (d/"breakdown.json").is_file() else analyze(d)
        if any("stream_wait_ms" not in z["all"]["bridge"] for z in data["runs"].values()):data=analyze(d)
        for key,item in data["runs"].items():
            b=item["all"]
            src=link(d/(key+".parts.json"),name+"/"+key)
            if b["copies"]:
                copy.append(line(src,b["copies"],b["verified_copies"],number(b["bytes"]/2**30,3),
                    *(number(b["bridge"][k]["p95"],2) for k in ("submit_all_ms","copy_ms","stream_wait_ms","post_ms","observed_ms","unpolled_ms","total_ms"))))
            part=item["follow"]
            if not part["n"]:continue
            r=part["times"]
            service.append(line(src,part["n"],part["copies"],number(r["local"]["med"],0),number(r["tail"]["med"],0),
                *(number(r[k]["p95"],1) for k in ("gate_wait","p_queue","p_service","d_residual","router_ttft")),
                number(part["D"]["gpu_ms"]["med"],1)))
    lines+=["","重排启动排除了明确标为 profile 的启动预演。跨卡迁移统计专门探针读出的逻辑专家与初始物理归属不同的槽位数，只在四个 rank 一致时计算。门控要求四个 rank 已安装策略，且同步并发阈值两侧都有决策事件。","","## 按传输分解","","下列时间为全部真实跨池传输的 P95，单位为毫秒。首列耗时是旧版主机准备与等流，或新版从入队到提交。设备复制由同一条流上的事件计时。提交后包括依赖、设备执行和查询。观察线程等到完成事件返回的时间是就绪上界，调度确认是观察到就绪后到工作线程确认的非负差。各列有重叠，分位数也不能直接相加。回读数只含实际进行逐段字节比对的传输。","","|测试|传输|回读|总量 GiB|入队至提交|设备复制|流间依赖|提交后|就绪上界|调度确认|全程|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]+copy
    lines+=["","## 连续前缀轮","","本地、D 实际处理长度和设备批次耗时为中位数，其他耗时为 P95，单位均为毫秒。首字取路由器观察值。入口准入和 P 内部排队分别计时。D 残差包含接入、调度、计算、发送和重叠误差。D 批次为含提示处理的前向，不含纯解码批次。首 token 由 P 直接交付时，D 的交接发生在首字之后，应结合首个输出间隔和 TPOT 阅读。","","|测试|续轮|传输|D 本地 token|D 处理 token|入口准入|P 排队|P 服务|D 残差|路由首字|D 设备批次|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]+service
    (root/"BRIDGE.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"bridge.json").write_text(json.dumps(facts,indent=1,allow_nan=False),encoding="utf8")
    print("bridge",len(facts),len(copy))

if __name__=="__main__":main(sys.argv[1:] or ["hgraph","harc","hcore","hacc","hfront","hfront2","hjoin","hroute","hfinal","heplb","dgate","hbalance","hbal64","mtp","hclean","hfp32"])
