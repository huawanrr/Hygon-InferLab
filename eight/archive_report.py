import json
from collections import defaultdict
from report import root,rel,number,link,load
from matrix_report import cycle_data
from hetero_report import traces,dist,cycle_data as explain

def lifecycle(data,groups):
    sessions=defaultdict(dict)
    gc=[]
    for row in data["rows"]:
        sessions[row["i"]][row["turn"]]=row["tid"]
    saved=0
    released=0
    objects=0
    missing=[]
    failed=[]
    for trial,ids in sorted(sessions.items()):
        start,wake=groups[ids[0]],groups[ids[1]]
        put=start["store_put"]
        retired=wake["tier_gc"]
        load=wake["store_get"]
        if any(groups[tid]["store_failed"] or groups[tid]["tier_gc_absent"] for tid in ids.values()):failed.append(trial)
        if not put:
            if data["stage"]!="B1":missing.append(trial)
            if retired or load:raise ValueError(("ghost object",ids))
            continue
        if not (len(put)==1 and len(retired)<=1 and len(load)<=1):raise ValueError("non-unique object")
        p=put[0]
        saved+=p["bytes"]
        objects+=p["objects"]
        if load:
            q=load[0]
            if q["origin"]!=ids[0] or any(q[k]!=p[k] for k in ("bytes","objects","n","rank")):
                raise ValueError(("bad loaded object",ids))
        if not retired:
            missing.append(trial)
            continue
        v=retired[0]
        if not (v["origin"]==ids[0] and v["count"]==p["objects"] and v["bytes"]==p["bytes"] and v["rank"]==p["rank"]
                and not v["remaining"] and v["stamp"]>p["stamp"] and (not load or v["stamp"]>=load[0]["stamp"])):
            raise ValueError(("unexpected retirement",trial,ids))
        released+=v["bytes"]
        gc.append(v["elapsed"])
    return dict(saved=saved,released=released,objects=objects,collected=len(gc),gc_s=dist(gc),failed=failed,missing=missing,
        complete=not failed and not missing and saved==released)

def row(*cells):
    return "|"+"|".join(map(str,cells))+"|"

def summarize():
    data=cycle_data()
    results={}
    base={}
    by_folder=defaultdict(list)
    for f,a in data.items():
        if f.parent.name.startswith(("cycle_","archive_","pair_","rerun_")) and a["stage"] not in ("B0","dual"):
            folder=f.parents[1]
            if (folder/"manifest.json").is_file() and load(folder/"manifest.json")["env"].get("BW_STORE_ASYNC")=="1":
                by_folder[folder].append((f,a))
    for folder,records in by_folder.items():
        bank=traces(folder)
        for f,a in records:
            key=(folder,a["n"])
            if base.setdefault(key,a["signature"])!=a["signature"]:raise ValueError(("input mismatch",f))
            x=explain(load(f),bank)
            x["lifecycle"]=lifecycle(a,bank[0])
            x["complete"]=a["passed"] and x["lifecycle"]["complete"]
            for r in x["rows"]:
                if r.get("store_type") and r["store_bytes"]<=0:raise ValueError(("empty transfer",f))
            results[rel(f.parent)]=x
    if not results:return
    lines=["# Mooncake 热路径和物理回收","","每组的会话编号、输入摘要、提示长度和休眠时长类别逐项匹配。每路依次发起一次写入、一次唤醒和一次续写。表中使用客户端实际首字和逐请求平均 TPOT。候选组均在相同服务内切换请求参数。","","## 校验和调度的交叉对照","","同步组把作业交给同一条存储流，执行线程等待该任务完成。异步组交给后台线程，由主循环轮询完成通知。两组都保留请求对快照页的占用直至保存完成。带校验的读取会从目标显存重新取回数据，与写入时的完整摘要核对。其余模式保留代际、长度、对象归属、完成状态检查。","","B2 逐组搬运。B5 还可能受保护、预取、代价决策影响，读取次数以真实事件为准。计时单位均为毫秒。每列独立取中位数，各分位数不可相加。","","|服务与试验|模式|读次数|写入|读回|其中后端|其中搬运|其中校验|排队|全场 TPOT P99|达标|","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    names=sorted(results,key=lambda k:(k.split("/")[0],results[k]["c"],results[k]["stage"],k))
    def source(k):
        return link(root/k/"cycle.json",k)
    for k in names:
        x=results[k]
        if not k.split("/")[1].startswith("archive_"):continue
        put=x["store"]["store_put"]
        get=x["store"]["store_get"]
        v=x["score"]
        lines.append(row(source(k),x["mode"],get["store_ms"]["n"],number(put["store_ms"]["med"]),
            *(number(get[s]["med"]) for s in ("store_ms","backend_ms","stage_ms","verify_ms","queue_ms")),
            number(v["tpot99"]),f'{v["ok"]}/{v["n"]}'))
    lines+=["","## 大间隔发生时还有谁在工作","","逐条取可见输出片段之间的最大间隔，检查其他请求在 D 端的前向提交区间、其他同步存储作业是否与之重叠至少 100 毫秒。D 列来自主机记录，包含四个 rank，省略该请求所在批次。重叠只作关联诊断，不表示因果关系。","","|路径|请求|最大间隔 ≥100 ms|与其他 D 前向重叠|与同步存储重叠|解码超时|答案|路由|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in names:
        x=results[k]["groups"]["all"]
        lines.append(row(source(k),*(x[u] for u in ("n","gap100","d100","sync100","slow","answers","verified"))))
    lines+=["","## 消费后回收","","写入、恢复和删除按源传输编号、rank、字节数、对象数匹配。只有删除后查询确认对象全部消失才算完成。后台释放延迟从提交回收开始计，包含服务端租约。通过要求所有回答、路由、归档和回收检查都成功。","","|路径|归档 MiB|回收 MiB|对象数|已回收快照|释放 P95 秒|核验|","|---|---:|---:|---:|---:|---:|---|"]
    for k in names:
        x=results[k]
        q=x["lifecycle"]
        lines.append(row(source(k),number(q["saved"]/2**20),number(q["released"]/2**20),q["objects"],q["collected"],
            number(q["gc_s"]["p95"]),"通过" if x["complete"] else "未通过或待回收"))
    (root/"ARCHIVE.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (root/"archive.json").write_text(json.dumps(results,indent=1,allow_nan=False),encoding="utf8")
    print("archive",len(results),sum(v["complete"] for v in results.values()),"fully checked")

if __name__=="__main__":summarize()
