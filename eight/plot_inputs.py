import json
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from hashlib import sha256
from report import load,root,rel
from audit import pct
from matrix_report import cycle_data
from decode_probe import valid_tokens
from device_trace import devices

PRIMARY="hfinal"

def curves():
    records=cycle_data()
    current=PRIMARY if any(path.parents[1].name==PRIMARY and path.parent.name.startswith("cycle_") and data["passed"]
        for path,data in records.items()) else "hcore"
    paths={}
    signatures={}
    sources={}
    for file,data in records.items():
        if not data["passed"] or not file.parent.name.startswith("cycle_"):continue
        n=data["n"]
        stage=data["stage"]
        folder=file.parents[1].name
        if folder in ("ep8","ep8extra") and stage=="B0":name="B0"
        elif folder==current:name=stage
        elif folder in ("hbalance","hbal64","mtp","hclean") and stage=="B5":name=folder
        else:continue
        if not (n>=8 and n%8==0):continue
        if signatures.setdefault(n,data["signature"])!=data["signature"]:raise ValueError(("cycle inputs",rel(file)))
        if n in paths.setdefault(name,{}):raise ValueError(("duplicate cycle measurement",name,n))
        s=data["m"]["all"]
        w=sum(len(r["ids"]) for r in data["rows"] if r["ttft_s"]<2 and r["tpot_ms"]<50)
        if abs(w/s["wall"]-s["good_tps"])>1e-7:raise ValueError("incorrect goodput")
        sources.setdefault(name,{})[n]=rel(file)
        paths[name][n]=dict(ok=s["ok"],n=s["n"],wall=s["wall"],tps=s["good_tps"],total=s["total_tps"],tpot=s["tpot99"],
            ttft=s["ttft95"],rate=s["ok"]/s["n"]*100,wake=data["m"]["resume"]["ttft95"])
    return dict(paths=paths,sources=sources)

def indexed(meta):
    out={(r["sid"],r["t"]):r for r in meta["rows"]}
    if len(out)!=len(meta["rows"]):raise ValueError("duplicate timing")
    return out

def case():
    f=root/PRIMARY/"timeline.json"
    if not f.is_file():return
    items=load(f)
    required=["long_B1","long_B2","long_B5"]
    if not set(required)<=items.keys():return
    series={key[-2:]:indexed(items[key]) for key in required}
    prior=root/"hcore"/"timeline.json"
    series["old"]=indexed(load(prior)["long_B2"])
    if len({frozenset(q) for q in series.values()})!=1:raise ValueError("unpaired wake trials")
    for k in series["B1"]:
        if len({(q[k]["hash"],q[k]["n"]) for q in series.values()})!=1:raise ValueError("unpaired prompt tokens")
    keys=[k for k,r in series["old"].items() if r["path"]=="store" and not r["compact"]
        and all(not series[z][k]["compact"] for z in ("B1","B2","B5"))]
    if not keys:raise ValueError("no matched wake")
    midpoint=median(series["B1"][k]["ttft"] for k in keys)
    sel=min(keys,key=lambda k:(abs(series["B1"][k]["ttft"]-midpoint),k))
    rows={k:data[sel] for k,data in series.items()}
    if len({(r["hash"],r["n"]) for r in rows.values()})!=1:raise ValueError("different token streams")
    for k,r in rows.items():
        if abs(r["ttft"]-sum(b-a for _,a,b in r["segments"]))>1e-5:raise ValueError("not a partition")
        if r["store"] and r["store"]["origin"]==r["tid"]:raise ValueError("same origin")
    return dict(rows=rows,eligible=len(keys),median=midpoint,selected=sel,sources=[rel(f),rel(prior)])

def pressure():
    f=root/PRIMARY/"timeline.json"
    if not f.exists():return
    items=load(f)
    if not {"long_B3","long_B4"}<=items.keys():return
    out={}
    signatures={}
    for name in ("B3","B4"):
        sample=items["long_"+name]
        index=indexed(sample)
        rows=sorted(index.values(),key=lambda r:r["start"])
        if not sample["pressure"] or not sample["store"] or sample["store"][-1][1]!=0:raise ValueError("missing pool trace")
        busy=[(r["t"],r["d"]*100) for r in sample["pressure"]]
        activity=[(t,v/2**30) for t,v in sample["store"]]
        hit=[]
        changes=[]
        for i,r in enumerate(rows):
            k=(r["sid"],r["t"])
            if signatures.setdefault(k,r["hash"])!=r["hash"]:raise ValueError("different replay")
            if r["compact"]:changes.append(r["start"])
            if i>=15:
                window=rows[i-15:i+1]
                hit.append((r["start"],100*sum(x["local"]for x in window)/sum(x["n"] for x in window)))
        integral=sum((b-a)*y for (a,y),(b,_) in zip(activity,activity[1:]))
        out[name]=dict(busy=busy,storage=activity,local=hit,compact=changes,wall=sample["elapsed"],requests=len(rows),
            peak=max(y for _,y in activity),average=integral/max(sample["elapsed"],activity[-1][0]),
            max_d=max(y for _,y in busy),ratio=100*sum(r["local"] for r in rows)/sum(r["n"] for r in rows))
    return dict(data=out,source=rel(f))

def crossing():
    f=root/PRIMARY/"cross"/"audited.json"
    if not f.exists():return
    data=load(f)
    samples=defaultdict(dict)
    output=[]
    for r in data:
        if not r["turn"]:continue
        k=(r["c"],r["chars"],r["round"],int(r["key"].split("-")[-1]))
        if r["kind"] in samples[k] or not r["match"]:raise ValueError(("invalid trial",k))
        samples[k][r["kind"]]=r
    for k,pair in samples.items():
        a,b=pair["B1"],pair["B5"]
        if not (a["path"] in ("first","pd") and b["path"]=="store" and a["sha"]==b["sha"]
                and (a["external"]//1056*1056 if a["path"]=="first" else a["external"])==b["external"]
                and a["usage"]["prompt_tokens"]==b["usage"]["prompt_tokens"] and len(b["store_get"])==1):raise ValueError(("different query",k))
        load_op=b["store_get"][0]
        output.append(dict(c=k[0],chars=k[1],repeat=k[2],rank=k[3],n=a["usage"]["prompt_tokens"],kv=b["external"],p_hit=a["p_local"],transmitted=a["external"],
            a=a["ttft_ms"],b=b["ttft_ms"],lookup=load_op["seconds"]*1000,io=load_op["timing"]["storage"]*1000,bytes=load_op["bytes"],
            same=a["ids"]==b["ids"],gate=a["gate"],p=a["p_service"],move=a["move"]))
    cells=[]
    for c,chars in sorted({(r["c"],r["chars"]) for r in output}):
        x=[r for r in output if r["c"]==c and r["chars"]==chars]
        if len(x)!=2*c:raise ValueError(("missing trials",c,chars))
        fields=("n","kv","p_hit","bytes","a","b","gate","p","lookup","move","io")
        cells.append(dict(c=c,chars=chars,count=len(x),faster=sum(r["b"]<r["a"] for r in x),same=sum(r["same"]for r in x),
            med={k:median(r[k]for r in x) for k in fields},low={k:min(r[k] for r in x) for k in ("a","b")},
            high={k:max(r[k] for r in x) for k in ("a","b")}))
    return dict(rows=output,cells=cells,source=rel(f))


def sweeps():
    out={}
    for name in ("hcore","hfront",PRIMARY,"hbalance","hbal64","mtp","mtp_repeat","hclean"):
        folder=root/name.removesuffix("_repeat")/("sweep_repeat" if name.endswith("_repeat") else "sweep")
        if not (folder/"done").exists():continue
        summary=load(folder/"summary.json")
        observations=list(map(json.loads,(folder/"observations.jsonl").read_text().splitlines()))
        manifest=load(folder.parent/"manifest.json")
        if set(map(int,summary))!={1,2,4,8,16,32,64}:raise ValueError("incomplete sweep")
        for text,r in summary.items():
            c=int(text)
            runs=[x for x in observations if x["rep"]>=0 and x["n"]==c]
            if sorted(row["rep"]for row in runs)!=[0,1,2]:raise ValueError("unequal repeats")
            tps=[]
            times=[]
            for v in runs:
                if len(v["rows"])!=c or any(not valid_tokens(q["ids"]) or q["usage"]["completion_tokens"]!=48 for q in v["rows"]):raise ValueError("partial decode")
                tps.append(c*48/v["wall"])
                times.extend((q["times"][-1]-q["times"][0])*1000/47 for q in v["rows"])
            if abs(median(tps)-r["tps"])>.0001 or abs(pct(times,99)-r["tpot99"])>.0001:raise ValueError("sweep mismatch")
            for k,v in r["metrics"].items():
                if sum(x["after"][k]-x["before"][k] for x in runs)!=v:raise ValueError("metric mismatch")
            r["runs"]=tps
        out[name]=dict(source=rel(folder/"summary.json"),limit=manifest["env"].get("BW_VERIFY_LIMIT"),stats=summary)
    return out

def restore_profile(d,packed):
    from trace_parts import index,events
    if not (d/"done").is_file():raise ValueError("unfinished device run")
    g,_=index(events(d.parent))
    raw=[json.loads(v) for v in (d/"observations.jsonl").read_bytes().splitlines()]
    records=load(d/"audited.json")
    if len(raw)!=len(records) or len(records)!=8:raise ValueError("short restoration probe")
    saved={}
    signature={}
    for a,b in zip(raw,records):
        if (any(b[k]!=v for k,v in a.items()) or not b["match"] or not b["ids"]
            or b["mode"]!=("async" if packed else "sync") or b["kind"]!=("B5" if packed else "B2")):
            raise ValueError("profile request changed")
        k=b["key"]
        if not b["turn"]:
            if k in saved or b["path"]!="first":raise ValueError("missing cold start")
            saved[k]=b
            continue
        prev=saved.pop(k)
        r,=b["store_get"]
        q,=prev["store_put"]
        rank=r["rank"]
        if (b["turn"]!=1 or b["path"]!="store" or b["sha"]!=prev["sha"] or
            b["usage"]["prompt_tokens"]!=prev["usage"]["prompt_tokens"] or rank in signature or
            g[b["tid"]]["store_get"]!=[r] or g[prev["tid"]]["store_put"]!=[q] or
            r["origin"]!=prev["tid"] or r["n"]!=q["n"] or r["bytes"]!=q["bytes"] or
            r["verified"] or bool(r.get("packets"))!=packed):
            raise ValueError("unpaired profile restoration")
        signature[rank]=(b["sha"],b["usage"]["prompt_tokens"],r["n"])
    background=load(d/"background.json")
    if (sorted(signature)!=list(range(4)) or background["n"]!=4 or background["dp"]!=4
        or sorted(v["i"] for v in background["rows"])!=list(range(4))
        or not all(valid_tokens(v["ids"]) and v["usage"]["completion_tokens"]==48 for v in background["rows"])):
        raise ValueError("profile coverage")
    return signature

def transfer_stats(r):
    from device_trace import merge,length,overlap
    from math import isfinite
    iv=r["intervals"]
    cats=("D2H","H2D","copy","packet","gather","scatter")
    comm=("AG","RS","collective")
    for k in cats+comm:
        for a,b in iv.get(k,[]):
            if not (0<=a<=b<=r["elapsed_us"]+.001):raise ValueError("invalid timing window")
    data=merge(sum((iv.get(k,[]) for k in cats),[]))
    all_comm=merge(sum((iv.get(k,[]) for k in comm),[]))
    h=merge(iv["H2D"])
    totals=(length(data),length(all_comm),overlap(data,all_comm))
    for k,v in zip(("transfer_us","comm_us","overlap_us"),totals):
        if not isfinite(r[k]) or abs(v-r[k])>.1:raise ValueError("aggregate differs from device intervals")
    if not length(h) or not totals[1]:raise ValueError("empty timing range")
    return tuple(v/1000 for v in (*totals,length(h),overlap(h,all_comm)))

def device_table(data):
    lines=["# 读回与通信的设备时间","","两组使用相同服务清单，四个解码进程各恢复一条相同输入，同步执行四条背景解码。每组只采样一次。计时范围包含服务内的其他活动。","",
        "|模式|D 进程|可辨认的搬运 ms|集合通信 ms|二者重叠 ms|重叠占搬运|其中 H2D ms|H2D 与通信重叠 ms|重叠占 H2D|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,name in (("simple","分组同步"),("packed","打包异步")):
        s=data[k]
        for r in s["rows"]:
            a,b,c,t,x=transfer_stats(r)
            lines.append(f'|[{name}]({s["source"]})|{r["rank"]}|{a:.3f}|{b:.3f}|{c:.3f}|{100*c/a:.1f}%|{t:.3f}|{x:.3f}|{100*x/t:.1f}%|')
    lines+=["","H2D 仅含主机到设备、单笔至少 256 KiB 的拷贝。表中数据从设备区间重算，逐卡校对归档总量，端点取整产生的累计差最多允许 0.1 微秒。同卡同类区间先求并集，再求搬运和通信的交集。搬运含至少 256 KiB 的拷贝、打包与聚散内核。分类依赖设备事件名称，不能逐笔归属于单个请求。各进程同时工作，表中各行不能相加当作墙钟耗时。时间线固定选 0 号进程，其他编号见上表。","",
        "同步组在收尾前完成了额外的短后缀实验，打包组从新进程启动。采样只验证设备上是否发生重叠，不能据此估算业务加速比。"]
    (root/"DEVICE.md").write_text("\n".join(lines)+"\n",encoding="utf8")

def device():
    out={}
    signatures=[]
    manifests=[]
    for key in ("simple","packed"):
        f=root/("h"+key)/("profile_"+key)/"device.json"
        if not f.is_file():return
        signatures.append(restore_profile(f.parent,key=="packed"))
        manifests.append(load(f.parent.parent/"manifest.json"))
        data=devices(f)
        for item in data:
            if not (len(item["sha256"])==64 and item["elapsed_us"]>0 and item["transfer_us"]>0 and item["comm_us"]>0):raise ValueError(("empty timing",key))
            if item["overlap_us"]>min(item["comm_us"],item["transfer_us"])+.001:raise ValueError("wrong overlap")
        out[key]=dict(index=0,source=rel(f),ranked=True,rows=data)
    if signatures[0]!=signatures[1] or any(manifests[0][k]!=manifests[1][k] for k in ("sources","env","config_sha256","versions","python")):
        raise ValueError("incompatible profile comparison")
    device_table(out)
    return out

def build():
    out={}
    for key,fn in enumerate([curves,case,pressure,crossing,sweeps,device],1):
        result=fn()
        if result:out[str(key)]=result
    return out

if __name__=="__main__":
    path=root/"plot_inputs.json"
    charts=build()
    path.write_text(json.dumps(charts,allow_nan=False,ensure_ascii=False,indent=1),encoding="utf8")
    print("figure sources",list(charts))
