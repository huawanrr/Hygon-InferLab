from pathlib import Path
import json,statistics as st
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[2]
p=root/"results/profile"
events=sorted(json.loads((p/"timing.json").read_text())["traceEvents"],key=lambda e:e.get("ts",0))
times=[json.loads(x) for x in (p/"rank0.txt").read_text().splitlines() if x.startswith('{"mode"')]
for i in range(4): assert f"verified {i}" in (p/f"rank{i}.txt").read_text()
g=[e["ts"] for e in events if e.get("cat")=="HIPOPS" and e["name"].startswith("_gather")][::2]
assert len(g)==len(times)==11
rows=[]
for start,end,t in zip(g[1:],g[2:]+[float("inf")],times[1:]):
    spans=[[],[],[],[]]
    for e in events:
        if not start<=e.get("ts",0)<end: continue
        cat=e.get("cat")
        name=e["name"]
        i=0 if cat=="HIPOPS" and name.startswith("_gather") else 1 if cat=="RCCLOPS" and e["args"]["Bytes"]>4 else 2 if cat=="HIPCOPY" and name=="DeviceToDevice" else 3 if cat=="HIPOPS" and name.startswith("_scatter") else None
        if i is not None: spans[i].append([(e["ts"]-start)/1000,e["dur"]/1000])
    assert list(map(len,spans))==[2,1,22,2]
    a,b=spans[1][0]
    overlap=sum(max(0,min(a+b,x+w)-max(a,x)) for x,w in spans[2])
    rows.append(dict(**t,overlap_ms=overlap,spans=spans))
(p/"overlap.json").write_text(json.dumps(rows,indent=2))
plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),"font.size":11,"text.color":"#172f37","axes.edgecolor":"#e1e1db","figure.facecolor":"#fbfaf5","axes.facecolor":"#fbfaf5"})
f,axes=plt.subplots(2,1,figsize=(12,6.5),sharex=True)
f.subplots_adjust(left=.17,right=.95,top=.755,bottom=.19,hspace=.54)
f.text(.06,.91,"KV 分包拷贝与集合通信，实际重叠了多久？",fontsize=21,weight="bold")
f.text(.06,.846,"hipprof   /   Rank 0   /   每路 175 MiB，分 22 次传输   /   各取 5 轮中墙钟耗时居中的一次，起点为首个打包核",fontsize=11)
for ax,m,title in zip(axes,["serial","overlap"],["串行等待","异步提交"]):
    subset=sorted([r for r in rows if r["mode"]==m],key=lambda r:r["ms"])
    row=subset[2]
    print(m,row["ms"],[round(r["overlap_ms"],4) for r in subset],st.median(r["overlap_ms"] for r in subset))
    ax.set_title(f'{title}      墙钟 {row["ms"]:.3f} ms      重叠 {row["overlap_ms"]:.3f} ms',loc="left",pad=10,weight="bold")
    for j,(spans,color) in enumerate(zip(row["spans"],["#176957","#bd5331","#256aa2","#176957"])):
        ax.broken_barh(spans,(3-j-.3,.6),facecolors=color)
    ax.set_yticks([3,2,1,0],["打包","RCCL 交换","跨卡拷贝","解包"])
    ax.set_xlim(left=0)
    ax.grid(axis="x",color="#d6ded9")
    ax.set_axisbelow(True)
axes[-1].set_xlabel("设备时间 / 毫秒")
f.text(.06,.042,"重叠取 RCCL 执行区间与各次拷贝的交集之和，墙钟另含主机提交和同步。此处使用合成负载，未采集在线请求。",fontsize=10)
for name,dpi in [("timeline",160),("timeline_preview",80)]: f.savefig(root/f"figures/{name}.png",dpi=dpi)
