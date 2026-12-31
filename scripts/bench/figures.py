from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json,sys
import numpy as np
from matplotlib.font_manager import FontProperties
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from control_plane import RestoreVsRecomputeCostModel

def read(s): return json.loads((root/"results"/s).read_text(encoding="utf8"))
def runs(mode):
    return {c:read(f"{mode}/c{c}.json")["summary"] for c in (1,8,16,32,64,128) if (root/f"results/{mode}/c{c}.json").exists()}

font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
ink="#162e37"
paper="#fbfaf5"
muted="#52666b"
colors=["#176957","#bd5331","#88618c","#256aa2"]
plt.rcParams.update({"font.family":font,"font.size":11,"axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,"figure.facecolor":paper,"axes.facecolor":paper,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#bec9c6"})
fig,axes=plt.subplots(3,2,figsize=(15,14))
fig.subplots_adjust(left=.07,right=.965,top=.827,bottom=.085,wspace=.24,hspace=.6)
fig.text(.045,.963,"BW1000     /     INFERENCE LAB",fontsize=11,color=colors[0],weight="bold")
fig.text(.51,.963,"QWEN4-35B-A3B     •     BF16",ha="center",fontsize=11,color=colors[0],weight="bold")
fig.text(.965,.963,"2026.12.24",ha="right",fontsize=11,color=colors[0],weight="bold")
fig.text(.045,.921,"首字等待与解码速度，如何取舍？",fontsize=29,weight="bold")
fig.text(.045,.892,"8 卡合成回放    /    同一会话连续 8 轮    /    逐请求门槛为 TTFT < 2 秒且 TPOT < 50 毫秒    /    各档单次测量",fontsize=13,color=muted)
labels=["双 TP4","4P+4D","短后缀旁路","4P+4D · IPC","EP8"]
groups=list(zip(["dp","pd","ppd","ipc","ep8"],labels,colors+["#997320"]))
def plot(a,x,y,label,color):
    a.plot(x,y,"o-",lw=2.4,ms=6,clip_on=False,label=label,color=color)
def panel(i,title,unit):
    a=axes.flat[i]
    a.set_title(f"0{i+1}    {title}",loc="left",fontsize=15,pad=15,weight="bold")
    a.set_ylabel(unit)
    a.grid(axis="y",color="#d6ded9",lw=.8)
    a.tick_params(length=0,pad=7)
    a.set_axisbelow(True)
    return a
def legend(a,n=2):
    a.legend(loc="upper left",frameon=False,fontsize=10,ncol=n,handlelength=1.65,columnspacing=1.4)
def grouped(i,title,unit,key):
    a=panel(i,title,unit)
    xx=np.arange(2)
    for k,(m,l,c) in enumerate(groups):
        data=runs(m)
        if not all(x in data for x in (16,32)): continue
        bars=a.bar(xx+(k-2)*.173,[data[x][key] for x in (16,32)],.153,label=l,color=c)
        a.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    a.set_xticks(xx,["16 并发","32 并发"])
    a.set_ylim(0,a.get_ylim()[1]*1.56)
    legend(a)
a=panel(0,"达标请求数随并发变化","请求 / 秒")
for m,l,c in groups:
    data=runs(m)
    if data: plot(a,[str(x) for x in data],[y["slo_req_per_s"] for y in data.values()],l,c)
a.set_xlabel("并发会话数")
a.set_ylim(0,max(.6,max(max(line.get_ydata()) for line in a.lines)*1.25))
a.legend(frameon=False,loc="upper right",fontsize=10,ncol=2)
grouped(1,"输出吞吐","tokens / 秒","output_tok_per_s")
grouped(2,"首字延迟 P95","秒","ttft_p95_s")
grouped(3,"逐 token 延迟 P99","毫秒","tpot_p99_ms")
a=panel(4,"动态 MTP 在不同并发下的吞吐","tokens / 秒")
for m,l,c in [("ep","EP + EPLB",colors[0]),("mtp","再启用动态 MTP",colors[1])]:
    d=runs(m)
    plot(a,[str(x) for x in d],[x["output_tok_per_s"] for x in d.values()],l,c)
a.set_xlabel("单组 TP4 的并发会话数")
a.set_ylim(bottom=0)
legend(a,1)
a=panel(5,"恢复与重算的成本估计","毫秒 · 对数坐标")
model=RestoreVsRecomputeCostModel.from_m0_results(*[read("m0_"+s+".json") for s in ("h2d_agg","nvme","pd_kv_transfer")])
x=np.arange(1,65)
a.plot(x,[model.estimate_prefill_ms(t*1024) for t in x],label="重算模型",color=colors[1],lw=2.4)
for i,q in enumerate([0,8*1024**3]):
    a.plot(x,[model.estimate_restore_ms(model.estimate_kv_bytes(t*1024),"NVME",q) for t in x],label=["空闲 NVMe","前方排队 8 GiB"][i],color=colors[3-i],lw=2.4)
cross=model.crossover_tokens("NVME",8*1024**3)
a.axvline(cross/1024,ls=":",color=muted)
a.text(cross/1024+1,8400,f"排队时约 {cross/1024:g} K",color=muted,fontsize=10)
a.set_yscale("log")
a.set_xlabel("命中长度 / 1,024 tokens")
a.legend(loc="lower right",frameon=False,fontsize=10)
fig.text(.045,.022,"01–04  八卡混部与等宽 PD 对照，PD 直连逐 token 验收有格式差异。     05  四卡独立实验。     06  使用 M0 带宽与预设重算参数，未经端到端校准。",fontsize=11,color=muted)
out=root/"figures"
out.mkdir(exist_ok=True)
fig.savefig(out/"preview.png",dpi=82)
fig.savefig(out/"summary.png",dpi=170)
for i,a in enumerate(axes.flat):
    fig.savefig(out/f"{i+1:02}.png",dpi=160,bbox_inches=a.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.07,1.15))

history=read("residency.json")
f,aa=plt.subplots(3,1,sharex=True,figsize=(12,8))
f.subplots_adjust(top=.82,bottom=.13,left=.1,right=.955,hspace=.18)
f.text(.07,.925,"会话结束后，缓存里还剩多少页？",fontsize=21,weight="bold")
f.text(.07,.872,"控制面模拟   /   64 个会话，2,135 次请求，每页 256 tokens   /   不包含真实系统的共享页和混合状态开销",fontsize=11,color=muted)
for key,label,color in [("lru","LRU",colors[1]),("active","主动回收与预取",colors[0])]:
    d=history[key]
    data=np.asarray(d["samples"])
    for i,a in enumerate(aa):
        a.plot(data[:,0]/60,data[:,i+1]*(100 if i==2 else 1),lw=2,color=color,label=label)
        a.set_ylabel(["HBM 页数","DRAM 页数","累计复用率 / %"][i])
        a.set_ylim(bottom=0)
        a.set_xlim(left=0)
        a.grid(axis="y",color="#d6ded9")
        a.set_axisbelow(True)
aa[0].legend(ncol=2,loc="lower left",framealpha=.94)
aa[-1].set_xlabel("模拟时间 / 分钟")
f.text(.07,.025,"容量上限为 2,048 页 HBM 和 4,096 页 DRAM。LRU 保留冷页供后续淘汰，主动策略在上下文改写和关闭时失效旧页。",fontsize=10,color=muted)
f.savefig(out/"residency.png",dpi=150)
f.savefig(out/"residency_preview.png",dpi=78)
