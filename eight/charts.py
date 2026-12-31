import json
import math
import sys
from pathlib import Path
from statistics import median
from collections import defaultdict
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter,MaxNLocator
from report import root,load

FOLDER=root.parents[1]/"figures"/"r4"
BG="#FAF9F3"
TEXT="#152F3A"
MUTED="#46616B"
LITE="#CBDBD7"
TEAL="#076A57"
BLUE="#2268A1"
RUST="#B74927"
OCHRE="#926814"
LILAC="#835580"
SLATE="#52667A"
SKY="#59A2B3"
COLORS=[TEAL,BLUE,OCHRE,LILAC,RUST,SLATE,SKY]
FACES={v.name for v in fontManager.ttflist}
CJK=next((v for v in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","WenQuanYi Micro Hei") if v in FACES),None)
if not CJK:raise RuntimeError("Chinese font required")
ENG="Calibri" if "Calibri" in FACES else "DejaVu Sans"
mpl.rcParams.update({"font.family":[CJK],"font.size":10,"axes.unicode_minus":False,"axes.edgecolor":LITE,
    "axes.facecolor":BG,"figure.facecolor":BG,"text.color":TEXT,"axes.labelcolor":MUTED,
    "ytick.color":MUTED,"xtick.color":MUTED,"svg.fonttype":"path","svg.hashsalt":"bw1000r4",
    "savefig.facecolor":BG,"lines.solid_capstyle":"round","axes.axisbelow":True,"path.simplify":False})

def put(f,x,y,s,size=10,color=TEXT,bold=False,ha="left",font=CJK,**kw):
    return f.text(x,y,str(s),size=size,weight="bold" if bold else "normal",color=color,ha=ha,va="center",
            fontfamily=font,**kw)

def rule(f,x,y,x2,y2,c=LITE,w=.75):
    f.add_artist(Line2D([x,x2],[y,y2],color=c,linewidth=w,transform=f.transFigure,solid_capstyle="butt"))

def header(n,title,detail,tag):
    f=plt.figure(figsize=(12.8,8.0))
    put(f,.054,.951,"BW1000     /     INFERENCE LAB",11,TEAL,True,font=ENG)
    put(f,.484,.951,"QWEN4-35B-A3B     ·     BF16     /     8 DCU",11,TEAL,True,"center",ENG)
    put(f,.946,.951,f"{n:02}   /   06     {tag}",11,TEAL,True,"right",ENG)
    put(f,.052,.866,title,24,TEXT,True)
    put(f,.055,.792,detail,11,MUTED)
    rule(f,.055,.749,.945,.749)
    return f

def finish(f,n,key,foot,source):
    rule(f,.055,.114,.945,.114)
    put(f,.055,.079,foot,9.6,MUTED)
    put(f,.055,.038,source,9.25,TEAL,True,font=ENG)
    put(f,.945,.038,"BW1000    /    R4",9.25,MUTED,True,"right",ENG)
    stem=f"{n:02}_{key}"
    FOLDER.mkdir(parents=True,exist_ok=True)
    (FOLDER/"qa").mkdir(exist_ok=True)
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    for artist in f.texts:
        box=artist.get_window_extent(renderer)
        if min(box.x0,box.y0)<0 or box.x1>f.bbox.width or box.y1>f.bbox.height:
            raise ValueError(("label outside page",key,artist.get_text()))
    f.savefig(FOLDER/(stem+".svg"),metadata={"Date":None})
    f.savefig(FOLDER/(stem+".png"),dpi=160)
    f.savefig(FOLDER/"qa"/(stem+".png"),dpi=87)
    plt.close(f)
    print(stem)

def section(f,x,y,s):
    put(f,x,y,s,12.5,TEXT,True)

def key(f,x,y,s,c,marker="s",size=9.8):
    f.add_artist(Line2D([x],[y],color=c,marker=marker,markersize=6,transform=f.transFigure,markeredgecolor=c))
    put(f,x+.012,y,s,size)

def axis(f,loc,room=4,grid="y",maxsteps=5):
    a=f.add_axes(loc)
    a.spines[["left","right","top"]].set_visible(False)
    a.spines["bottom"].set_color(LITE)
    a.tick_params(labelsize=9.4,pad=room,length=0)
    a.grid(axis=grid,color=LITE,lw=.65)
    a.yaxis.set_major_locator(MaxNLocator(maxsteps,min_n_ticks=3))
    return a

def line(a,x,y,c,marker="o",style="-",lw=2.15,ms=6):
    a.plot(x,y,color=c,marker=marker,ls=style,lw=lw,markersize=ms,markerfacecolor=c,markeredgecolor=BG,markeredgewidth=.9,zorder=3)

def by_c(x):
    return sorted(map(int,x))

def cycle_label(paths):
    if "hclean" in paths:return "hclean","动态验证组合"
    if "mtp" in paths:return "mtp","固定 MTP"
    if "hbal64" in paths:return "hbal64","均衡分派组合"
    return None,None

def fig1(obj):
    data=obj["paths"]
    extra,alias=cycle_label(data)
    stages=[v for v in ["B0","B1","B2","B3","B4","B5",extra] if v and v in data]
    if not stages or any(set(by_c(data[k]))!={8,16} for k in stages):raise ValueError("paired cycle measurements required at 8 and 16 sessions")
    cfg={"B0":("原生 EP8",SLATE),"B1":("异构分池",BLUE),"B2":("分层恢复",BLUE),"B3":("短后缀旁路",BLUE),
         "B4":("主动保护",BLUE),"B5":("打包与代价判断",BLUE),extra:(alias,RUST)}
    f=header(1,"休眠、唤醒、续写，多少输出能按时交付？",
        "每个会话发出三条请求。一半会话休眠 2 秒，另一半休眠 21 秒。两列以相同比例绘制达标吞吐，耗时包含休眠。","GOODPUT")
    cap=max(.1,max(data[k][str(n)]["tps"] for k in stages for n in (8,16)))
    put(f,.055,.605,"部署阶段",10,MUTED,True)
    points=[(8,.277),(16,.623)]
    for n,x in points:
        section(f,x,.68,f"{n} 路并发")
        put(f,x,.605,"达标输出   ·   token/s",10,MUTED)
        put(f,x+.318,.605,"达标请求",10,MUTED,False,"right")
    best={n:max(data[k][str(n)]["tps"] for k in stages)for n,x in points}
    pitch=.398/len(stages)
    for i,k in enumerate(stages):
        label,color=cfg[k]
        at=.573-i*pitch
        y=at-pitch*.5
        rule(f,.055,at,.945,at)
        if k==extra:
            put(f,.055,y,"＋",11,color,True)
        else:put(f,.055,y,k,12,color,True,font=ENG)
        put(f,.089,y,label,10.5,TEXT,any(data[k][str(n)]["tps"]==best[n] for n in best))
        for n,x in points:
            v=data[k][str(n)]
            if v["n"]!=n*3:raise ValueError("unexpected cycle length")
            ink=TEAL if v["tps"]==best[n] else color
            rule(f,x,y,x+.177,y,LITE,6.3)
            if v["tps"]:rule(f,x,y,x+.177*v["tps"]/cap,y,ink,6.3)
            put(f,x+.227,y,f'{v["tps"]:.2f}',12,ink,True,"right",ENG)
            put(f,x+.318,y,f'{v["ok"]} / {v["n"]}',11.2,TEXT,False,"right",ENG)
    rule(f,.055,.175,.945,.175)
    tail="加号表示在 B5 上叠加解码优化。" if extra else ""
    foot="首字 < 2 秒且 TPOT < 50 毫秒的请求计入达标。绿色标出本列最高值。每个配置每档实测一场。"+tail
    finish(f,1,"goodput",foot,"SOURCE    /    MATRIX.md     ·     cycle.json     /     client wall time")

def fig5(obj):
    base="hfinal" if "hfinal" in obj else "hcore"
    series=[k for k in [base,"hbal64","mtp","hclean"] if k in obj]
    if not series:return
    intro="直连 D 池，每条生成 48 个 token。"
    if "mtp" in obj and "mtp_repeat" in obj:
        x,y=[obj[k]["stats"]["32"]["tpot99"] for k in ("mtp","mtp_repeat")]
        intro+=f'阈值 {obj["mtp"]["limit"]} 时，32 路的两次 TPOT P99 分别为 {x:.1f} 和 {y:.1f} 毫秒。'
        if min(x,y)<45<=max(x,y):intro+="两次结果分列目标线两侧。"
    f=header(5,"并发升高后，MTP 还能提速吗？",intro,"MTP")
    section(f,.055,.687,"总输出吞吐   ·   token/s")
    section(f,.541,.687,"逐请求 TPOT P99   ·   毫秒")
    keys=by_c(obj[series[0]]["stats"])
    axes=[axis(f,[x,.257,.385,.356],5) for x in (.094,.578)]
    ymax=0
    ratios=[]
    naming={base:("基础 DP4 + EP4",SLATE,"o"),"hbal64":("EPLB 组合，MTP 关",BLUE,"s"),
        "mtp":("MTP 阈值 32",OCHRE,"^"),"hclean":("MTP 阈值 1",TEAL,"D")}
    for i,name in enumerate(series):
        label,c,marker=naming[name]
        key(f,[.096,.32,.589,.821][i],.166,label,c,marker)
        s=obj[name]["stats"]
        x=list(range(len(keys)))
        for a,kind in zip(axes,["tps","tpot99"]):
            y=[s[str(n)][kind] for n in keys]
            line(a,x,y,c,marker,"--" if name==base and len(series)>1 else "-",2 if name!="hclean" else 2.65,6.9)
            if name=="mtp" and "mtp_repeat" in obj:
                more=[obj["mtp_repeat"]["stats"][str(n)][kind] for n in keys]
                a.scatter(x,more,marker="^",facecolor="none",edgecolor=c,s=83,linewidth=1.15,zorder=6)
            if kind=="tpot99":ymax=max(ymax,max(y))
    for j,a in enumerate(axes):
        a.set_xticks(range(len(keys)),keys)
        a.set_xlim(-.18,len(keys)-.82)
        a.set_ylim(0,max(a.get_ylim()[1]*1.04,56 if j else .1))
        a.set_xlabel("并发请求数",labelpad=7)
    axes[1].axhline(45,color=RUST,ls=(0,(4,3)),lw=1.12,zorder=2)
    axes[1].annotate("45 ms 诊断线",(.018,45),xycoords=("axes fraction","data"),xytext=(0,4),textcoords="offset points",fontsize=9,color=RUST)
    if "hclean" in obj:
        tail="任一卡的在批请求数超过阈值时停用推测。"
        if "mtp_repeat" in obj:tail+=f'空心三角为阈值 {obj["mtp_repeat"]["limit"]} 的复测。'
    elif "mtp" in obj:tail="静态配置每步提议 1 个 token。"
    else:tail="当前只绘制实际完成的关闭组。"
    finish(f,5,"mtp","每档预热后测三次，吞吐取中位数，TPOT 合并逐请求样本。"+tail,"SOURCE    /    sweep/observations.jsonl     ·     3 timed runs per setting")

def fig2(obj):
    rows=obj["rows"]
    s,t=obj["selected"]
    n=rows["B1"]["n"]
    f=header(2,"同一轮唤醒，首字时间花在了哪里？",
        f"会话 {int(s.split('_')[-1])+1} 的第 {t+1} 轮，输入 {n:,} token。按 B1 首字接近中位数选取，候选 {obj['eligible']} 轮。四行的提示摘要相同。","FIRST TOKEN")
    categories={
        "gate":("排队与准入",OCHRE),"pqueue":("排队与准入",OCHRE),"archive_queue":("排队与准入",OCHRE),
        "pservice":("P 服务",TEAL),"dqueue":("D 查找与排队",LILAC),"prep":("桥接与等流",RUST),"waitcopy":("桥接与等流",RUST),
        "restore":("存储恢复",BLUE),"save":("存储恢复",BLUE),"dhost":("D 前向提交",SKY),"other":("其余等待","#B9CACC")}
    for x,(title,c) in zip([.061,.201,.304,.465,.603,.721,.854],dict.fromkeys(categories.values())):key(f,x,.691,title,c)
    heights=[3,2,1,0]
    names=["old","B1","B2","B5"]
    labels=["旧 B2  恢复到 D","B1  回 P 端","B2  限制增量","B5  回 P 端"]
    a=axis(f,[.194,.373,.723,.253],grid="x")
    longest=max(q["ttft"] for q in rows.values())
    a.set_xlim(0,longest*1.12)
    a.set_ylim(-.55,3.55)
    a.set_yticks(heights,labels)
    a.tick_params(axis="y",length=0,pad=9,labelcolor=TEXT,labelsize=10.5)
    a.xaxis.set_major_locator(MaxNLocator(8,min_n_ticks=4))
    a.set_xlabel("请求发出后的时间   ·   秒",labelpad=6)
    for y,k in zip(heights,names):
        r=rows[k]
        for tag,start,stop in r["segments"]:
            c=categories[tag][1]
            a.barh(y,stop-start,left=start,height=.49,facecolor=c,edgecolor="none",linewidth=0,zorder=3)
        a.text(r["ttft"]+.011*longest,y,f'{r["ttft"]:.2f} s',ha="left",va="center",fontsize=11.5,weight="bold",fontfamily=ENG)
    section(f,.055,.232,"恢复细分   ·   毫秒")
    m=rows["old"]["store"]["timing"]
    put(f,.248,.232,"旧 B2",11,BLUE,True)
    put(f,.317,.232,f'后端 {m["storage"]*1000:.0f}      搬运 {m["pack"]*1000:.0f}      校验 {(m["hash"]+m["verify"])*1000:.0f}',10.35)
    put(f,.638,.232,f'旧 B2 还需在 D 端补算 {rows["old"]["tail"]:,} token',10.35,TEXT,True)
    put(f,.055,.164,"时间条按主机事件切分，重叠区间只计一次。恢复细分为作业内各包耗时之和，未再叠加到时间条。",10,MUTED)
    finish(f,2,"waterfall","旧 B2 为历史参照，含服务版本差异。另三行使用同一部署。其余等待包含网络与异步设备执行。",
        "SOURCE    /    hfinal + hcore     ·     timeline.json     /     paired prompt hashes")

def fig3(obj):
    s=obj["data"]
    equal=round(s["B3"]["ratio"],2)==round(s["B4"]["ratio"],2)
    sub=(f"两组全程的本地复用率均为 {s['B3']['ratio']:.2f}%。" if equal else "两组的本地复用率不同。")
    f=header(3,"工具等待期间，缓存保留在哪里？",
        sub+"B4 加入近期前缀保护、预取与主动回收。图中比较相同 8 个会话的两次回放。","KV RESIDENCY")
    key(f,.064,.696,"B3   默认回收 · 实线",BLUE)
    key(f,.259,.696,"B4   主动管理 · 虚线",TEAL)
    key(f,.453,.696,"上下文重写或裁剪",OCHRE,"|")
    put(f,.945,.696,"各组从首个请求开始   ·   分钟",9.5,MUTED,False,"right")
    max_time=max(max(x["wall"],x["storage"][-1][0])for x in s.values())/60
    settings=[("busy","D 端 KV 占用","各 rank 最大值",.511,"max_d","峰值","%"),
              ("storage","DRAM 快照","逻辑存量 GiB",.339,"peak","峰值"," GiB"),
              ("local","D 本地复用","最近 16 轮",.167,"ratio","全场","%")]
    for j,(metric,title,subtitle,bottom,total,which,unit) in enumerate(settings):
        end=max(max(y for t,y in x[metric]) for x in s.values())
        ymax=100 if metric=="local" else min(100,end*1.08+.15) if metric=="busy" else end*1.08
        a=axis(f,[.205,bottom,.539,.126],maxsteps=3)
        a.set_xlim(0,max_time*1.005)
        a.set_ylim(0,ymax)
        if metric!="storage":
            a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}%"))
        a.xaxis.set_major_locator(MaxNLocator(7,min_n_ticks=4))
        if j<2:a.tick_params(labelbottom=False)
        for idx,(k,c) in enumerate((("B3",BLUE),("B4",TEAL))):
            series=s[k][metric]
            a.plot([t/60 for t,y in series],[y for t,y in series],color=c,drawstyle="steps-post" if j==1 else "default",lw=1.32 if idx else 1.12,ls=(0,(4.0,2.1)) if idx else "-",alpha=.95)
            if j==2:
                pos=s[k]["compact"]
                a.scatter([v/60 for v in pos],[ymax*(.96-idx*.068)]*len(pos),marker="|",s=14,color=OCHRE,linewidths=.72,zorder=4)
        put(f,.055,bottom+.083,title,11.7,TEXT,True)
        put(f,.055,bottom+.043,subtitle,9.2,MUTED)
        put(f,.788,bottom+.105,which,9.2,MUTED)
        for i,(k,c) in enumerate((("B3",BLUE),("B4",TEAL))):
            put(f,.788,bottom+.066-.04*i,k,10.65,c,True,font=ENG)
            v=s[k][total]
            put(f,.938,bottom+.066-.04*i,f"{v:.2f}"+unit,11.3,c,True,"right",ENG)
    finish(f,3,"residency","KV 占用取引擎指标，每 2 秒采样。DRAM 自写入确认计至对象消失。本地复用按提示 token 加权。下图短线分别对应 B3 和 B4。",
        "SOURCE    /    hfinal/timeline.json     ·     pressure + store_put + tier_gc + D_hit")

def fig4(obj):
    f=header(4,"P 端仍有前缀时，读回快照能更快吗？",
        "D 端已驱逐前缀。一组回 P 补算并传输，另一组从快照读回后在 D 上补算。两组提示逐条配对，计时到客户端首字。","RESTORE")
    note=[]
    for j,c in enumerate((1,4)):
        series=sorted([r for r in obj["cells"] if r["c"]==c],key=lambda r:r["med"]["kv"])
        x=[r["med"]["kv"]/1000 for r in series]
        if len(set(x))!=len(x):raise ValueError("indistinct lengths")
        faster=sum(r["med"]["b"]<r["med"]["a"] for r in series)
        pos=[(.091,.386),(.563,.39)][j]
        section(f,pos[0]-.033,.697,f"{c} 路唤醒    ·    首字毫秒")
        put(f,pos[0]+pos[1]-.01,.697,f"读回更快  {faster} / {len(x)} 档",10,TEAL,True,"right")
        a=axis(f,[pos[0],.273,pos[1],.321])
        for k,color,mark in [("a",RUST,"s"),("b",TEAL,"o")]:
            y=[r["med"][k]for r in series]
            lo=[v-r["low"][k]for v,r in zip(y,series)]
            hi=[r["high"][k]-v for v,r in zip(y,series)]
            a.errorbar(x,y,yerr=(lo,hi),fmt="none",ecolor=color,alpha=.47,linewidth=1.1,capsize=2.6,zorder=2)
            line(a,x,y,color,mark)
        a.set_xlim(-.5,max(x)*1.053)
        spread=max(v["high"][k] for v in series for k in ("a","b"))
        if spread/min(v["low"][k] for v in series for k in ("a","b"))>15:
            a.set_yscale("log")
            a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
            a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            a.set_ylim(min(v["low"][k] for v in series for k in ("a","b"))*.79,spread*1.35)
            put(f,pos[0]+.006,.624,"对数轴",8.7,MUTED)
        else:a.set_ylim(0,spread*1.075)
        a.set_xlabel("实际可交接前缀   ·   千 token",labelpad=7)
        for item in series:
            v=item["med"]
            note.append((abs(v["a"]-v["b"]),c,v["kv"],v["a"],v["b"]))
    key(f,.064,.169,"回 P 计算并传输",RUST,"s")
    key(f,.247,.169,"打包读回",TEAL,"o")
    gap,c,n,a,b=min(note)
    put(f,.944,.169,f"最接近的一档    {c} 路  ·  {n:,.0f} token    回 P {a:.0f} ms    读回 {b:.0f} ms",9.5,TEXT,True,"right")
    finish(f,4,"restore","两轮交换测试顺序。点为中位数，竖线为实测范围。单路每档 2 条，四路每档 8 条。未测 P 与 D 同时失去前缀。",
        "SOURCE    /    hfinal/cross/audited.json     ·     paired wake requests")

def fig6(obj):
    from device_trace import merge,overlap,length
    f=header(6,"读回前缀时，主机到设备的拷贝与通信重叠了多久？",
        "4 个会话同时唤醒，另有 4 个会话在解码。两图分别放大读回窗口，读数只含单笔至少 256 KiB 的主机到设备拷贝。","DEVICE TRACE")
    series=[("simple","分组同步读回"),("packed","打包异步读回")]
    rows=[("集合通信",SLATE),("主机 → 设备",BLUE),("二者重叠",TEAL),("打包与散布",OCHRE)]
    for j,(k,title) in enumerate(series):
        sample=obj[k]
        q=sample["rows"][sample["index"]]
        if not sample["ranked"] or q["rank"]!=0:raise ValueError("expected rank 0")
        s=q["intervals"]
        h=merge(s["H2D"])
        comm=merge(sum((s.get(k,[])for k in ("collective","AG","RS")),[]))
        joint=merge([(max(a,c),min(b,d))for a,b in h for c,d in comm if min(b,d)>max(a,c)])
        tx=length(h)
        x=overlap(h,comm)
        if abs(length(joint)-x)>.01 or not tx:raise ValueError("invalid H2D intervals")
        spans=[comm,h,joint,merge(s.get("packet",[])+s.get("scatter",[]))]
        start,stop=h[0][0],h[-1][1]
        pad=max(1200,(stop-start)*.06)
        left=max(0,start-pad)
        right=min(q["elapsed_us"],stop+pad)
        y=.695-.279*j
        section(f,.055,y,title)
        put(f,.945,y,f"拷贝 {tx/1000:.2f} ms    /    与通信重叠 {x/1000:.2f} ms   ·   {100*x/tx:.1f}%",10.7,TEAL,True,"right")
        a=axis(f,[.183,y-.199,.757,.153],grid="x")
        for u,v in h:
            a.axvspan((u-left)/1000,(v-left)/1000,color=BLUE,lw=0,alpha=.065,zorder=0)
        for i,arr in enumerate(spans):
            clipped=[((max(u,left)-left)/1000,(min(v,right)-max(u,left))/1000)for u,v in arr if v>left and u<right]
            if clipped:a.broken_barh(clipped,(len(rows)-1-i-.28,.56),facecolors=rows[i][1],edgecolor="none")
        a.set_ylim(-.56,len(rows)-.44)
        a.set_yticks(range(len(rows)),[v[0]for v in rows[::-1]])
        a.tick_params(axis="y",pad=10,labelsize=9.2)
        a.tick_params(axis="x",pad=2,labelsize=8.5)
        a.set_xlim(0,(right-left)/1000)
        a.xaxis.set_major_locator(MaxNLocator(10,min_n_ticks=5))
    put(f,.055,.151,"横轴为距各自窗口起点的毫秒数，两图刻度不同。均取 D 端 0 号进程，关闭回读校验。阴影标出主机到设备的拷贝。",9.45,MUTED)
    finish(f,6,"timeline","每组采样一次。区间在同卡内去重，通信包含背景流量。其他进程见 DEVICE.md，单次重叠比例不能直接推算业务加速。",
        "SOURCE    /    PyTorch Profiler     ·     GPU device intervals     /     profile_simple + profile_packed")

def main(numbers):
    data=load(root/"plot_inputs.json")
    for n in numbers or list("123456"):
        if n not in data:raise ValueError(("missing real samples",n))
        globals()["fig"+n](data[n])

if __name__=="__main__":main(sys.argv[1:])
