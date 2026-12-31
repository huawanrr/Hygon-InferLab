from matplotlib.patches import Rectangle
from charts import plt,put,rule,ENG,BG,TEAL,TEXT,LITE,MUTED,RUST
from report import root,load

OUT=root.parents[1]/"figures"/"r5"

def panel(f,x,title,sub,items,legend,scale,ticks,fmt,change):
    put(f,x,.684,title,13.8,TEXT,True)
    put(f,x,.633,sub,10,MUTED)
    for dx,label,color in legend:
        f.add_artist(Rectangle((x+dx,.572),.015,.011,color=color,transform=f.transFigure))
        put(f,x+dx+.021,.578,label,9.35,MUTED)
    origin=x+.048
    width=.267
    for tick in ticks:
        pos=origin+width*tick/scale
        rule(f,pos,.179,pos,.505,LITE,.65)
        put(f,pos,.153,tick,10.,MUTED,False,"center",ENG)
    put(f,x+.424,.529,"较 R4",9.3,MUTED,False,"right")
    for i,(tag,*values) in enumerate(items):
        if len(values)!=len(legend):raise ValueError("missing series")
        if None in values:raise ValueError("unexpected missing result")
        y=.46-i*.118
        put(f,x,y,tag,13,TEXT,True,font=ENG)
        for j,(value,(_,_,color)) in enumerate(zip(values,legend[:len(values)],strict=True)):
            shift=((len(values)-1)/2-j)*.038
            span=width*value/scale
            f.add_artist(Rectangle((origin,y+shift-.0108),span,.0216,color=color,lw=0,zorder=2.1,transform=f.transFigure))
            put(f,origin+span+.006,y+shift,fmt(value),10.4,color,True,font=ENG)
        put(f,x+.424,y,change(values[0],values[-1]),12,TEXT,True,"right",ENG)

def render(left,right,reads,tail_ok):
    f=plt.figure(figsize=(12.8,8),facecolor=BG)
    put(f,.054,.951,"BW1000     /     INFERENCE LAB",11,TEAL,True,font=ENG)
    put(f,.484,.951,"QWEN4-35B-A3B     ·     BF16     /     8 DCU",11,TEAL,True,"center",ENG)
    put(f,.946,.951,"R5     /     REPLAY",11,TEAL,True,"right",ENG)
    put(f,.052,.864,"长轨迹达标请求与高并发解码吞吐",24,TEXT,True)
    put(f,.055,.795,"左图是检查点修正前的长回放，使用相同的 282 条输入。右图只向 D 池发请求，测固定长度解码。",11.,MUTED)
    rule(f,.055,.749,.945,.749)
    rule(f,.499,.15,.499,.698)
    panel(f,.055,"八卡长轨迹    ·    达标请求数","8 个会话，首字 < 2 秒且 TPOT < 50 毫秒",left,
        [(0,"R4 原路由",RUST),(.16,"R5 路由保护",TEAL)],180,[0,50,100,150],str,lambda a,b:f"{b-a:+d}")
    panel(f,.52,"D 池四卡    ·    总吞吐  token/s","每条 48 token，每档预热后测三次，取中位数",right,
        [(0,"R4  MTP 门限 1",RUST),(.184,"R5  原生关闭 MTP",TEAL)],1000,[0,250,500,750,1000],
        lambda v:f"{v:.1f}",lambda a,b:f"{100*(b/a-1):+.1f}%")
    rule(f,.055,.115,.945,.115)
    put(f,.055,.079,f"路由保护组 B4、B5 共读回 {reads} 次快照。另测第三次让行，B4 达标 {tail_ok} 条。右图还更换了专家迁移校验逻辑。",9.35,MUTED)
    put(f,.055,.037,"SOURCE     /     hfinal     ·     hr5guard     ·     hr5tail     /     hclean     ·     hr5native",9.4,TEAL,True,font=ENG)
    put(f,.945,.037,"BW1000     /     R5",9.4,MUTED,True,"right",ENG)
    return f

def save(f):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"qa").mkdir(exist_ok=True)
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    boxes=[artist.get_window_extent(renderer) for artist in f.texts]
    for i,box in enumerate(boxes):
        if min(box.x0,box.y0)<0 or box.x1>f.bbox.width or box.y1>f.bbox.height:raise ValueError("label outside chart")
        for j,b in enumerate(boxes[:i]):
            if b.overlaps(box):raise ValueError(("text overlap",f.texts[j].get_text(),f.texts[i].get_text()))
    f.savefig(OUT/"replay.svg",metadata={"Date":None})
    f.savefig(OUT/"replay.png",dpi=160)
    f.savefig(OUT/"qa/replay.png",dpi=87)
    plt.close(f)

def main():
    a=load(root/"hr5guard/routes.audit.json")["metrics"]
    tail=load(root/"hr5tail/routes.audit.json")["metrics"]
    b=load(root/"hr5native/windows.audit.json")
    left=[(s,a["hfinal/"+s]["reported"]["ok"],a["hr5guard/"+s]["reported"]["ok"]) for s in ("B1","B4","B5")]
    right=[("c"+k,b["historical"]["hclean"][k]["tps"],b["high"]["stats"][k]["tps"]) for k in ("16","32","64")]
    reads=sum(a["hr5guard/"+s]["trace"]["reads"] for s in ("B4","B5"))
    save(render(left,right,reads,tail["hr5tail/B4"]["reported"]["ok"]))

if __name__=="__main__":main()
