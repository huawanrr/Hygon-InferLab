import json,statistics
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from run_live_agent_bench import percentile
root=Path(__file__).resolve().parents[2]
folder=root/"results/ep8"
rows=[json.loads(x) for x in (folder/"long.jsonl").read_text().splitlines()]
assert len(rows)==len({r["event"]["turn"] for r in rows})
assert all(r["usage"]["completion_tokens"]>0 and r["ttft_s"]>0 for r in rows)
turns=list(range(1,len(rows)+1))
ttft=[r["ttft_s"] for r in rows]
tpot=[r["tpot_ms"] for r in rows]
length=[r["usage"]["prompt_tokens"] for r in rows]
generated=[r["usage"]["completion_tokens"] for r in rows]
breaks=[i for i,r in zip(turns,rows) if r["event"]["prefix_break"]]
valid=[]
for i,r in zip(turns,rows):
    d=r.get("metric_delta",{})
    if d.get("time_to_first_token_seconds_count")!=1:continue
    q=d["request_queue_time_seconds_sum"]
    p=d["request_prefill_time_seconds_sum"]
    external=r["ttft_s"]-q-p
    if min(q,p,external)<0: continue
    valid.append(dict(turn=i,queue_s=q,prefill_s=p,other_s=external,client_ttft_s=r["ttft_s"]))
result=dict(n=len(rows),min_prompt=min(length),max_prompt=max(length),output=sum(generated),break_turns=breaks,ttft_p50=statistics.median(ttft),ttft_p95=percentile(ttft,95),tpot_p95=percentile(tpot,95),components=valid)
(folder/"long_summary.json").write_text(json.dumps(result,indent=2))
print(str(result)[:430])
plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),"font.size":11,"text.color":"#172f37","axes.edgecolor":"#d8dfdb","figure.facecolor":"#fbfaf5","axes.facecolor":"#fbfaf5","axes.spines.top":False,"axes.spines.right":False})
fig,(a,b)=plt.subplots(2,1,figsize=(12,7),gridspec_kw={"height_ratios":[1,1.45]})
fig.subplots_adjust(left=.1,right=.96,bottom=.18,top=.8,hspace=.46)
fig.text(.063,.92,"一段长会话里，首字时间花在哪里？",weight="bold",fontsize=21)
fig.text(.063,.862,f"EP8    /    单会话 {len(rows)} 轮    /    模型回复写入历史，工具等待缩至 1%    /    橙点标记模拟前缀破坏",fontsize=11)
a.plot(turns,[x/1024 for x in length],color="#176957",marker="o",lw=2)
a.scatter(breaks,[length[i-1]/1024 for i in breaks],color="#bd5331",s=70,zorder=3)
a.set_ylabel("输入 / 1,024 tokens")
a.set_ylim(bottom=0)
for ax in (a,b):
    ax.set_xticks(turns)
    ax.set_xlim(.3,len(rows)+.7)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dae2de")
b.bar(turns,ttft,color="#c8cec9",label="未拆分")
bt=[0]*len(valid)
for k,label,c in [("queue_s","排队","#ac7321"),("prefill_s","预填充","#256aa2"),("other_s","其余时间","#176957")]:
    val=[r[k] for r in valid]
    b.bar([r["turn"] for r in valid],val,bottom=bt,color=c,label=label)
    bt=[x+y for x,y in zip(bt,val)]
b.set_xlabel("轮次")
b.set_ylabel("首字延迟 / 秒")
b.legend(loc="lower left",bbox_to_anchor=(0,1),frameon=False,ncol=4)
fig.text(.06,.044,"仅在计数器新增 1 个请求且分项可核对时拆分。其余时间含前端、网络和计时口径差异。混部没有 P→D 搬运。",fontsize=10)
for name,dpi in [("long",155),("long_preview",80)]:fig.savefig(root/f"figures/{name}.png",dpi=dpi)
