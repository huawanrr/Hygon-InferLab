from collections import Counter
import json
from audit import pct
from report import root,rel,link,load,number

def summarize(records):
    if not records:return None
    ds=[r["route"] for r in records]
    return dict(n=len(ds),ttft95=pct([r["ttft_s"] for r in records],95),
        tpot99=pct([r["tpot_ms"] for r in records],99),gap99=pct([r["peak_gap_ms"] for r in records],99),
        local=[min(r["d_local"] for r in ds),max(r["d_local"] for r in ds)],
        tail=[min(r["d_tail"] for r in ds),max(r["d_tail"] for r in ds)],
        transfers=sum(bool(r["d_external"]) for r in ds),bypass=sum(r["path"]=="ppd" for r in ds))

def taps(d):
    events={}
    for text in (d/"8100.log").open(encoding="utf8",errors="replace"):
        if "BW_TRACE " not in text or '"P_hit"' not in text:continue
        e=json.JSONDecoder().raw_decode(text.split("BW_TRACE ",1)[1])[0]
        if e["kind"]=="P_hit":events[e["tid"]]=e["local"]
    return events

def review(items,source):
    index={(r["idx"],r["turn"]):r for r in items}
    n=len({r["idx"] for r in items})
    if len(index)!=len(items) or len(items)!=n*5:raise ValueError("incomplete group")
    groups={v:[] for v in ("cold_control","cold_probe","control","probe","first_probe","second_probe")}
    paired={}
    repeats={k:[] for k in ("control","probe","cross")}
    for i in range(n):
        v=[index[i,j] for j in (1,2,3,4)]
        if len({r["prompt"] for r in v})!=1 or len({r["input_hash"] for r in v})!=1:
            raise ValueError("different inputs")
        a=[r for r in v if r["variant"]=="admit"]
        b=[r for r in v if r["variant"]=="delta"]
        if len(a)!=2 or len(b)!=2:raise ValueError("unpaired policy")
        for k,x,y in [("control",*a),("probe",*b),("cross",a[1],b[1])]:
            left=x["token_ids"]
            right=y["token_ids"]
            prefix=next((u for u,(s,t) in enumerate(zip(left,right)) if s!=t),min(len(left),len(right)))
            if not left or not right:raise ValueError("missing generated token")
            repeats[k].append(dict(session=i,identical=left==right and x["reply_hash"]==y["reply_hash"],
                prefix=prefix,n1=len(left),n2=len(right)))
        for j,(x,y) in enumerate(zip(a,b)):
            flag="cold_" if not j else ""
            groups[flag+"control"].append(x)
            groups[flag+"probe"].append(y)
            by=paired.setdefault(flag+"pair",dict(same=0,equal_tail=0,p_local=Counter(),n=0))
            by["same"]+=x["token_ids"]==y["token_ids"] and x["reply_hash"]==y["reply_hash"]
            by["equal_tail"]+=x["route"]["d_tail"]==y["route"]["d_tail"] and x["route"]["d_local"]==y["route"]["d_local"]
            by["p_local"][source[x["route"]["tid"]]]+=1
            by["n"]+=1
            if y["route"]["path"]=="ppd" and (y["route"]["d_local"]<=0 or y["route"]["d_external"]>0 or y["route"]["ranks"] or y["route"]["tid"] in source):
                raise ValueError("false bypass")
    data={k:summarize(g) for k,g in groups.items() if g}
    for label in ("","cold_"):
        a=data[label+"control"]
        b=data[label+"probe"]
        paired[label+"pair"]["drop"]=100*(1-b["ttft95"]/a["ttft95"])
        paired[label+"pair"]["tpot_change"]=b["tpot99"]-a["tpot99"]
    return dict(c=n,groups=data,repeats=repeats,**paired)

def main():
    result={}
    lines=["# 驻留短后缀旁路","","每组先向每个会话提交一条建缓存请求，再把相同的新提示走常规 PD 和 D 先查两条路径各两次。顺序在 ABBA 和 BAAB 间切换。按各路径第几次看到该提示配对，暖缓存列取第二次。P 命中长度单独保存，避免把 P 第一次回访的重算当成稳定收益。两路的到达批形仍会因路径而变化。","","每行先核对提示 ID 摘要。表中的输出一致要求 token ID 和拼接文本都相同。旁路还须在 D 找到真实本地块、无外部块且未触发 P 计算或 IPC。最大流间隔取每条回复中相邻非空内容之间的最长时间，再取 P99。百分比为首字 P95 较同档常规 PD 的降幅，负值表示变慢。","","|样本|访问|并发|实际旁路|相同驻留及尾长|相同输出|PD 首字 P95 秒|D 先查首字 P95 秒|降幅|PD TPOT P99 毫秒|D 先查 TPOT P99 毫秒|PD 最长间隔 P99 毫秒|D 先查最长间隔 P99 毫秒|","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for done in sorted(root.glob("*/suffix*/complete")):
        folder=done.parent
        if not (folder/"summary.json").is_file():continue
        source=taps(folder.parent)
        for i,row in enumerate(load(folder/"summary.json")):
            p=folder/f"rep{i}.json"
            s=review(load(p),source)
            n=s["c"]
            if (n!=row["c"] or s["cold_pair"]["same"]+s["pair"]["same"]!=row["same"]):raise ValueError("summary mismatch")
            result[rel(p)]=s
            for k in ("cold_",""):
                m=s[k+"pair"]
                a,b=(s["groups"][k+t] for t in ("control","probe"))
                frac=lambda x:f"{x}/{n}"
                y=[link(p,rel(folder)),"首次" if k else "重复",n,frac(b["bypass"]),frac(m["equal_tail"]),frac(m["same"]),
                    number(a["ttft95"],3),number(b["ttft95"],3),number(m["drop"],1)+"%"]
                y+=[number(t[z]) for z in ("tpot99","gap99") for t in (a,b)]
                lines.append("|"+"|".join(map(str,y))+"|")
    if result:
        lines+=["","## 同一路径两次访问的输出","","每个会话的 4 次访问使用相同输入和本地缓存盐。比较 PD 的两次输出、D 先查的两次输出，以及两路第二次访问的交叉输出。相同首 token 和前 8 个 token 按逐个 ID 比较。完整一致还要求拼接文本相同。共同开头长度只统计 ID，完全相同的回复计入全文长度。不同请求组的提交次序、合批和缓存状态可能不同。","","|样本|并发|配对|首 token 相同|前 8 个相同|完整一致|共同开头中位 token|","|---|---:|---|---:|---:|---:|---:|"]
        for name,z in result.items():
            n=z["c"]
            for k,label in [("control","PD 两次"),("probe","D 先查两次"),("cross","两路第二次")]:
                r=z["repeats"][k]
                if k=="cross" and sum(t["identical"] for t in r)!=z["pair"]["same"]:raise ValueError("replay mismatch")
                values=[link(root/name,name.split("/")[0]),n,label]
                values.extend(f'{sum(t["prefix"]>=j for t in r)}/{n}' for j in (1,8))
                values+=[f'{sum(t["identical"] for t in r)}/{n}',number(pct([t["prefix"] for t in r],50),1)]
                lines.append("|"+"|".join(map(str,values))+"|")
        (root/"SUFFIX.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        (root/"suffix.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(len(result),"suffix groups")

if __name__=="__main__":main()
