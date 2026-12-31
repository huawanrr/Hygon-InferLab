from answer_check import first_difference,score
from trace_parts import events,index
from report import link,load,number,root

def row(*items):
    return "|"+"|".join(map(str,items))+"|"

def answer_paths(d,case,g,r,seen,expected):
    i=case["i"]
    targets={"direct":(8101,0),"repeat":(8101,0),"warm":(8101,0),"producer":(8100,None),"pd":(8102,0),"pd_repeat":(8102,0)}
    if set(case["trials"])!=set(targets):raise ValueError("incomplete trials")
    samples={}
    hits=0
    for key,correct in case["trials"].items():
        v=load(d/"first_answers"/f"{i}_{key}.json")
        if (v["port"],v["rank"])!=targets[key] or not v["id"] or v["id"] in seen:raise ValueError("wrong or duplicate answer path")
        seen.add(v["id"])
        if v["usage"]["prompt_tokens"]!=expected["usage"]["prompt_tokens"]:raise ValueError("answer input length")
        if not (d.name=="hjoin" and "prompt_hash" not in v):
            if not expected["prompt_hash"] or v["prompt_hash"]!=expected["prompt_hash"]:raise ValueError("answer prompt changed")
        if v["port"]==8102:
            rec=r[v["id"]+"-0",0]
            tr=g[rec["tid"]]
            if (rec["path"]!="first" or rec["tid"] in seen or not tr["D_rank_batch"]
                or tr["D_rank_batch"][0]["rank"]!=0 or tr["load_invalid"]):
                raise ValueError("invalid answer handoff")
            seen.add(rec["tid"])
        evidence(v)
        if v["correct"]!=correct or correct!=bool(score(i,v["text"]) and v["finish"]=="stop"):raise ValueError("score changed")
        samples[key]=v
        hits+=int(correct)
    pairs={a+"__"+b:first_difference(samples[a],samples[b]) for a,b in (
        ("direct","repeat"),("direct","producer"),("direct","pd"),("warm","pd"),("pd","pd_repeat"))}
    if pairs!=case["pairs"]:raise ValueError("answer comparisons changed")
    return hits

def evidence(v):
    import math
    if not len(v["ids"])==v["usage"]["completion_tokens"]==len(v["logp"])==len(v["candidates"])>0:raise ValueError("missing probabilities")
    if not all(math.isfinite(x) for x in v["logp"]) or any(not c or not all(math.isfinite(z["logprob"]) for z in c) for c in v["candidates"]):
        raise ValueError("nonfinite probabilities")

def audit(d):
    g,r=index(events(d))
    base=d/"graph_pair"
    native=load(d/"manifest.json")["env"].get("BW_MTP_JOIN")=="1"
    checks=[]
    seen=set()
    for i,question in enumerate([0,1,2,3,2]):
        replies=[]
        ids=[]
        for path,port,mode in (("graph",8102,"graph"),("eager",8102,"off"),("direct",8101,None)):
            sample=load(base/f"{i}_{path}.json")
            if (sample["rank"],sample["port"],sample["join"])!=(0,port,mode):raise ValueError("wrong graph pair")
            evidence(sample)
            if not sample["id"] or sample["id"] in seen:raise ValueError("duplicate graph sample")
            seen.add(sample["id"])
            if sample["correct"]!=bool(score(question,sample["text"]) and sample["finish"]=="stop"):raise ValueError("answer mismatch")
            replies.append(sample)
            if port==8101:continue
            record=r[sample["id"]+"-0",0]
            tid=record["tid"]
            trace=g[tid]
            joins=trace["draft_join"] if native else trace["first_graph"]
            if native and (trace["first_graph"] or len(trace["draft_import"])!=1):raise ValueError("invalid native input proof")
            if record["path"]!="first" or len(joins)!=int(path=="graph") or any(not e["graph"] for e in joins):
                raise ValueError(("missing replay",d,i,path))
            if not trace["D_rank_batch"] or trace["D_rank_batch"][0]["rank"]!=0 or trace["load_invalid"]:
                raise ValueError("rank mismatch or invalid import")
            if tid in seen:raise ValueError("duplicate handoff")
            seen.add(tid)
            ids.append(tid)
        a,b,c=replies
        n=a["usage"]["prompt_tokens"]
        if len({(v["input_hash"],v["prompt_hash"],v["usage"]["prompt_tokens"]) for v in replies})!=1 or i==4 and n<50000:
            raise ValueError(("graph input mismatch",d,i))
        checks.append(dict(i=i,n=n,tids=ids,graph=first_difference(a,b),direct=first_difference(a,c),
            answers=[v["correct"] for v in replies],stop=[v["finish"] for v in replies]))
    if checks!=load(base/"summary.json"):raise ValueError(("stale graph summary",d))
    four=load(d/"first_answers"/"summary.json")
    if [v["i"] for v in four]!=list(range(4)):raise ValueError("four questions required")
    hits=0
    for case in four:
        i=case["i"]
        hits+=answer_paths(d,case,g,r,seen,load(base/f"{i}_direct.json"))
    return dict(complete=hits,rows=checks)

def graph_table(lines,data,detail=False):
    if not data:return
    lines+=["","## 首字交接与长文对拍","","固定 D 池 rank 0，分别走 P 出首字并启用交接图、关闭交接图、D 直连。每题使用相同提示和独立缓存盐。图开关对照只改变交接时的执行路径。直连还改变了预填并行方式。完整四题另按直连、复测、热缓存、P 端、分离部署及其复测计 24 次，要求答案正确且自然结束。","",
        "|部署|完整四题|长文输入 token|三路径正确|对照|文本与 token 一致|严格通过|一致样本最大 Δ|分叉前共有 token 最大 Δ|",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for name,value in data.items():
        rows=value["rows"]
        for key,label in (("graph","开图 vs 关图"),("direct","开图 vs D 直连")):
            same=[v[key] for v in rows if v[key]["same"]]
            diff=max((v["prefix_logp_max"] for v in same),default=None)
            mismatch=max((v[key]["prefix_logp_max"] for v in rows if not v[key]["same"] and v[key]["shared"]),default=None)
            lines.append(row(link(root/name/"graph_pair/summary.json",name),link(root/name/"first_answers/summary.json",str(value["complete"])+"/24"),
                f'{rows[-1]["n"]:,}',f'{sum(sum(v["answers"]) for v in rows)}/15',label,f"{len(same)}/5",
                str(sum(r["strict"] for r in same))+"/5",number(diff,7),number(mismatch,7)))
    lines+=["","严格通过要求完整文本、token ID 一致，所选 token 的最大 logprob 绝对差不超过 0.001。分叉样本只统计首次分歧之前的共同 token，横线表示没有可比位置。完整四题核对响应端口、请求唯一性和分离部署的路由。hjoin 缺少四题的提示哈希，只保留内容检查和长度比对。五个输入仅覆盖这组样本。"]
    if not detail:return
    lines+=["","|部署|输入 token|比较|共同生成前缀|前缀最大 Δ|首位置 Top-5 交集|交集最大 Δ|","|---|---:|---|---:|---:|---:|---:|"]
    for name,value in data.items():
        for c in value["rows"]:
            for key,label in (("graph","开图 vs 关图"),("direct","开图 vs D 直连")):
                v=c[key]
                lines.append(row(link(root/name/"graph_pair"/f'{c["i"]}_{key}.json',name),c["n"],label,v["shared"],number(v["prefix_logp_max"],7),
                    v["top5_common"],number(v["top5_max"],7)))
