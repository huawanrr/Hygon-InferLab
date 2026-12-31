import json
from collections import Counter

def check(ok,*details):
    if not ok:raise ValueError(details)

def previous(d):
    from trace_parts import events,index
    table={}
    g,_=index(events(d))
    from route_report import completed
    for stage in completed(d):
        if stage=="B1":continue
        data=json.loads((d/f"long_{stage}.tier.json").read_bytes())
        seeds={v["tid"]:v for v in data["rows"] if v["saved"]}
        wakes={(v["sid"],v["visit"]["seed"]):v for v in data["rows"] if v["phase"]=="wake"}
        hints=[json.loads(t) for t in (d/f"long_{stage}.hints.jsonl").read_bytes().splitlines()]
        check(len(seeds)==len(wakes)==40 and len(hints)==data["hints"]==len({v["origin"] for v in hints}),"unmatched hints")
        rows=[]
        for h in hints:
            tid=h["origin"]
            v=seeds[tid]
            key=(h["key"],h["turn"])
            w=wakes[key]
            a,b=g[tid],g[w["tid"]]
            check(key==(v["sid"],v["turn"]) and v["visit"]["cold"] and w["turn"]==v["turn"]+1,"unpaired wake")
            put,=a["store_put"]
            retire,=b["tier_gc"]
            check(retire["origin"]==tid and retire["bytes"]==put["bytes"] and not retire["remaining"],"wrong GC")
            check(v["read_ahead"]==len(a["tier_prefetch"])<=1 and not a["prefetch_miss"],"unverified prefetch")
            ahead=sum(e["bytes"] for e in a["tier_prefetch"])
            for event in a["tier_prefetch"]:
                check(put["rank"]==v["rank"]==event["rank"] and put["bytes"]==v["archive_in"]==event["bytes"]
                    and h["issued"]-.25<=event["stamp"]<retire["stamp"] and event["seconds"]>=0,"wrong transfer")
            check(w["prefetched"]==len(b["prefetch_hit"]) and w["loaded"]==len(b["store_get"]),"unverified restore")
            check(not w["prefetched"] or (ahead and w["loaded"] and b["prefetch_hit"][0]["origin"]==tid),"unknown prewarm hit")
            delta=None
            if b["tier_miss"]:
                check(w["expired"] and w["compact"] and not w["loaded"],"unexpected prefix change")
                reason="compaction"
            else:
                delta=w["tokens"]-put["n"]
                check(delta>0 and not w["expired"],"bad boundary")
                if delta>1024:
                    check(not w["loaded"] and w["path"]=="first" and not b["tier_evict"],"unsafe large restore")
                    reason="large"
                else:reason="eligible"
            local=a["D_hit"][-1]["local"]
            check(0<=local<v["tokens"] and (v["turn"] or local==0),"unexpected initial prefix")
            rows.append(dict(tid=tid,wake=w["tid"],turn=v["turn"],local=local,reason=reason,delta=delta,ahead=ahead,
                hit=w["prefetched"],read=w["loaded"]))
        check(len(rows)==data["summary"]["cold"]["n"] and sum(bool(x["ahead"])for x in rows)==
            data["summary"]["all"]["read_ahead"],"missing prefetch origin")
        delta=[x["delta"] for x in rows if x["delta"] is not None]
        table[stage]=dict(hints=len(rows),reasons=dict(Counter(x["reason"]for x in rows)),
            prefetched=sum(bool(x["ahead"])for x in rows),bytes=sum(x["ahead"] for x in rows),
            hits=sum(x["hit"]for x in rows),reads=sum(x["read"]for x in rows),
            initial_hints=sum(x["turn"]==0 and x["local"]==0 for x in rows),
            initial_reads=sum(x["turn"]==0 and x["local"]==0 and x["ahead"]>0 for x in rows),
            range=[min(delta),max(delta)] if delta else [],rows=rows)
    return table
