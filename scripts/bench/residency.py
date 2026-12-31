from pathlib import Path
from collections import OrderedDict
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from benchmarks.trace_replayer.trace_gen import generate_trace

def simulate(events,active,capacity=2048):
    hbm=OrderedDict()
    dram=OrderedDict()
    sessions={}
    removed=0
    samples=[]
    counters=[0,0,0]
    def put(page):
        dram.pop(page,None)
        hbm[page]=1
        hbm.move_to_end(page)
        if len(hbm)>capacity:
            cold,_=hbm.popitem(last=False)
            dram[cold]=1
        if len(dram)>capacity*2:
            dram.popitem(last=False)
    for e in events:
        key=e["session_id"]
        session=sessions.setdefault(key,[])
        kind=e["event"]
        if kind=="request":
            total=e["prompt_tokens"]//256
            hit=0
            for b in session[:total]:
                if b not in hbm and b not in dram:break
                hit+=1
                counters[0 if b in hbm else 1]+=256
            counters[2]+=total*256
            if active:
                for b in session[hit:]:
                    removed+=hbm.pop(b,0)+dram.pop(b,0)
            session=session[:hit]+[(key,e["turn"],i) for i in range(hit,total)]
            sessions[key]=session
            for b in session: put(b)
        if kind in ("compaction","history_rewrite","tools_break","close"):
            keep=e.get("keep_prefix_tokens",0)//256
            if active:
                for b in session[keep:]:
                    removed+=hbm.pop(b,0)+dram.pop(b,0)
            sessions[key]=session[:keep]
        if kind=="tool_wait" and active and e["est_wait_s"]>15:
            for b in session:
                if b in hbm:
                    dram[b]=hbm.pop(b)
                    if len(dram)>2*capacity:dram.popitem(last=False)
        if kind=="wakeup" and active:
            for b in session[:64]:
                if b in dram: put(b)
        if not samples or e["ts"]-samples[-1][0]>=10:
            samples.append([e["ts"],len(hbm),len(dram),sum(counters[:2])/max(counters[2],1)])
    samples.append([events[-1]["ts"],len(hbm),len(dram),sum(counters[:2])/max(counters[2],1)])
    return dict(samples=samples,hit_tokens=counters[:2],total=counters[2],removed=removed,
                final=[len(hbm),len(dram)],capacity_pages=[capacity,2*capacity],tokens_per_page=256)

events=generate_trace(64)["events"]
result={k:simulate(events,k=="active") for k in ("lru","active")}
assert result["active"]["final"]==[0,0]
Path("results/residency.json").write_text(json.dumps(result))
for k,v in result.items():print(k,v["final"],v["removed"],sum(v["hit_tokens"])/v["total"])
