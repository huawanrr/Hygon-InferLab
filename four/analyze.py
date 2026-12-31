from pathlib import Path
from run_live_agent_bench import percentile
import json, sys

def stats(rows,wall):
    ok=sum(x["ttft_s"]<2 and x["tpot_s"] is not None and x["tpot_s"]<.05 for x in rows)
    return dict(n=len(rows),ok=ok,per_s=round(ok/wall,4),ttft95=percentile([x["ttft_s"] for x in rows],95),
                tpot95=percentile([1000*x["tpot_s"] for x in rows if x["tpot_s"] is not None],95))

def analyze(path):
    data=json.loads(path.read_text())
    rows,m=data["records"],data["summary"]
    assert not m["failed"] and len(rows)==m["succeeded"]
    assert len(set((x["session"],x["turn"]) for x in rows))==len(rows)
    res={"label":m["label"],"throughput":m["output_tok_per_s"],"hit":m["prefix_cache_hit_rate"]}
    for name,cond in [("all",lambda x:True),("first",lambda x:x["turn"]==0),
                      ("break",lambda x:x["is_break"]),("follow",lambda x:x["turn"] and not x["is_break"])]:
        res[name]=stats([x for x in rows if cond(x)],m["wall_s"])
    return res

if __name__=="__main__":
    for directory in sys.argv[1:]:
        root=Path(directory)
        results=[analyze(p) for p in sorted((p for p in root.glob("c[0-9]*.json") if p.stem[1:].isdigit()),key=lambda p:int(p.stem[1:]))]
        (root/"analysis.json").write_text(json.dumps(results,indent=2))
        for r in results: print(r["label"],r["all"],r["first"]["ttft95"],r["follow"]["ttft95"],r["break"]["ttft95"])
