from pathlib import Path
from run_live_agent_bench import percentile
import json,sys

def collect(root):
    seen={}
    rows=[]
    for file in sorted(root.glob("*/c*.json")):
        if not file.stem[1:].isdigit():continue
        data=json.loads(file.read_text())
        s=data["summary"]
        if s["failed"]:
            print("excluded",file,s["failed"])
            continue
        r=data["records"]
        c=s["concurrency"]
        gap=s["settings"].get("arrival_span",0)
        assert len(r)==s["succeeded"]==s["total_requests"]==8*c
        inputs=sorted((x["session"],x["turn"],x["is_break"],x["prompt_tokens"],x.get("arrival_s",0)) for x in r)
        assert seen.setdefault((c,gap),inputs)==inputs,file
        assert len({(i,j) for i,j,*_ in inputs})==len(r)
        follow=[x for x in r if x["turn"]>0 and not x["is_break"]]
        assert all(x["out_chars"]>0 and x["completion_tokens"] and x["tpot_s"] is not None for x in r)
        ok=sum(x["ttft_s"]<2 and x["tpot_s"]<.05 for x in r)
        assert round(ok/len(r)*100,2)==s["slo_goodput_pct"]
        row=dict(name=file.parent.name,c=c,gap=gap,n=len(r),ok=ok,good=s["slo_goodput_pct"],rate=s["slo_req_per_s"],tps=s["output_tok_per_s"],
            first95=percentile([x["ttft_s"] for x in r if x["turn"]==0],95),
            follow95=percentile([x["ttft_s"] for x in follow],95),tpot99=s["tpot_p99_ms"],hit=s["prefix_cache_hit_rate"])
        trace=file.with_suffix(".parts.json")
        if trace.exists():
            allparts=json.loads(trace.read_text())["summary"]
            row.update(bytes=allparts["bytes"],ppd=allparts["all"]["ppd"],follow=allparts["follow"])
        rows.append(row)
    for r in rows:
        a=next((a for a in rows if a["name"] in ("dp","dp_gap") and (a["c"],a["gap"])==(r["c"],r["gap"])),None)
        r["gate"]=bool(a and r["follow95"]<1.5 and r["tpot99"]<45 and r["good"]>a["good"] and r["rate"]>a["rate"])
    return rows

if __name__=="__main__":
    root=Path(sys.argv[1])
    rows=collect(root)
    (root/"metrics.json").write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(*(r[k] for k in ("name","c","gap","follow95","tpot99","good","rate","tps","hit","gate")))
