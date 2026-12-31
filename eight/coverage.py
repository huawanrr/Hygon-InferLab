from pathlib import Path
from collections import Counter
import json
import sys
from trace_parts import events,index,parts,summarize

def evaluate(root,path):
    groups,routes=index(events(root))
    dataset=json.loads(path.read_text())
    salt=dataset["summary"]["settings"]["salt"]
    missing=[]
    rows=[]
    for r in dataset["records"]:
        k=(salt+"-"+str(r["session"]),r["turn"])
        e=routes.get(k)
        if not e:
            missing.append([r["session"],r["turn"]])
            continue
        metrics=parts(e,groups[e["tid"]])
        rows.append({**r,**metrics})
    info=dict(raw=len(dataset["records"]),joined=len(rows),missing=missing,
        rank_hist=dict(Counter(r["ranks"] for r in rows)),follow=summarize([r for r in rows if r["turn"] and not r["is_break"]]))
    print(path.name,info["raw"],info["joined"],info["missing"][:6])
    path.with_suffix(".coverage.json").write_text(json.dumps(info,indent=2))

if __name__=="__main__":evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
