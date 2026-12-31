from pathlib import Path
from collections import defaultdict
import json,sys

def compare(d):
    rows=json.loads((d/"diagnostics.json").read_text())
    pairs=json.loads((d/"parity_both.json").read_text())
    events=[json.loads(x) for x in (d/"trace.jsonl").read_text().splitlines()]
    context=[e for e in events if e["kind"]=="ngram" and e["offset"]>=2]
    assert all(e["expected"]==e["observed"] for e in context)
    digests=defaultdict(dict)
    for e in events:
        if e["kind"]=="digest":
            for t in e["tid"]:digests[t][e["rank"]]=e["bytes"]
    assert digests and all(set(r)==set(range(4)) for r in digests.values())
    assert len(rows)==len(pairs)==4
    by_id={e["tid"]:e for e in events if e["kind"]=="D_alloc" and e["external"]>0}
    transfers={t:dict(length=by_id[t]["n"],external=by_id[t]["external"],bytes=sum(v.values())) for t,v in digests.items()}
    result=dict(ngram_checked=len(context),ngram_mismatches=sum(e["expected"]!=e["observed"] for e in context),
        digests=transfers,diagnostic_tokens=sum(r["match"] for r in rows),diagnostic_strict=sum(r["passed"] for r in rows),
        parity_tokens=sum(r["match"] for r in pairs),parity_strict=sum(r["strict"] for r in pairs),
        diagnostic_logp=[r["max_abs_logp"] for r in rows],parity_logp=[r["max_abs_logp"] for r in pairs],
        repeat_logp=[r["repeat_vs_direct"]["max_abs_logp"] for r in rows],
        producer_logp=[r["p_vs_direct"]["max_abs_logp"] for r in rows],
        final_top5={k:[(x["token"],x["logprob"]) for x in rows[-1][k]["top5"]] for k in ("direct","producer","pd","repeat")})
    (d/"quality.json").write_text(json.dumps(result,indent=2))
    return result

if __name__=="__main__": print(compare(Path(sys.argv[1])))
