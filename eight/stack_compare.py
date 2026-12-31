from hashlib import sha256
import json
import sys

from serving.engine import directory
from serving.smoke import traces
from serving.tests.verify import read,rows
from serving.tests.stack_overlap import check


def summarize(d,name):
    g=traces(d)
    evidence=read(d/(name+".audit.json"))
    records=rows(d/(name+".jsonl"))
    assert evidence==check(records,g,evidence["spec_decode"],"interactive")
    key=evidence["join_id"]
    t=g[key]
    transfer,=t["hetero"]
    hit,=t["D_hit"]
    route=records[-1]
    assert route["tid"]==key and transfer["external"]+hit["local"]==transfer["n"]==route["usage"]["prompt_tokens"]-1
    return dict(tag=d.name,rank=route["rank"],n=transfer["n"],answer=route["rows"][0]["text"],
                local=hit["local"],external=transfer["external"],bytes=transfer["bytes"],events=[
                    t[k][0] for k in ("agent_import","D_hit","draft_import","witnessed_reuse","hetero","release") if t[k]])


def compare(before,current):
    older=read(before/"manifest.json")["sources"]
    newer=read(current/"manifest.json")["sources"]
    for key,digest in older.items():
        assert sha256((before/"at_launch"/key).read_bytes()).hexdigest()==digest
    report=dict(original_files=len(older),current_files=len(newer),
                changes=sorted(k for k in older.keys()|newer.keys() if older.get(k)!=newer.get(k)),cases={})
    for name in ("overlap","same"):
        prior= summarize(before,name)
        now=summarize(current,name)
        assert all(now[k]==prior[k] for k in ("rank","n","answer"))
        assert prior["external"]-now["external"]==1056 and now["external"]==26
        report["cases"][name]=dict(prior=prior,current=now,
            reduction_pct=round(100*(1-now["bytes"]/prior["bytes"]),3))
    with (current/"baseline.json").open("x") as f:json.dump(report,f,indent=2)
    print("STACK_COMPARE",[(k,v["prior"]["bytes"],v["current"]["bytes"],v["reduction_pct"]) for k,v in report["cases"].items()])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    compare(directory(sys.argv[1]),directory(sys.argv[2]))
