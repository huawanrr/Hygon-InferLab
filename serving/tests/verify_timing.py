import json
import sys

from serving.smoke import audit,traces
from .continuation import evaluate
from .verify import EVIDENCE,read,rows
from .verify_reuse import idle,launched


def repeated(d):
    if not __debug__:raise RuntimeError("Enable assertions")
    manifest=read(d/"manifest.json")
    launched(manifest)
    assert manifest["sources"]==read(EVIDENCE/"agent04/manifest.json")["sources"]
    assert manifest["commands"]==read(EVIDENCE/"agent04/manifest.json")["commands"]
    g=traces(d)
    probe=rows(d/"probe.jsonl")
    assert [r["case"] for r in probe]==["plain"] and audit(probe,g)==read(d/"probe.audit.json")
    all_rows=list(probe)
    salts=set()
    report={}
    for group in ("first","second"):
        rec=rows(d/(group+".jsonl"))
        values=evaluate(rec,g)
        assert values==read(d/(group+".audit.json"))
        assert not {r["salt_hash"] for r in values}.intersection(salts)
        salts.update(r["salt_hash"] for r in values)
        all_rows.extend(rec)
        timings=[r["ttft_ms"] for r in values]
        stages={}
        for r in values:
            for b in r["p_batches"]:
                old=stages.setdefault(str(b["step"]),b)
                assert old==b
        report[group]=dict(ttft_ms=timings,under_1500=sum(v<1500 for v in timings),
                    p_ms=[r["p_ms"] for r in values],d_local=[r["d_local"] for r in values],
                    client_elapsed_ms=[r["elapsed_ms"] for r in values],
                    p_batches=list(stages.values()))
    assert len(salts)==8
    ids={v["tid"] for v in all_rows}
    assert len(ids)==len(all_rows)==17
    assert {k for k,v in g.items() if v["P_out"]}==ids=={k for k,v in g.items() if v["release"]}
    logs=[json.loads(r) for r in (d/"8102.log").read_bytes().splitlines() if r.startswith(b"{")]
    assert len(logs)==17 and all(v["ok"] for v in logs) and {v["id"] for v in logs}==ids
    live=read(d/"active.json")
    assert live["published"]==live["released"]==live["state"]["counters"]["completed"]==17
    assert not live["pending"] and not any(p["active"] for p in live["state"]["pools"].values())
    assert live["api"]["8100"]["devices"]=="0,1,2,3" and live["api"]["8101"]["devices"]=="4,5,6,7"
    assert all(live["api"][port]["matches_manifest"] for port in ("8100","8101"))
    idle(d)
    return report


def main():
    d=EVIDENCE/"agent05"
    output=d/"timing.json"
    value=repeated(d)
    if sys.argv[1:]==["--write"]:
        with output.open("x") as f:json.dump(value,f,indent=2)
    elif sys.argv[1:]:raise ValueError("Unexpected arguments")
    assert read(output)==value
    print("TIMING_CHECK",json.dumps(value,sort_keys=True))


if __name__=="__main__":main()

