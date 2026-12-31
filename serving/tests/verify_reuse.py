import json
import re
import sys

from serving.smoke import traces,audit,SUITES
from . import ranks,reuse_probe
from .verify import EVIDENCE,checks,read,rows


def release(g,failures):
    assert len(failures)==4
    states={v["variant"]:v["status"] for v in failures}
    assert states==dict(schema=400,invalid=400,lost=503,disconnect="client_disconnected")
    elapsed={}
    for row in failures:
        t=g[row["tid"]]
        given,=t["P_out"]
        ack,=t["release"]
        assert given["published"] and not ack["expired"] and not t["agent_import"] and not t["hetero"]
        assert row["ack"] and not row["expired"] and not row["active"] and not row["pending_files"]
        if row["owner"]=="D_reject":
            cancelled,=t["agent_recompute"]
            assert cancelled["state"]=="cancelled" and t["D_out"][0]["computed"]==0
        else:
            assert not t["D_in"] and row["control"]=="cancelled"
        delta=ack["stamp"]-given["stamp"]
        assert 0<=delta==row["elapsed"]<6
        elapsed[row["variant"]]=round(delta*1000,3)
    return elapsed


def idle(d):
    raw=(EVIDENCE/"records"/(d.name+"_idle.log")).read_bytes()
    memory=re.findall(rb"HCU\[(\d)\].*Used Memory \(MiB\): (\d+)",raw)
    assert [(int(k),int(v)) for k,v in memory]==[(i,2) for i in range(8)]
    final,=[json.loads(r) for r in raw.splitlines() if r.startswith(b"{")]
    assert set(final)=={"8100","8101","8102"} and all(not r["ok"] and r["pid"] is None for r in final.values())
    assert (d/"stopped.done").exists()


def launched(manifest):
    import hashlib
    original=manifest["sources"]
    location=EVIDENCE/"agent04/at_launch"
    assert len(original)==31
    for key,want in original.items():
        path=(location/key).resolve()
        assert path.is_relative_to(location.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==want


def attest(d,baseline):
    if not __debug__:raise RuntimeError("Assertions required")
    manifest=read(d/"manifest.json")
    launched(manifest)
    assert manifest["branch"]["sitecustomize"] is False
    scheduler=manifest["branch"]["decode_scheduler"]
    assert scheduler=="serving.scheduler.AgentDecodeScheduler" and scheduler in manifest["commands"]["8101"]
    assert scheduler not in manifest["commands"]["8100"]
    live=read(d/"active.json")
    assert live["api"]["8100"]["devices"]=="0,1,2,3" and live["api"]["8101"]["devices"]=="4,5,6,7"
    assert all(live["api"][q]["matches_manifest"] for q in ("8100","8101"))
    assert all(not p["experiment_hooks"] for p in live["api"].values())
    assert live["shards"]==[[i,40000896,384,3] for i in range(4)]
    assert not live["pending"] and live["published"]==live["released"]
    assert not any(x["active"] or x["work"] for x in live["state"]["pools"].values())
    g=traces(d)
    records=[]
    evidence=[]
    for suite,cases in SUITES.items():
        group=rows(d/(suite+".jsonl"))
        assert [r["case"] for r in group]==cases
        measured=audit(group,g)
        assert measured==read(d/(suite+".audit.json"))
        records+=group
        evidence+=measured
    assert len(records)==18 and len(evidence)==17
    assert {v["rank"] for v in evidence}==set(range(4))
    assert [r["case"] for r in records if r["route"]!="pd-native-output"]==["multi"]
    sequence={r["case"]:r for r in records}
    assert sequence["seed_again"]["lane"]=="warm" and sequence["seed_again"]["estimate"]=="0"
    page={p["case"]:p for p in evidence if p["case"] in SUITES["pages"]}
    cold,warm,rewrite=[page[k] for k in SUITES["pages"]]
    old=baseline["warm"]
    assert cold["d_local"]==rewrite["d_local"]==old["d_local"]==0
    assert old["prompt"]==warm["prompt"] and old["rank"]==warm["rank"]
    assert old["p_local"]==warm["p_local"] and old["bytes"]>warm["bytes"]>0 and warm["d_local"]>=2112
    for v in rows(EVIDENCE/"agent03/pages.jsonl"):
        sample=sequence[v["case"]]
        assert sample["rows"]==v["rows"] and sample["usage"]==v["usage"] and sample["lane"]==v["lane"]
    special=rows(d/"reuse.jsonl")
    proofs=reuse_probe.check(special,g)
    assert proofs==read(d/"reuse.audit.json")
    records+=special
    evidence+=proofs
    parallel=rows(d/"ranks.jsonl")
    compared=ranks.verify(parallel,g)
    assert compared==read(d/"ranks.audit.json")
    records+=[r for r in parallel if r["route"]!="direct"]
    evidence+=audit(parallel,g)
    assert len(records)==33 and len(evidence)==31
    tids={r["tid"] for r in records}
    assert len(tids)==len(records)
    completed=[json.loads(t) for t in (d/"8102.log").read_bytes().splitlines() if t.startswith(b"{")]
    assert len(completed)==len(records) and {v["id"] for v in completed}==tids
    assert all(v["event"]=="request" and v["ok"] for v in completed)
    assert live["state"]["counters"]["completed"]==len(records)
    for r in evidence:
        t=g[r["tid"]]
        assert not t["agent_invalid_page"]
        receipt,=t["D_out"]
        assert receipt["computed"]>=r["prompt"]
        if r["bytes"]:
            plan,=t["hybrid_alloc"]
            transfer,=t["hetero"]
            assert plan["groups"]==transfer["groups"]
            assert plan["local"]==r["d_local"] and plan["external"]==transfer["external"]
            assert plan["local"]+plan["external"]==r["prompt"]-1
        if r["prompt"]>1057:
            hit,=t["hybrid_hit"]
            assert hit["local"]==r["d_local"]
            assert hit["local"]+hit["external"]==r["prompt"]-1
            assert not hit["diverged"] or hit["external"]>0
    failures=read(d/"abort.json")
    errors=release(g,failures)
    published={r["tid"] for r in evidence+failures}
    assert {tid for tid,t in g.items() if t["P_out"]}==published
    assert {tid for tid,t in g.items() if t["release"]}==published
    assert len(published)==live["published"]==len(evidence)+4
    statusfile=EVIDENCE/"records"/(d.name+"_stop.log")
    status,=[json.loads(v) for v in statusfile.read_bytes().splitlines() if v.startswith(b"{")]
    assert set(status)=={"8100","8101","8102"} and all(not r["ok"] and r["pid"] is None for r in status.values())
    idle(d)
    pg=read(EVIDENCE/"local/pg8.json")
    assert pg["sessions_after_restart"]==pg["counters"]["accepted_warm"]==1
    assert pg["same_rank"] and pg["db_off_chat"]==pg["db_off_health"]==503
    assert pg["conflict"]==409 and pg["cold"]==429 and pg["generated"]==2
    w=read(EVIDENCE/"worker_final.json")
    assert w["no_generation_retry"] and w["replacement"] in w["ready"] and w["replacement"] not in w["original"]
    assert w["prior_session"]=="warm" and w["immediate_conflict"]==409 and w["orphan"]=="expired"
    return dict(main=18,reuse=7,rank_pairs=4,gateway_logged=len(completed),ack=live["released"],
         active=0,errors_ms=errors,old_bytes=old["bytes"],warm=warm,external=g[warm["tid"]]["hetero"][0]["external"],
         reduction_pct=round(100*(1-warm["bytes"]/old["bytes"]),3),
         stopped=True,direct_equal=[v["rank"] for v in compared if v["direct_equal"]])


def main():
    baseline=checks(EVIDENCE/"agent03")
    d=EVIDENCE/"agent04"
    current=attest(d,baseline)
    result=d/"functional.json"
    if sys.argv[1:]==["--write"]:
        with result.open("x") as f:json.dump(current,f,indent=2)
    elif sys.argv[1:]:raise ValueError("Unexpected arguments")
    assert current==read(result)
    print("REUSE_CHECK",json.dumps(current,sort_keys=True))


if __name__=="__main__":main()

