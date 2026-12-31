import hashlib
import json
from pathlib import Path
import sys

from serving.smoke import audit,SUITES,traces

ROOT=Path(__file__).resolve().parents[2]
EVIDENCE=ROOT/"results"/"agent"

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines() if v.strip()]

def checks(d):
    if not __debug__:raise RuntimeError("Verification requires assertions")
    live=read(d/"active.json")
    manifest=read(d/"manifest.json")
    assert len(manifest["sources"])==29
    for name,expected in manifest["sources"].items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert hashlib.sha256((d/"at_launch"/name).read_bytes()).hexdigest()==expected
    assert manifest["branch"]["sitecustomize"] is False
    assert live["api"]["8100"]["devices"]=="0,1,2,3" and live["api"]["8101"]["devices"]=="4,5,6,7"
    assert all(live["api"][q]["matches_manifest"] for q in ("8100","8101"))
    assert all(not p["experiment_hooks"] for p in live["api"].values())
    assert live["shards"]==[[i,40000896,384,3] for i in range(4)]
    assert live["pending"]==[] and live["published"]==live["released"]
    assert (d/"stopped.done").is_file()
    seen=set()
    responses={}
    proofs=[]
    g=traces(d)
    for suite,cases in SUITES.items():
        messages=rows(d/(suite+".jsonl"))
        assert [r["case"] for r in messages]==cases
        validation=audit(messages,g)
        assert validation==read(d/(suite+".audit.json"))
        proofs.extend(validation)
        for r in messages:
            assert r["case"] not in responses and r["tid"] not in seen
            seen.add(r["tid"])
            responses[r["case"]]=r
    assert len(seen)==18 and len(proofs)==17
    assert {row["rank"] for row in proofs}==set(range(4))
    assert all(row["graph"] and row["released"] and row["bytes"]>0 for row in proofs)
    ordinary=responses["multi"]
    assert ordinary["route"]=="native" and not g.get(ordinary["tid"])
    assert len(ordinary["rows"])==2
    assert all(r["route"]=="pd-native-output" for r in responses.values() if r["case"]!="multi")
    a,b=responses["seed"],responses["seed_again"]
    assert a["usage"]["prompt_tokens"]<545 and a["rank"]==b["rank"] and b["lane"]=="warm" and b["estimate"]=="0"
    assert a["rows"][0]["ids"]==b["rows"][0]["ids"]
    assert [responses[v]["lane"] for v in ("cold","warm","rewrite")]==["cold","warm","cold"]
    warm,=[x for x in proofs if x["case"]=="warm"]
    assert warm["p_local"]>0
    for r in proofs:
        if r["case"] in ("cold","rewrite"):assert r["p_steps"] and max(r["p_steps"])<=1584
    failures=read(d/"abort.json")
    assert {f["variant"]:f["status"] for f in failures}==dict(schema=400,invalid=400,lost=503,disconnect="client_disconnected")
    assert len(failures)==4
    def release(tid):
        h=g[tid]
        published,=h["P_out"]
        retired,=h["release"]
        assert published["published"] and not retired["expired"] and not h["agent_import"] and not h["hetero"]
        delta=retired["stamp"]-published["stamp"]
        assert 0<=delta<6.
        return delta
    for value in failures:
        tid=value["tid"]
        assert tid not in seen
        seen.add(tid)
        assert value["ack"] and not value["expired"] and not value["active"] and not value["pending_files"]
        assert release(tid)==value["elapsed"]
        if value["owner"]=="D_reject":
            assert g[tid]["agent_recompute"][0]["state"]=="cancelled" and g[tid]["D_out"][0]["computed"]==0
        else:assert not g[tid]["D_in"] and value["control"]=="cancelled"
    early=[tid for tid in g if tid not in seen and g[tid]["P_out"]]
    for tid in early:
        assert g[tid]["agent_recompute"][0]["state"]=="cancelled" and not g[tid]["D_out"][0]["computed"]
        release(tid)
    assert len(proofs)+len(failures)+len(early)==live["published"]
    assert live["state"]["counters"]["completed"]==18 and not any(x["active"] for x in live["state"]["pools"].values())
    router=[json.loads(x) for x in (d/"8102.log").read_bytes().splitlines() if x.startswith(b"{")]
    reported={q["id"] for q in router}
    assert len(router)==len(reported)==16 and all(q["event"]=="request" and q["ok"] for q in router)
    assert reported<={r["tid"] for r in responses.values()}
    missing=sorted(k for k,r in responses.items() if r["tid"] not in reported)
    assert missing==["rewrite","thinking"] and all(responses[k]["stream"] for k in missing)
    for k,r in responses.items():
        if k!="multi":
            record,=g[r["tid"]]["D_out"]
            assert record["computed"]>=r["usage"]["prompt_tokens"]
    retired=EVIDENCE/"records"/(d.name+"_stop.log")
    status,=[json.loads(line) for line in retired.read_bytes().splitlines() if line.startswith(b"{")]
    assert set(status)=={"8100","8101","8102"} and all(not r["ok"] and r["pid"] is None for r in status.values())
    db=read(EVIDENCE/"local/pg7.json")
    assert [db["gateways"],db["conflict"],db["cold"],db["db_off_health"],db["db_off_chat"],db["sessions_after_restart"]]==[2,409,429,503,503,1]
    assert db["same_rank"] and db["follow"]=="warm" and db["generated"]==2
    proxy=read(EVIDENCE/"stage07/worker.json")
    assert proxy["replacement"] in proxy["ready"] and proxy["replacement"] not in proxy["original"]
    assert proxy["no_generation_retry"] and proxy["counters"]["expired"]==1 and proxy["immediate_conflict"]==409
    return dict(accepted=18,gateway_logged=len(router),missing_gateway_logs=missing,transfers=len(proofs),ranks=sorted({r["rank"] for r in proofs}),
                transferred_bytes=sum(r["bytes"] for r in proofs),native=1,seed_equal=True,
                first_prompt=a["usage"]["prompt_tokens"],seed_follow=b["lane"],seed_estimate=int(b["estimate"]),
                warm=warm,errors_ms={r["variant"]:round(r["elapsed"]*1000,3) for r in failures},
                initial_d_reject_ms=[round(release(tid)*1000,3) for tid in early],reclaimed=live["released"],
                held=len(live["pending"]),gateway_children=len(proxy["ready"]),pg_recovery=True,stopped=True)

def main():
    root=EVIDENCE/"agent03"
    current=checks(root)
    summary=root/"functional.json"
    if sys.argv[1:]==["--write"]:
        with summary.open("x") as f:json.dump(current,f,indent=2)
    elif sys.argv[1:]:raise ValueError("Unexpected arguments")
    assert read(summary)==current
    print("AGENT_CHECK",json.dumps(current,sort_keys=True))

if __name__=="__main__":main()
