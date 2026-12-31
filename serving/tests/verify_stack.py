import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from serving.engine import directory,sources
from serving.smoke import SUITES,traces,audit
from . import stack_tools,stack_probe,stack_overlap
from .verify import read,rows
from .verify_reuse import release


def validate_sources(d):
    manifest=read(d/"manifest.json")
    assert manifest["profile"]=="interactive" and manifest["sources"]==sources("interactive")
    assert not manifest["branch"]["sitecustomize"]
    for port,devices in (("8100","0,1,2,3"),("8101","4,5,6,7")):
        cmd=manifest["commands"][port]
        assert json.loads(cmd[cmd.index("--speculative-config")+1])=={"method":"mtp","num_speculative_tokens":1}
        assert json.loads(cmd[cmd.index("--kv-transfer-config")+1])["kv_connector"]=="StackConnector"
        assert cmd[cmd.index("--host")+1]=="127.0.0.1" and "--no-async-scheduling" in cmd
    opt=manifest["options"]
    assert opt["BW_STORE"]==opt["BW_STORE_VERIFY"]==opt["BW_MTP_JOIN"]=="1"
    assert opt["BW_NUMA"]=="bind:2,2,5,5" and opt["BW_FIRST_GRAPH"]=="0"
    return manifest


def inspect_stack(d):
    if not __debug__:raise RuntimeError("Enable assertions")
    manifest=validate_sources(d)
    live=read(d/"active.json")
    cfg,=read(d/"pools.json")
    assert cfg["profile"]=="interactive" and cfg["slots"]==4
    state=live["state"]["pools"][cfg["name"]]
    assert live["state"]["ready"] and state["ready"] and not state["active"]
    assert state["guarded_ppd_tokens"]==1024 and state["mtp_tokens"]==1 and state["mooncake"] and state["prefix_protection"]
    for port,devices in (("8100","0,1,2,3"),("8101","4,5,6,7")):
        expected=live["api"][port]
        assert expected["matches_manifest"] and not expected["experiment_hooks"] and expected["devices"]==devices
    assert len(live["shards"])==4 and all(row[2:]==[384,3] for row in live["shards"])
    g=traces(d)
    gateway=[]
    suites=[]
    for suite,names in SUITES.items():
        rr=rows(d/(suite+".jsonl"))
        assert [r["case"] for r in rr]==names
        proofs=audit(rr,g)
        assert proofs==read(d/(suite+".audit.json"))
        assert all(r["route"]==("native" if r["case"]=="multi" else "pd-native-output") for r in rr)
        assert all(r["graph"] and r["released"] for r in proofs)
        suites.extend(proofs)
        gateway.extend(rr)
    assert len(gateway)==18 and len(suites)==17 and {r["rank"] for r in suites}==set(range(4))
    details={}
    for name,verify in (("stack",stack_probe.check),("agent_tools",stack_tools.check),
                        ("overlap",stack_overlap.check),("same",stack_overlap.check)):
        rr=rows(d/(name+".jsonl"))
        proof=read(d/(name+".audit.json"))
        assert verify(rr,g,proof["spec_decode"],"interactive")==proof
        details[name]=proof
        for r in rr:
            if r.get("route")!="direct":gateway.append(r)
    failures=rows(d/"miss.jsonl")
    a,missing,big=failures
    assert a["archive"]=="requested" and g[a["tid"]]["tier_commit"][0]["success"]
    assert missing["decision"]=="archive_unavailable" and big["decision"]=="archive_suffix"
    for row in failures:
        group=g[row["tid"]]
        assert row["route"]=="pd-native-output" and len(group["P_in"])==len(group["D_in"])==1 and not group["store_get"]
        assert row["rows"][0]["text"].strip()==("42" if row==a else "48")
    gateway.extend(failures)
    errors=release(g,read(d/"abort.json"))
    gateway_ids={r["tid"] for r in gateway}
    assert len(gateway)==len(gateway_ids)==35
    logged={}
    for line in (d/"8102.log").read_text(encoding="utf8").splitlines():
        if not line.startswith("{"):continue
        record=json.loads(line)
        if record.get("event")=="request" and record["id"] in gateway_ids:
            assert record["id"] not in logged and record["ok"]
            logged[record["id"]]=record
    assert set(logged)==gateway_ids
    for row in gateway:
        info=logged[row["tid"]]
        assert info["route"]==row.get("route","pd-native-output") and info["n"]==row["usage"]["prompt_tokens"]
        if row.get("route")=="native":continue
        group=g[row["tid"]]
        assert not any(group[k] for k in ("transfer_error","D_recompute","D_fallback","agent_recompute","load_invalid"))
        assert len(group["D_in"])==len(group["D_out"])==1
        if info["route"]=="pd-native-output":
            assert group["draft_witness"][0]["ok"] and group["agent_import"][0]["rank"]==row["rank"]
            assert len(group["release"])==1 and not group["release"][0]["expired"]
    published={tid for tid,t in g.items() if any(v["published"] for v in t["P_out"])}
    released={tid for tid,t in g.items() if len(t["release"])==1 and not t["release"][0]["expired"]}
    assert published==released and len(published)==live["published"]==live["released"] and not live["pending"]
    flow={r["case"]:r for r in rows(d/"stack.jsonl")}
    restore=g[flow["wake"]["tid"]]
    gc,=restore["tier_gc"]
    assert gc["remaining"]==0 and gc["origin"]==flow["park"]["tid"] and gc["bytes"]==restore["store_get"][0]["bytes"]
    metrics=[r["spec_decode"] for r in flow.values() if r.get("spec_decode")]
    assert len(metrics)==6
    assert all(sum(m[k] for m in metrics)==n for k,n in details["stack"]["spec_decode"].items())
    before={}
    for name in ("overlap","same"):
        r=details[name]
        t=g[r["join_id"]]
        assert r["external"]==26 and t["witnessed_reuse"][0]["local"]==3168 and t["draft_import"][0]["local"]==[3168]
        before[name]=dict(rank=r["join_rank"],anchor=r["anchor_rank"],external=r["external"],bytes=t["hetero"][0]["bytes"],
                          overlap_ms=r["overlap_remaining_ms"],drafts=r["spec_decode"])
    return dict(profile="interactive",source_files=len(manifest["sources"]),agent=18,agent_pd=17,real_gateway=len(gateway),
                routes=dict(Counter(r["route"] for r in logged.values())),faults_ms=errors,released=len(released),
                restore=dict(prefix=restore["store_get"][0]["n"],bytes=gc["bytes"],objects=gc["count"],reclaimed=gc["remaining"]==0,
                             read_ms=round(restore["store_get"][0]["seconds"]*1000,3)),
                drafts=details["stack"]["spec_decode"],wake_drafts=flow["wake"]["spec_decode"],
                ppd_drafts=flow["return"]["spec_decode"],tool=details["agent_tools"],busy=before)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    d=directory(a.tag)
    report=inspect_stack(d)
    file=d/"verified.json"
    if a.write:
        with file.open("x") as out:json.dump(report,out,indent=2)
    assert report==read(file)
    print("STACK_VERIFIED",json.dumps(report,sort_keys=True))


if __name__=="__main__":main()
