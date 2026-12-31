import json
import sys
from pathlib import Path
import pytest
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/path) for path in ("eight","scripts/bench","benchmarks/trace_replayer")]
from stack_report import grade,counters_for,KEYS,recoveries
from device_trace import label,reduce_trace

def test_complete_combination_requires_all_observations():
    b=dict(enabled=True,redistributed=10,dispatch=[2],dynamic=True,pulse=True,cycle=True,cancel=True,four_ranks=True)
    gate={"True":50,"False":1}
    metrics={KEYS[1]:25,KEYS[2]:5}
    assert grade("mtp",b,True,metrics,gate)["complete"]
    for missing in (dict(enabled=False),dict(redistributed=0),dict(dispatch=[]),dict(dynamic=False),dict(pulse=False),dict(cycle=False),dict(cancel=False),dict(four_ranks=False)):
        assert not grade("mtp",{**b,**missing},True,metrics,gate)["complete"]
    for measured,counts,events in ((False,metrics,gate),(True,{},gate),(True,metrics,{"True":1}),(True,metrics,{"False":1})):
        assert not grade("mtp",b,measured,counts,events)["complete"]

def test_gate_cycle_needs_agreement():
    def make(i,step):
        return dict(rank=i,step=step,enabled=step==7,upper=1 if step==7 else 3,reason="on" if step==7 else "limit",dummy=i>0,local=int(i==0))
    rows=[make(i,j) for i in range(4) for j in (4,7)]
    assert recoveries(rows,1)["complete"]
    assert not recoveries(rows[1:],1)["complete"]
    assert not recoveries(rows,3)["complete"]
    for r in rows:
        if r["step"]==4:r["reason"]="join"
    assert not recoveries(rows,1)["complete"]

def test_metric_digest_and_recheck(tmp_path):
    f=tmp_path/"long_B5.jsonl"
    def raw(base):
        return "\n".join('vllm:'+k+'_total{engine="'+str(r)+'"} '+str(base*(5 if i<2 else 2)) for i,k in enumerate(KEYS) for r in range(4))
    f.with_suffix(".8101.before").write_text(raw(10))
    after=f.with_suffix(".8101.after")
    after.write_text(raw(12))
    assert list(counters_for(f).values())==[40,40,16]
    after.write_text(raw(9))
    with pytest.raises(ValueError):counters_for(f)
    out=f.with_suffix(".verification.json")
    after.rename(tmp_path/"copy")
    with pytest.raises(ValueError):counters_for(f)
    f.with_suffix(".8101.before").rename(tmp_path/"first")
    assert list(counters_for(f).values())==[40,40,16]
    v=json.loads(out.read_text())
    v["after"][KEYS[2]]+=1
    out.write_text(json.dumps(v))
    with pytest.raises(ValueError):counters_for(f)

def test_only_controlled_dispatch_is_counted():
    assert label("generic_dispatch","Kernel",0)!="EP4_assign"
    def entry(name,category):
        return dict(name=name,ph="X",ts=1,dur=3,cat=category)
    r=reduce_trace({"traceEvents":[entry("bw_ep_dispatch","cpu_op"),entry("bw_ep_dispatch","kernel"),entry("other_dispatch","kernel")]})
    assert r["hits"]["EP4_assign"]==1 and r["busy_us"]["EP4_assign"]==3

def samples():
    return [dict(device=True,sha256=f"{i:064x}",file=f"dp{i}_pp0_tp0_dcp0_ep{i}_rank0.101.pt.trace.json.gz",rank=i)for i in range(4)]

def test_restore_rank_from_original(tmp_path):
    from device_trace import devices,recover,digest
    folder=tmp_path/"profile8101"
    folder.mkdir()
    output=tmp_path/"ep_profile_8"
    output.mkdir()
    rows=[]
    for r in samples()[::-1]:
        file=folder/r["file"]
        file.write_bytes(r["file"].encode())
        rows.append(dict(sha256=digest(file),device=True,rank=None))
    dest=output/"device.json"
    dest.write_text(json.dumps(rows))
    with pytest.raises(ValueError):devices(dest)
    original=dest.read_bytes()
    recover(tmp_path,output)
    assert dest.read_bytes()==original
    assert [r["rank"] for r in devices(dest)]==list(range(4))
    assert [r["sha256"] for r in devices(dest)]==[r["sha256"] for r in rows[::-1]]

@pytest.mark.parametrize("kind",["file","sha","ep","rank","size","cpu","unknown"])
def test_validate_capture_sources(kind):
    from device_trace import ranked
    a=samples()
    if kind=="file":a[3].update(file=a[1]["file"],rank=None)
    if kind=="sha":a[3].update(sha256=a[1]["sha256"])
    if kind=="ep":a[3]["file"]=a[3]["file"].replace("ep3","ep1")
    if kind=="rank":a[3].update(rank=1)
    if kind=="size":a.pop()
    if kind=="cpu":a[3].update(device=False)
    if kind=="unknown":a[3].update(file="rank3.json")
    with pytest.raises(ValueError):ranked(a)

def test_metric_invalid_sources(tmp_path):
    f=tmp_path/"long_B5.jsonl"
    old=f.with_suffix(".8101.before")
    new=f.with_suffix(".8101.after")
    def raw(n):
        return "\n".join('vllm:'+k+'_total{engine="0"} '+str(n) for k in KEYS)
    new.write_text(raw(2))
    for invalid in ("","metric 1",raw(1).splitlines()[0],raw(1).replace('engine="0"','engine="1"'),raw("nan"),raw(3)):
        old.write_text(invalid)
        with pytest.raises(ValueError):counters_for(f)
    old.write_text(raw(1))
    counters_for(f)
    old.rename(tmp_path/"x")
    new.rename(tmp_path/"y")
    saved=f.with_suffix(".verification.json")
    for v in (-1,100):
        out=json.loads(saved.read_text())
        out["samples"][1]['{engine="0"}'][KEYS[2]]=v
        saved.write_text(json.dumps(out))
        with pytest.raises(ValueError):counters_for(f)

def test_main_experts():
    from bridge_report import main_migration
    def record(rank):
        def detail(layers,moved):
            return dict(layers=layers,slots=260,sha="a"*64,relocated=moved,redundant=4,pending=False,step=100)
        return dict(rank=rank,details=[detail(1,20),detail(40,3)])
    rows=[record(i) for i in range(4)]
    sample=dict(agree=True,pending=False,records=rows)
    assert main_migration(sample,260)==3
    rows[1]["details"][1]["pending"]=True
    assert main_migration(dict(sample,pending=True),260)==0
    rows[1]["details"][1].update(pending=False,sha="b"*64)
    with pytest.raises(ValueError):main_migration(sample,260)
    with pytest.raises(ValueError):main_migration(dict(sample,agree=False),260)
    rows[1]["details"][1]["step"]=99
    assert main_migration(dict(sample,agree=False),260)==0
    rows[1]=record(3)
    with pytest.raises(ValueError):main_migration(sample,260)

def test_annotation_cannot_confirm():
    r=reduce_trace(dict(traceEvents=[dict(cat="GPU_User_Annotation",dur=8,ph="X",name="bw_ep_dispatch",ts=1)]))
    assert not r["device"]

def test_empty_capture(tmp_path):
    from stack_report import capture
    d=tmp_path/"ep_profile_8"
    d.mkdir()
    (d/"device.json").write_text(json.dumps(samples()))
    (d/"probe.json").write_text(json.dumps(dict(n=0,rows=[])))
    (d/"done").touch()
    with pytest.raises(ValueError):capture(tmp_path)

@pytest.mark.parametrize("n",[0,1,3])
def test_short_warmup(n):
    from ep_profile import validate
    with pytest.raises(ValueError):validate(dict(n=1,rows=[dict(i=0,ids=[4]*n)]),dict(n=1,rows=[dict(i=0,ids=[4]*48)]),1)

def test_failed_pulse_does_not_publish(tmp_path,monkeypatch):
    import gate_probe
    monkeypatch.setattr(gate_probe,"events",lambda d:[])
    d=tmp_path/"probe"
    d.mkdir()
    (tmp_path/"manifest.json").write_text(json.dumps({"env":{"BW_VERIFY_LIMIT":"1"}}))
    counts=dict.fromkeys(KEYS,0)
    rows=[dict(rank=i,n=n) for i in range(4) for n in (144,24,24)]
    data=dict(rows=rows,limit=1,width=3,start=0,stop=1,before=counts,after_spike=counts,end=counts)
    for fields,why in (({},"no confirmed"),({"limit":2},"pressure limit"),({"end":{**counts,KEYS[1]:.5}},"invalid verification")):
        (d/"clients.json").write_text(json.dumps({**data,**fields}))
        with pytest.raises(ValueError,match=why):gate_probe.audit(tmp_path,d)
        assert not (d/"audit.json").exists() and not (d/"done").exists()

def test_transition_audit_on_real_rejections():
    from stack_report import root,transitions
    if not all((root/p/"state_replay.json").exists() for p in ("hready","hstate")):pytest.skip("needs archived runs")
    with pytest.raises(ValueError,match="wrong canary"):transitions(root/"hready")
    with pytest.raises(ValueError,match="missing local"):transitions(root/"hstate")

def test_only_second_replay_counts_for_transition_coverage(tmp_path,monkeypatch):
    import stack_report
    log=[]
    for batch,label in enumerate(("first_idle","state_replay")):
        rows=[]
        for rank in range(4):
            sid=f"s{batch}-{rank}"
            for turn in range(4):
                tid=sid+"-"+str(turn)
                start=batch*200+rank*20+turn*3+1
                row=dict(tid=tid,sid=sid,i=rank,stage=("B1","B2","B4","B5")[rank],turn=turn,ids=[1,2],
                    answer="X-HGU-"+str(1410+rank),n=36,local=32,external=4)
                rows.append(row)
                for kind,fields in [("router",dict(session=sid,turn=turn)),("D_in",dict(stamp=start)),("D_out",dict(stamp=start+2)),
                    ("D_rank_batch",dict(rank=rank)),("D_hit",dict(local=32)),("D_alloc",dict(external=4))]:
                    log.append(dict(kind=kind,tid=tid,**fields))
                if turn==0 and (not batch or rank!=0):
                    log.append(dict(kind="draft_commit",tid=[tid],stamp=start+1,n=1,drafts=1,step=start,rank=rank,reason="join",attribution="complete"))
        (tmp_path/(label+".json")).write_text(json.dumps(rows))
        (tmp_path/(label+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    monkeypatch.setattr(stack_report,"events",lambda p:iter(log))
    before=stack_report.transitions(tmp_path)
    assert not before["complete"] and before["ranks"]==[1,2,3]
    log.append(dict(kind="draft_commit",tid=[],stamp=202,n=1,drafts=1,step=201,rank=0,reason="join"))
    assert not stack_report.transitions(tmp_path)["complete"]
    log[-1]["tid"]=["s1-1-0"]
    assert not stack_report.transitions(tmp_path)["complete"]
    log[-1]["tid"]=["s1-0-0"]
    assert not stack_report.transitions(tmp_path)["complete"]
    log[-1]["attribution"]="partial"
    assert not stack_report.transitions(tmp_path)["complete"]
    log[-1]["attribution"]="complete"
    assert stack_report.transitions(tmp_path)["complete"]
    log[:]=[e for e in log if e["kind"]!="draft_commit" or e["stamp"]<200]
    rows=[]
    for i in range(32):
        tid="c4-"+str(i)
        start=500+i*4
        rows.append(dict(tid=tid,path="first",d_tail=1))
        log.extend([dict(kind="D_in",tid=tid,stamp=start),dict(kind="D_out",tid=tid,stamp=start+2),
                    dict(kind="D_rank_batch",tid=tid,rank=i%4),
                    dict(kind="draft_commit",tid=[tid],stamp=start+1,n=1,drafts=1,step=start,rank=i%4,reason="join",attribution="complete")])
    (tmp_path/"first").mkdir()
    (tmp_path/"first"/"c4.parts.json").write_text(json.dumps(dict(records=rows)))
    (tmp_path/"front_smoke.done").touch()
    no_replay=stack_report.transitions(tmp_path)
    assert no_replay["smoke_ranks"]==[0,1,2,3] and not no_replay["ranks"] and not no_replay["complete"]
    log.append(dict(kind="draft_commit",tid=[],stamp=202,n=1,drafts=1,step=201,rank=0,reason="join"))
    log[-1].update(tid=["s1-0-0"],attribution="complete")
    mixed=stack_report.transitions(tmp_path)
    assert mixed["covered"]==[(0,201)] and mixed["ranks"]==[0] and not mixed["complete"]

def test_replay_requires_real_coverage(tmp_path):
    from stack_report import replay_evidence
    p=tmp_path/"long_B5.jsonl"
    def case(rows,ok,cycle=True,pulse=True):
        p.with_suffix(".audit.json").write_text(json.dumps(dict(n=282,sessions=8,ok=ok)))
        return replay_evidence(p,rows,"mtp",dict(enabled=True,redistributed=10,dispatch=[2],dynamic=True),
            True,dict(complete=cycle),{KEYS[1]:25,KEYS[2]:5},{"True":50,"False":1},
            dict(four_ranks=True,cancel=True,pulse=pulse))
    raw=[dict(event=dict(session_id=i%8,turn=i//8),ttft_s=1,tpot_ms=20) for i in range(282)]
    assert case(raw,282)["proof"]["complete"]
    assert not case(raw,282,cycle=False)["proof"]["complete"]
    assert not case(raw,282,pulse=False)["proof"]["complete"]
    assert not case([dict(r,tpot_ms=53) for r in raw],0)["proof"]["complete"]
    for items,ok in ((raw,281),(raw[:5],5),(raw[:-1]+[raw[0]],282)):
        with pytest.raises(ValueError):case(items,ok)

def test_historical_commits_require_identical_manifest_and_log(tmp_path,monkeypatch):
    from hashlib import sha256
    import stack_report
    d=tmp_path/"hfp32"
    d.mkdir()
    manifest=d/"manifest.json"
    manifest.write_bytes(b"{}")
    records=[dict(kind="draft_commit",tid=["old"])]
    assert not stack_report.historical_commits(d,records)
    digest=sha256(b'{}[{"kind":"draft_commit","tid":["old"]}]').hexdigest()
    monkeypatch.setattr(stack_report,"HISTORICAL_COMMITS",{"hfp32":digest})
    assert stack_report.historical_commits(d,records)
    assert not stack_report.historical_commits(d,records+records)
    manifest.write_bytes(b'{"id":"new"}')
    assert not stack_report.historical_commits(d,records)
