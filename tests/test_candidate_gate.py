import sys
import json
from pathlib import Path
import pytest
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/x) for x in ("eight","scripts/bench","benchmarks/trace_replayer")]
from candidate_gate import SIZES,moved,edges,confirmed

def sample():
    return dict(aligned=True,agree=True,pending=False,records=[
        dict(rank=r,details=[dict(layers=40,slots=256,step=32,sha="abc",pending=False,relocated=32,redistributed=4)])
        for r in range(4)])

@pytest.mark.parametrize("k,v",[("pending",True),("slots",260),("step",30),("sha","def"),("layers",32)])
def test_live_maps(k,v):
    s=sample()
    assert moved(s,256) and not moved(s,260)
    s["records"][1]["details"][0][k]=v
    assert not moved(s,256)

def test_no_cross_card_evidence():
    s=sample()
    for r in s["records"]:r["details"][0]["relocated"]=0
    assert not moved(s,256)
    s=sample()
    s["records"][-1]["rank"]=2
    assert not moved(s,256)

def test_static_claims_not_sufficient(tmp_path):
    report={"passed":True,"after":32}
    (tmp_path/"audit.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):confirmed(tmp_path,report)
    (tmp_path/"done").touch()
    assert confirmed(tmp_path,report)==report
    with pytest.raises(ValueError):confirmed(tmp_path,dict(report,after=3))

def test_edge_precision():
    rows=[]
    for i,n in enumerate(SIZES):
        base=dict(logp=[-.02],text="42",ids=[88],tokens=["42"],usage=dict(prompt_tokens=n,completion_tokens=1))
        rows.append(dict(n=n,base=base,actual=dict(base,rank=i%4,turn=i//4),agreement=dict(match=True,passed=True,max_abs_logp=0)))
    edges(dict(rows=rows))
    with pytest.raises(ValueError,match="incomplete"):edges(dict(rows=rows[:16]))
    rows[3]["actual"]["logp"]=[-.025]
    with pytest.raises(ValueError,match="stale"):edges(dict(rows=rows))
    rows[3]["agreement"].update(passed=False,max_abs_logp=abs(-.025+.02))
    with pytest.raises(ValueError,match="precision"):edges(dict(rows=rows))

def test_fail_on_final_or_middle_map():
    from candidate_gate import bounds,after
    s={10:(11,"early",True),20:(21,"middle",True),30:(31,"late",True)}
    assert bounds(s)==(11,30,"early","late")
    with pytest.raises(ValueError):bounds(dict(list(s.items())[:1]))
    for k in (20,30):
        bad=s.copy()
        bad[k]=(k+1,"bad",False)
        with pytest.raises(ValueError):bounds(bad)
    for a,b in ((10,13),(13,35),(22,12)):
        with pytest.raises(ValueError):after(11,30,a,b)
    after(11,30,12,29)

def test_migration_error_visible(monkeypatch,tmp_path):
    import candidate_gate
    monkeypatch.setattr(candidate_gate,"events",lambda d:[dict(kind="map_failed",tid="a")])
    with pytest.raises(ValueError,match="failed expert"):candidate_gate.timeline(tmp_path,256)

def test_review_success_and_permission_are_distinct():
    from candidate_gate import decision,strict_pairs
    v=dict(review="39_review",model="neon",digest="123")
    a=dict(name="39_review",model="neon",review_sha256="123")
    for x in ("","SUCCESS","block\nALLOW_B6_SCALE"):
        with pytest.raises(ValueError):decision(dict(a,response=x),v)
    decision(dict(a,response="ALLOW_B6_SCALE\napproved"),v)
    pair=dict(graph=dict(strict=True),direct=dict(strict=True),answers=[True]*3)
    strict_pairs([pair]*5)
    with pytest.raises(ValueError):strict_pairs([pair]*4+[dict(pair,direct=dict(strict=False))])

def test_no_large_work_without_review(tmp_path,monkeypatch):
    import preflight
    (tmp_path/"manifest.json").write_text(json.dumps(dict(env=dict(BW_HET_PROFILE="mtp"))))
    monkeypatch.delenv("BW_SCALE_REVIEW",raising=False)
    preflight.authorize(tmp_path,4)
    for n in (16,32,282):
        with pytest.raises(ValueError,match="independent review"):preflight.authorize(tmp_path,n)
    calls=[]
    monkeypatch.setenv("BW_SCALE_REVIEW","r")
    monkeypatch.setattr(preflight,"check",lambda name,review,small:calls.append(small))
    for n in (16,32,282):preflight.authorize(tmp_path,n)
    assert calls==[True,True,False]

def test_idle_stage_can_never_be_empty():
    from preflight import verify_idle
    with pytest.raises(ValueError,match="idle outputs"):verify_idle([])

def test_c4_admission_rechecks_measurements(tmp_path,monkeypatch):
    import preflight
    table=dict(c=4,n=32,span=0,follow95=1,tpot99=32)
    monkeypatch.setattr(preflight,"short",lambda p:dict(table))
    monkeypatch.setattr(preflight,"events",lambda d:[])
    folder=tmp_path/"first"
    folder.mkdir()
    audit=folder/"c4.audit.json"
    parts=folder/"c4.parts.json"
    audit.write_text(json.dumps(table))
    parts.write_text('{"records":[]}')
    def verify():return preflight.measurements(tmp_path,False,True,small=True)
    with pytest.raises(ValueError,match="transfer"):verify()
    rows=[dict(tid=str(i),d_tail=1,path="first") for i in range(32)]
    parts.write_text(json.dumps(dict(records=rows)))
    with pytest.raises(ValueError,match="missing MTP import"):verify()
    monkeypatch.setattr(preflight,"handoff_counts",lambda *a:(32,0))
    with pytest.raises(ValueError,match="incomplete short"):verify()
    monkeypatch.setattr(preflight,"handoff_counts",lambda *a:(32,32))
    assert verify()[4]["n"]==32
    table["tpot99"]=46
    with pytest.raises(ValueError,match="short workload"):verify()
    audit.write_text(json.dumps(table))
    with pytest.raises(ValueError,match="short latency"):verify()
