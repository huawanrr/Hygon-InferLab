import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eight"))
import long_report
import report

@pytest.fixture
def data(tmp_path,monkeypatch):
    for module in (report,long_report):
        monkeypatch.setattr(module,"root",tmp_path)
    ref=tmp_path/"hfinal"/"long_B1.jsonl"
    dst=tmp_path/"hfinal"/"long_live_B5.jsonl"
    dst.parent.mkdir()
    dst.with_suffix(".history.json").write_text(json.dumps(dict(audit=dict(verified_waits=274,writes=274,history="live",full_prior=209,prompt_tokens=1000000))))
    settings=dict(temperature=0)
    stats=dict(settings=settings,sessions=8,salt_count=1,histories=dict(live=282),n=282,ok=102,long50k=80,
        max_input=64000,tokens=12345,good_tps=32.1,follow95=4.1,tpot99=37.1,wall=1000)
    base={(i%8,i//8):dict(salt="base",event=i,prompt_hash=str(i)) for i in range(282)}
    rows={k:dict(v,salt="live",prompt_hash=v["prompt_hash"] if k[1]==0 else "new") for k,v in base.items()}
    return {ref:(dict(settings=settings),base,{}),dst:(stats,rows,{})},dst

def test_prompt_divergence(data):
    runs,p=data
    long_report.live_table([],runs)
    a=json.loads((p.parents[1]/"live.json").read_bytes())["hfinal/long_live_B5.jsonl"]
    assert (a["same"],a["retained"],a["writes"],a["name"])==(8,209,274,"B5")

@pytest.mark.parametrize("change",["prompt","event","salt","old_salt","mixed","missing","writes","clients","settings"])
def test_invalid_live(data,change):
    runs,p=data
    stats,rows,_=runs[p]
    if change=="prompt":rows[0,0]["prompt_hash"]="other"
    if change=="event":rows[1,2]["event"]=99
    if change=="salt":
        for r in rows.values():r["salt"]="base"
    if change=="old_salt":runs[p.parent/"long_B2.jsonl"]=({},rows,{})
    if change=="mixed":rows[0,2]["salt"]="new"
    if change=="missing":del rows[1,2]
    if change=="writes":
        f=p.with_suffix(".history.json")
        a=json.loads(f.read_bytes())
        a["audit"]["writes"]=273
        f.write_text(json.dumps(a))
    if change=="clients":stats["sessions"]=7
    if change=="settings":stats["settings"]=dict(temperature=.75)
    with pytest.raises(ValueError):long_report.live_table([],runs)
    assert not (p.parents[1]/"live.json").exists()

def test_stalls_only_when_measurable():
    base=dict(total_s=3,first_gap_ms=5,peak_gap_ms=500,ttft_s=1,tpot_ms=20)
    rows={0:base,1:dict(base,peak_gap_ms=1000),2:dict(base,peak_gap_ms=1001,ttft_s=2),
        3:dict(base,first_gap_ms=None,peak_gap_ms=None)}
    a=long_report.pauses(rows)
    assert (a["measured"],a["n"],a["over500"],a["over1000"],a["over500_passed"],a["passed"])==(3,4,2,1,1,2)

@pytest.mark.parametrize("v",[None,4,-1,float("nan"),float("inf"),5000])
def test_bad_pause(v):
    with pytest.raises(ValueError):
        long_report.pauses({0:dict(total_s=3,first_gap_ms=5,peak_gap_ms=v)})
