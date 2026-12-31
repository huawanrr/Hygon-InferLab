import pytest
from control_plane.router_ppd import OnlinePPD
from vllm_patches.wake import choose

@pytest.mark.parametrize("busy,probes,pressure,budget",[(0,0,.2,1024),(1,0,.1,0),(0,1,.3,0),(0,0,.85,0),(0,0,float("nan"),0)])
def test_admit(busy,probes,pressure,budget):
    cap=OnlinePPD.guarded_budget(3072,busy,probes,pressure,.025)
    assert cap==budget
    p={"bw_limit":cap,"bw_wake_limit":1024}
    assert choose(p,4224+609,4224)[0]==("local" if budget else "first")
    assert choose(p,4224+1211,4224)[0]=="first"

def test_guard_never_raises_budget():
    for old in (0,512,1024,3072):
        cap=OnlinePPD.guarded_budget(old,0,0,.1,.025)
        assert cap==min(old,1024)
        p={"bw_limit":cap,"bw_wake_limit":1024}
        assert choose(p,4224+1024,4224)[0]==("local" if cap==1024 else "first")
        assert choose(p,4224+1025,4224)[0]=="first"

import asyncio
from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace as S
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eight"))
from guard_probe import keep_partial,run,validate_guard
from scripts.deploy.conductor import guarded_probe

def record(capsys,router):
    returned=asyncio.run(guarded_probe(router,None,"s","t"))
    logs=capsys.readouterr().out.splitlines()
    assert len(logs)==1
    e=json.loads(logs[0].split("BW_TRACE ",1)[1],parse_constant=lambda x:pytest.fail(x))
    assert returned==(e["probe"],e["budget"] if e["probe"] else None)
    return defaultdict(list,ppd_budget=[e],P_in=[{}])

def router(**kw):
    return S(**dict(dict(ppd=OnlinePPD(),pressure=.2,tpot=.024,inflight=0,probes=0,fingerprints={},tokenizer=None),**kw))

@pytest.mark.parametrize("k,v",[("tpot",.05),("probes",2),("pressure",.9),("pressure",-.05),
    ("pressure",float("nan")),("tpot",float("inf")),("pressure",None),("tpot",None),("inflight",1)])
def test_guard_deny(capsys,k,v):
    g=record(capsys,router(**{k:v}))
    row={"path":"first"}
    assert validate_guard(row,g)[0]==0
    g["probe_closed"]=[{"computed":0}]
    with pytest.raises(ValueError):validate_guard(row,g)
    g["wake_plan"]=[{"route":"first"}]
    with pytest.raises(ValueError):validate_guard(row,g)

def test_guard_inflight_while_tokenizing(capsys,monkeypatch):
    obj=router()
    def estimate(*args):
        obj.inflight+=1
        return 580
    monkeypatch.setattr("vllm_patches.wake.suffix_tokens",estimate)
    g=record(capsys,obj)
    assert validate_guard({"path":"first"},g)==(0,True)

def test_eligible_guard(capsys):
    g=record(capsys,router())
    g["P_in"]=[]
    g["wake_plan"]=[dict(route="local",delta=695,limit=1024)]
    row=dict(path="ppd",usage=dict(prompt_tokens=4919),local=4224)
    assert validate_guard(row,g)==(1024,False)
    row["local"]-=1056
    with pytest.raises(ValueError):validate_guard(row,g)
    g["P_in"]=[{}]
    g["probe_closed"]=[dict(computed=0)]
    g["wake_plan"]=[dict(route="first",delta=1751,limit=1024)]
    assert validate_guard(dict(path="first"),g)==(1024,False)

def test_partial_retained_and_wrong_archive(tmp_path,monkeypatch):
    d=tmp_path/"guard_s_B5_c2"
    d.mkdir()
    (d/"requests.jsonl").write_text("partial")
    monkeypatch.setenv("BENCH_ARCHIVE","sync")
    monkeypatch.setenv("BENCH_FIRST","1")
    with pytest.raises(ValueError):asyncio.run(run(tmp_path,2))
    assert d.exists()
    keep_partial(d)
    d.mkdir()
    assert next(tmp_path.glob("*.partial-*/requests.jsonl")).read_text()=="partial"
    (d/"done").touch()
    with pytest.raises(ValueError):keep_partial(d)

def test_no_candidate_compare(tmp_path):
    from guard_probe import compare
    logs=[]
    for role in ("guard","control"):
        d=tmp_path/(role+"_s_B5_c2")
        d.mkdir()
        cfg=dict(n=2,guard=role=="guard",stage="B5",archive="async",code_size=320,first=True,salt=role)
        rows=[]
        for i in range(2):
            for j in range(3):
                tid=f"{role}-{i}-{j}"
                rows.append(dict(ok=True,verified=True,tid=tid,i=i,turn=j,key=role+"-"+str(i),
                    input_hash=str((i,j)),usage=dict(prompt_tokens=4000),ids=[1],path="first",tpot_ms=23,ttft_s=1))
                if role=="guard" and j==2:
                    logs.extend([dict(kind="P_in",tid=tid),dict(kind="ppd_budget",tid=tid,pressure=.9 if i else .1,
                        inflight=0,probes=0,tpot=.025 if i else .05,estimate=None,probe=False,budget=0)])
        (d/"cycle.json").write_text(json.dumps(dict(settings=cfg,rows=rows)))
        (d/"done").touch()
    for name in ("8100.log","8101.log"):(tmp_path/name).touch()
    log=tmp_path/"router.log"
    log.write_text("".join("BW_TRACE "+json.dumps(v)+"\n" for v in logs))
    assert compare(tmp_path,2)[0]["guard"]["denied"]==2
    with log.open("a") as f:print("BW_TRACE",json.dumps(dict(kind="probe_closed",tid=logs[0]["tid"],computed=0)),file=f)
    with pytest.raises(ValueError):compare(tmp_path,2)

def test_cross_order_salt():
    from guard_probe import unique_salt
    salts=set()
    for k in ("control_a","guard_a","guard_b"):unique_salt(salts,k)
    with pytest.raises(ValueError):unique_salt(salts,"control_a")

@pytest.mark.skipif(sys.platform!="linux",reason="Linux attempt directory")
def test_broken_symlink(tmp_path):
    p=tmp_path/"guard_s_B5_c2"
    p.symlink_to(tmp_path/"none",target_is_directory=True)
    with pytest.raises(ValueError):keep_partial(p)
    assert p.is_symlink()

@pytest.mark.parametrize("stage",["B3","B4","B5"])
@pytest.mark.parametrize("inflight,delta",[(1,609),(0,2691),(0,1025)])
def test_trajectory_protects_first_without_opt_in(monkeypatch,capsys,stage,inflight,delta):
    from scripts.deploy import conductor
    from vllm_patches import first_route
    for k in ("BRIDGE","BRIDGE_CACHE","FIRST","BRIDGE_ASYNC","LONG_TIER","KEEP","FEEDBACK","QOS"):
        monkeypatch.setenv("BW_"+k,"1")
    monkeypatch.setenv("BW_HET_PROFILE","core")
    monkeypatch.setattr("vllm_patches.wake.suffix_tokens",lambda *args:delta)
    async def serve(*args):
        opts=args[-1]
        assert args[-3] and not opts.get("bw_aligned") and not opts.get("bw_probe")
        assert bool(opts.get("bw_active"))==(stage!="B3")
        return "first"
    monkeypatch.setattr(first_route,"serve",serve)
    async def body():return dict(messages=[dict(role="user",content="seed"*300+" next"*300)],cache_salt="fixed")
    current=conductor.Router("pd")
    current.remember("key",conductor.Conversation(dict(cache_salt="fixed",messages=[dict(role="user",content="seed"*300)])))
    current.inflight=inflight
    current.tpot=.024
    headers={"X-Session":"key","X-Turn":"3","X-BW-Variant":"first","X-BW-Trajectory":"1","X-BW-Stage":stage}
    if stage!="B3":headers["X-BW-Policy"]="active"
    if delta==1025:headers["X-BW-Guard-PPD"]="0"
    req=S(app=dict(router=current,client=None,engine=["probe"],boot=""),headers=headers,path="/v1/chat/completions",json=body)
    assert asyncio.run(conductor.handle(req))=="first"
    lines=[json.loads(l.split("BW_TRACE ",1)[1]) for l in capsys.readouterr().out.splitlines() if "BW_TRACE " in l]
    assert len(lines)==1 and lines[0]["kind"]=="ppd_budget"
    assert not lines[0]["probe"] and lines[0]["budget"]==(0 if inflight else 1024)
    assert lines[0]["estimate"]==(None if inflight else delta)
