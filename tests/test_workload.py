import json
import sys
from pathlib import Path
import pytest

base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/p) for p in ("eight","scripts/bench","benchmarks/trace_replayer")]
from workload import plan,environment,check_manifest,checked_run
from sweep import workload_sizes

@pytest.mark.parametrize("peak",[1,2,3,4,5,8,16,32,64])
@pytest.mark.parametrize("isolated",[True,False])
def test_peak_window(peak,isolated,tmp_path):
    cfg=plan(peak,isolated)
    env=environment(cfg,dict(BW_VERIFY_LIMIT="1",BW_FIXED_DRAFT="1",BW_MTP_JOIN="1",BW_EP_ACCUM="fp32",
                BW_PREFILL_ALIGN="1",BW_FIRST_GRAPH="0",BENCH_CHUNK="999",BW_SCALE_REVIEW="legacy",BW_EP_PLAN="stale"))
    assert max(workload_sizes(cfg["sizes"]))<=peak
    assert env["BW_EPLB"]=="1" and env["BW_REDUNDANT"]=="0"
    assert not set(env)&{"BW_FIXED_DRAFT","BW_EP_ACCUM","BENCH_CHUNK","BW_SCALE_REVIEW"}
    if isolated and peak<=4:
        assert cfg["profile"]=="mtp" and env["BW_MTP_JOIN"]==env["BW_PREFILL_ALIGN"]=="1"
        assert env["BW_VERIFY_LIMIT"]=="32" and env["BW_FIRST_GRAPH"]=="0"
    else:
        assert cfg["profile"]=="balance" and env["BW_FIRST_GRAPH"]=="1"
        assert not set(env)&{"BW_VERIFY_LIMIT","BW_MTP_JOIN","BW_PREFILL_ALIGN"}
    env["BW_EP_PLAN"]=Path(env["BW_EP_PLAN"]).as_posix()
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(env=env)))
    assert check_manifest(tmp_path,cfg)["env"]==env
    for field in ("BW_VERIFY_LIMIT","BW_FIXED_DRAFT","BW_EP_PLAN","BW_HET_PROFILE","BW_FIRST_GRAPH","BW_EP_ACCUM"):
        manifest.write_text(json.dumps(dict(env={**env,field:"wrong"})))
        with pytest.raises(ValueError):check_manifest(tmp_path,cfg)
    with pytest.raises(ValueError):check_manifest(tmp_path,{**cfg,"sizes":[1,32]})

@pytest.mark.parametrize("peak",[0,65,-1,"2",True,1.5,None])
def test_invalid_window(peak):
    with pytest.raises(ValueError):plan(peak,True)

@pytest.mark.parametrize("sizes",[(),(1,1),(2,1),(1,3),(0,),(65,),(True,)])
def test_no_ambiguous_sweeps(sizes):
    with pytest.raises(ValueError):workload_sizes(sizes)

def test_cannot_expand_unreviewed_mtp(tmp_path,monkeypatch):
    import asyncio
    from sweep import run
    (tmp_path/"manifest.json").write_text(json.dumps({"env":{"BW_HET_PROFILE":"mtp"}}))
    monkeypatch.delenv("BW_SCALE_REVIEW",raising=False)
    with pytest.raises(ValueError,match="independent review"):
        asyncio.run(run(tmp_path,"unauthorized",3,sizes=(1,4,8)))
    assert not (tmp_path/"unauthorized").exists()

@pytest.mark.parametrize("name",["..","../other","a/b","-bad","ab cd","8x"])
def test_isolated_output(name):
    with pytest.raises(ValueError):checked_run(name)

@pytest.mark.parametrize("low",[True,False])
def test_actual_worker_argv(low):
    from workload import validate_runtime
    policy=plan(4 if low else 64,low)
    spec=dict(method="mtp",num_speculative_tokens=1) if low else None
    correct={"router":True,"8100":dict(tp=4,dp=1,ep=False,eplb=False,speculative=spec),
        "8101":dict(tp=1,dp=4,ep=True,eplb=True,speculative=spec),"plans":["digest"],
        "ranks":[0,1,2,3],"tracker":1,"graph_lens":4 if low else 0}
    validate_runtime(policy,correct,"digest")
    for bad in ({"tracker":0},{"ranks":[0,1,2]},{"plans":["other"]},{"graph_lens":2},
                {"8101":{**correct["8101"],"dp":1}},{"8100":{**correct["8100"],"tp":1}},
                {"8101":{**correct["8101"],"speculative":None if low else {"method":"mtp","num_speculative_tokens":1}}}):
        with pytest.raises(ValueError):validate_runtime(policy,{**correct,**bad},"digest")
