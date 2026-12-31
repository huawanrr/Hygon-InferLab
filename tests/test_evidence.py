import json
import sys
from pathlib import Path
import pytest

base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/path) for path in ("eight","scripts/bench","benchmarks/trace_replayer")]
import graph_audit
import history_proof
import rebuild
from plot_inputs import transfer_stats

def test_real_mode_cannot_hide_under_an_old_label(tmp_path,monkeypatch):
    p=tmp_path/"ep8live"/"long8.jsonl"
    p.parent.mkdir()
    write=dict(event=dict(session_id="s",turn=0),prompt_hash="a",reply_hash="b",usage=dict(prompt_tokens=2))
    p.write_text(json.dumps(write))
    Path(str(p)+".replies").write_text(json.dumps(write))
    p.with_suffix(".history.json").write_text(json.dumps(dict(audit=dict(verified=1,prompt_tokens=2,verified_waits=0,
        writes=0,sessions=1,history="live",full_prior=0),rows=[dict(session="s",turn=0)])))
    calls=[]
    monkeypatch.setattr(rebuild,"verify_client",lambda d:calls.append(d))
    with pytest.raises(ValueError,match="unregistered"):rebuild.verify_writes(p,None)
    assert calls==[p.parent]

def test_retained_token_tampering(tmp_path,monkeypatch):
    monkeypatch.setattr(history_proof,"TOKENIZER",tmp_path/"absent")
    monkeypatch.delenv("BW_REPLAY_RETOKENIZE",raising=False)
    monkeypatch.setattr(history_proof,"SOURCES",())
    p=tmp_path/"duallive"/"long_live.jsonl"
    p.parent.mkdir()
    p.write_text("rows")
    Path(str(p)+".replies").write_text("answers")
    h=p.with_suffix(".history.json")
    h.write_text('{"shared_input_ids":3}')
    digest=history_proof.digest(h)
    monkeypatch.setattr(history_proof,"rerun",lambda path:digest)
    history_proof.validate(p,base,True)
    assert history_proof.validate(p,base)["recomputed"]==digest
    h.write_text('{"shared_input_ids":5}')
    with pytest.raises(ValueError,match="retokenization"):history_proof.validate(p,base)
    with pytest.raises(ValueError,match="source changed"):history_proof.validate(p,base,True)

def test_recompute_must_compare_full_content(tmp_path,monkeypatch):
    import verify_history
    p=tmp_path/"long_live.jsonl"
    p.write_text("rows")
    Path(str(p)+".replies").write_text("answers")
    h=p.with_suffix(".history.json")
    h.write_bytes(b'{"shared_input_ids":1}')
    monkeypatch.setattr(history_proof,"TOKENIZER",p)
    monkeypatch.setattr(history_proof,"TOKENIZER_HASH",history_proof.digest(p))
    def repeat(copy,expect):
        assert copy!=p and expect=="live" and Path(str(copy)+".replies").read_text()=="answers"
        copy.with_suffix(".history.json").write_bytes(b'{"shared_input_ids":2}')
    monkeypatch.setattr(verify_history,"strict",repeat)
    with pytest.raises(ValueError,match="differs after tokenization"):history_proof.rerun(p)
    assert h.read_bytes()==b'{"shared_input_ids":1}'

@pytest.mark.parametrize("key",["transfer_us","comm_us","overlap_us"])
def test_device_summary_checked_against_events(key):
    r=dict(elapsed_us=100,intervals=dict(H2D=[[1,5],[3,6]],collective=[[4,9]],AG=[[8,12]],scatter=[[10,11]]),
        transfer_us=6,comm_us=8,overlap_us=3)
    assert transfer_stats(r)==(.006,.008,.003,.005,.002)
    r[key]+=1
    with pytest.raises(ValueError,match="aggregate"):transfer_stats(r)

def test_graph_rejects_wrong_or_duplicated_path(tmp_path,monkeypatch):
    d=tmp_path/"sample"
    baseline=dict(rank=0,port=8101,id="u",prompt_hash="abc",correct=True,finish="stop",text="42",
        usage=dict(prompt_tokens=7,completion_tokens=1),ids=[21],logp=[-.3],candidates=[[dict(token="42",logprob=-.3)]])
    names=("direct","repeat","warm","producer","pd","pd_repeat")
    case=dict(i=0,trials=dict.fromkeys(names,True),pairs={})
    for bad,message in ((dict(port=8100),"wrong or duplicate"),(dict(id="u"),"wrong or duplicate"),
                        (dict(prompt_hash="xyz"),"prompt changed"),(dict(logp=[float("nan")]),"nonfinite")):
        def sample(f):
            if f.stem=="0_direct":return baseline
            return {**baseline,"id":"v",**bad}
        monkeypatch.setattr(graph_audit,"load",sample)
        with pytest.raises(ValueError,match=message):graph_audit.answer_paths(d,case,{}, {},set(),baseline)

def test_graph_displays_difference_before_fork():
    same=dict(same=True,strict=True,prefix_logp_max=.0001,shared=3)
    changed=dict(same=False,strict=False,prefix_logp_max=.5,shared=1)
    rows=[dict(graph=a,direct=same,n=52042,answers=[True]*3) for a in [same]*4+[changed]]
    lines=[]
    graph_audit.graph_table(lines,dict(sample=dict(complete=24,rows=rows)))
    assert any("0.0001000|0.5000000|" in line for line in lines)

def test_wrong_router_trace_is_rejected(tmp_path,monkeypatch):
    names=("direct","repeat","warm","producer","pd","pd_repeat")
    case=dict(i=0,trials=dict.fromkeys(names,True),pairs={})
    def sample(f):
        key=f.stem[2:]
        port=8100 if key=="producer" else 8102 if key.startswith("pd") else 8101
        return dict(rank=None if port==8100 else 0,port=port,id=key,prompt_hash="abc",correct=True,
            finish="stop",text="42",usage=dict(prompt_tokens=7,completion_tokens=1),ids=[21],
            logp=[-.3],candidates=[[dict(token="42",logprob=-.3)]])
    monkeypatch.setattr(graph_audit,"load",sample)
    r={("pd-0",0):dict(tid="x",path="other")}
    g={"x":dict(D_rank_batch=[dict(rank=0)],load_invalid=[])}
    with pytest.raises(ValueError,match="handoff"):
        graph_audit.answer_paths(tmp_path,case,g,r,set(),sample(Path("0_direct.json")))

def test_manifest_must_match_before_launch(tmp_path):
    from live_manifest import verify
    from hashlib import sha256
    d=tmp_path/"exp"
    d.mkdir()
    f=tmp_path/"snapshots"/"source_exp"/"eight"/"live.sh"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"original")
    m=dict(sources={"eight/live.sh":sha256(f.read_bytes()).hexdigest()},versions={"vllm":"a"},
        python="3.10",config_sha256="abcd",env={"OMP_NUM_THREADS":"1"})
    (d/"manifest.json").write_text(json.dumps(m))
    assert verify(d,m)==1
    for drift in (dict(sources={}),dict(versions={"vllm":"b"}),dict(config_sha256="z"),dict(python="3.11"),dict(env={})):
        with pytest.raises(ValueError):verify(d,{**m,**drift})
    f.write_bytes(b"overwritten")
    with pytest.raises(ValueError,match="frozen"):verify(d,m)

@pytest.mark.parametrize("idx",range(4))
def test_repeat_also_checks_content(idx):
    import importlib.util
    spec=importlib.util.spec_from_file_location("sampled_direct",base/"four"/"isolated.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows=[]
    for text in ("42","return x * y","X-BW1000-CANARY-7492","4P4D"):
        a=dict(ids=[10],text=text,logp=[-.13],usage=dict(prompt_tokens=30))
        b=dict(a)
        rows.append(dict(first=a,repeat=b,**m.compare(a,b)))
    m.check_repeat(rows)
    rows[idx]["repeat"]["text"]=""
    with pytest.raises(ValueError,match="repeat"):m.check_repeat(rows)

@pytest.mark.parametrize("delta,alter",[(.002,False),(0,True)])
def test_numeric_deviation_blocks_quality_even_when_content_matches(delta,alter):
    import importlib.util
    spec=importlib.util.spec_from_file_location("epsilon_direct",base/"four"/"isolated.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows=[]
    for i,text in enumerate(("42","return x * y","X-BW1000-CANARY-7492","4P4D")):
        a=dict(ids=[10],text=text,logp=[-.1],usage=dict(prompt_tokens=30))
        b=dict(a) if i else dict(a,ids=[11 if alter else 10],logp=[-.1-delta])
        rows.append(dict(first=a,repeat=b,**m.compare(a,b)))
    with pytest.raises(ValueError,match="precision"):m.check_repeat(rows)
    assert m.check_repeat(rows,performance_only=True)==3

@pytest.mark.parametrize("performance",[False,True])
def test_isolated_file_marks_mode(tmp_path,monkeypatch,performance):
    import importlib.util
    spec=importlib.util.spec_from_file_location("mode_direct",base/"four"/"isolated.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    choices=iter(text for text in ("42","return x * y","X-BW1000-CANARY-7492","4P4D") for _ in range(2))
    def query(url,prompt,salt):
        return dict(text=next(choices),logp=[-.1],ids=[5],usage=dict(prompt_tokens=22))
    monkeypatch.setattr(m,"query",query)
    args=[str(tmp_path),"http://127.0.0.1:8101"]
    with pytest.raises(ValueError,match="test mode"):m.main(args+["--performance"])
    m.main(args+(["--performance-only"] if performance else []))
    rows=json.loads((tmp_path/"isolated_8101.json").read_text())
    assert len(rows)==4 and all(r["performance_only"] is performance for r in rows)
    with pytest.raises(ValueError,match="test mode"):m.check_repeat(rows,not performance)
