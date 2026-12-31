from control_plane import SessionPrefixIndexer, ActiveKVHintEngine
from scripts.deploy.conductor import Router
from scripts.bench.run_live_agent_bench import build_sessions
import json
from pathlib import Path

def sample():
    idx=SessionPrefixIndexer()
    for bid,parent,n in [('s',None,16),('a','s',32),('b','a',48),('c','s',32)]:
        idx.register_block(bid,parent,n,"HBM","D")
    idx.bind_session_frontier("one","D","HBM","b")
    return idx

def test_rebind():
    idx=sample()
    idx.bind_session_frontier("one","D","HBM","c")
    assert idx.block_to_sessions["a"]==idx.block_to_sessions["b"]==set()
    assert idx.on_block_evicted("b")==[]
    assert idx.best_anchor("one").frontier_block_id=="c"

def test_evict():
    idx=sample()
    assert idx.on_block_evicted("a")==["one"]
    assert idx.block_to_sessions["b"]==set()
    assert idx.on_block_evicted("b")==[]
    assert idx.best_anchor("one").frontier_block_id=="s"

def test_concurrent_release():
    idx=sample()
    assert idx.reserve_read("b") and idx.reserve_read("b")
    ActiveKVHintEngine(idx).on_close("one")
    assert not idx.bind_session_frontier("two","D","HBM","b")
    assert not idx.reserve_read("b")
    assert not idx.release_read("b")
    assert idx.release_read("b")
    assert not idx.release_read("b")

def test_ppd():
    r=Router("ppd")
    text="x"*5000
    assert r.route("s",text)=="pd"
    r.update("s",text)
    assert r.route("s",text+"new")=="ppd"
    r.inflight=40
    assert r.route("s",text+"new")=="pd"
    r.inflight=0
    r.tpot=.08
    assert r.route("s",text+"new")=="pd"
    r.tpot=0
    assert r.route("s","new repo")=="pd"
    assert "s" not in r.sessions

def test_trace():
    a=build_sessions(64,8,8000,1600,.125)
    assert a==build_sessions(64,8,8000,1600,.125)
    assert any(t["is_break"] for s in a for t in s)
    assert len({s[0]["prompt"] for s in a})==64

def test_metrics():
    for file in Path("results/dp").glob("c*.json"):
        data=json.loads(file.read_text())
        m=data["summary"]
        if m["failed"]: continue
        d=m["metrics_delta"]
        assert m["prefix_cache_hit_rate"]==round(d["vllm:prefix_cache_hits_total"]/d["vllm:prefix_cache_queries_total"],4)
        assert len(data["records"])==m["concurrency"]*8
