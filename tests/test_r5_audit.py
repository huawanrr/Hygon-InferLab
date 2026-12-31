from pathlib import Path
import sys
import pytest
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/f) for f in ("eight","scripts/bench","benchmarks/trace_replayer")]
from join_probe import select
from route_report import cost_audit,guard_audit,pair
from residency_probe import layout

def test_join_requires_attribution_and_actual_overlap():
    tid="t"
    row=dict(attribution="complete",tid=[tid],reason="join",step=18,n=1,drafts=1,rank=2,stamp=15.)
    def cover(changes):
        g={tid:dict(D_in=[dict(stamp=11)],D_out=[dict(stamp=17)],D_rank_batch=[dict(rank=2)],
            draft_commit=[{**row,**changes}])}
        return select(tid,2,g,12,18)
    assert cover({})==[18]
    for bad in (dict(tid=["other"]),dict(tid=[tid,"other"]),dict(rank=3),dict(stamp=17.5),dict(stamp=11.5),
        dict(n=2),dict(drafts=0),dict(reason="import"),dict(attribution="partial")):
        assert not cover(bad)

def test_distinguishes_legacy_and_current_frontier():
    c=dict(tid="new",delta=2000,n=4224,limit=1024,predicted_warm=False,restore=False,prediction=True)
    rows=[dict(sid="a",turn=0,tid="old",decision=None),dict(sid="a",turn=1,tid="new",decision=c,tokens=6224,
        visit=dict(seed=0),path="first",loaded=0)]
    g=dict(old=dict(keep=[dict(role="P",boundary=4752)],store_put=[dict(n=4224)]),new=dict(P_hit=[dict(local=4752)]))
    assert cost_audit(rows,g,False)["misclassified"]==1
    c.update(p_frontier=4752,p_tokens=1472,predicted_warm=True,extra=2000)
    assert cost_audit(rows,g,True)["misclassified"]==0
    c["p_tokens"]+=528
    with pytest.raises(ValueError):cost_audit(rows,g,True)
    c.update(p_tokens=1472,restore=True)
    with pytest.raises(ValueError):cost_audit(rows,g,True)

def test_busy_guard_denies_oversized_and_reports():
    rows=[dict(phase="ordinary",sid="a",turn=2,tid="x",path="first",local=9000,tokens=11691)]
    b=dict(pressure=.1,tpot=.022,inflight=1,probes=0,budget=0,estimate=2691,probe=False)
    groups={"x":dict(ppd_budget=[b],wake_plan=[],P_in=[{}],probe_closed=[])}
    router={"x":dict(growing=True)}
    result=guard_audit(rows,groups,router)
    assert result["busy"]==1 and result["oversized"]==0
    b.update(budget=3072,probe=True)
    with pytest.raises(ValueError):guard_audit(rows,groups,router)
    groups["x"]["ppd_budget"]=[]
    with pytest.raises(ValueError):guard_audit(rows,groups,router)

def test_compare_includes_both_directions_and_rejects_different_inputs():
    def rows(y):
        return {("s",i):dict(sid="s",turn=i,ok=flag,ttft=1 if flag else 2.5,tokens=99,tail=1,path="first") for i,flag in enumerate(y)}
    a,b=rows([True,False,False]),rows([False,True,False])
    q=pair(a,b,a.keys())
    assert q["gained"]==q["lost"]==1
    b["s",1]["tokens"]=100
    with pytest.raises(ValueError):pair(a,b,a.keys())

def test_balanced_probe_order():
    o=layout(4)
    assert sorted(o)==[(rank,s) for rank in range(4) for s in ("B1","B5")]
    assert [stage for _,stage in o[::2]]==["B1","B5","B1","B5"]
    for n in (True,0,2,8):
        with pytest.raises(ValueError):layout(n)

def test_pressure_trace_observed_on_both_paths(monkeypatch,tmp_path):
    import json
    import trace_parts
    from residency_probe import audit
    rows=[]
    data=[]
    def visit(kind,stage,turn,start,route):
        sid=stage+"-0"
        tid=stage+str(turn)
        payload=dict(rank=0,stage=stage if turn<2 else "B1",owner=stage,turn=turn,key=sid,
            answer="X-HGU-1380",target="X-HGU-1380",match=True,ids=[1],mode="async-check",
            begin=start,end=start+1,origin=tid if kind=="save" else None,
            sha="wake" if turn else "start",usage=dict(prompt_tokens=9560 if turn else 9548))
        rows.append(payload)
        def add(k,**d):
            event=dict(kind=k,tid=tid,**d)
            data.append(event)
            return event
        add("router",session=sid,variant="first",turn=turn,path=route,begin=start)
        add("D_rank_batch",rank=0)
        if route=="first":
            add("P_in")
            add("P_hit",local=0)
            add("release",expired=False)
        if kind=="save":
            add("tier_commit",success=True,current=True)
            add("store_put",n=9504,bytes=123)
            add("keep",role="P",boundary=9504)
            add("p_frontier_lost",reason="eviction",boundary=9504,stamp=28)
        if kind in ("evict","restore"):add("tier_evict",removed=4)
        if kind=="restore":
            add("tier_gc",remaining=0,bytes=123,origin="B50")
            add("tier_cost",extra=56,delta=56,n=9504,p_frontier=0,predicted_warm=False,p_tokens=9560,restore=True)
            add("store_get",origin="B50",bytes=123,n=9504,verified=True,packets=2)
    visit("seed","B1",0,1,"first")
    visit("save","B5",0,3,"first")
    for i in range(4):rows.append(dict(stage="fill",begin=20+i*3,end=21+i*3,salt=str(i),usage=dict(prompt_tokens=52000)))
    visit("evict","B1",1,35,"first")
    visit("restore","B5",1,38,"store")
    visit("post","B5",2,42,"first")
    for row in rows:row["ttft_ms"]=5
    (tmp_path/"cold1.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    monkeypatch.setattr(trace_parts,"events",lambda d:data)
    assert audit(tmp_path,True,1)["pairs"][0]["confirmed_cold"]
    hit=next(v for v in data if v["kind"]=="P_hit" and v["tid"]=="B52")
    hit["local"]=9504
    assert not audit(tmp_path,True,1)["pairs"][0]["confirmed_cold"]
    loss=next(v for v in data if v["kind"]=="p_frontier_lost")
    loss["reason"]="watch_limit"
    with pytest.raises(ValueError):audit(tmp_path,True,1)

def test_paired_boundaries_only_when_cold_stays_bounded():
    from tail_probe import compare,SIZES
    def arm(extra):
        return dict(extra=extra,joint=0 if extra else 6,warm_ms=950 if extra else 1200,
            cold_ms=4830 if extra else 4800,tail_ms=122 if extra else 435,
            rows=[dict(n=n,inputs=["fixed"],outputs=[[1,2]],hit=9504,widths=[4224,528,n%528],
                warm_ms=900 if extra else 1200)for n in SIZES])
    left,right=arm(False),arm(True)
    assert compare(left,right)["eligible"]
    assert not compare(left,dict(right,cold_ms=5400))["eligible"]
    with pytest.raises(ValueError):compare(left,dict(right,joint=1))
    with pytest.raises(ValueError):compare(left,dict(right,rows=[]))
    for field in ("outputs","inputs","hit","widths","n"):
        bad=arm(True)
        bad["rows"][2][field]=None
        with pytest.raises(ValueError):compare(left,bad)
    for x in right["rows"][:3]:x["warm_ms"]=1220
    assert not compare(left,right)["eligible"]

@pytest.mark.parametrize("anchor",[True,False])
def test_join_probe_uses_production_gateway_contract(anchor,monkeypatch):
    from join_probe import payload
    from vllm_patches import first_route
    body=payload("case-3",anchor)
    assert body["ignore_eos"] is False and body["max_tokens"]==(128 if anchor else 16)
    assert first_route.supported(body) and not first_route.supported(dict(body,ignore_eos=True))
    monkeypatch.setattr(first_route,"supported",lambda data:False)
    with pytest.raises(ValueError,match="unsupported request"):payload("case-3",anchor)

def test_peak_window_evidence_without_rewriting_old_rows():
    from long_report import pauses
    row=dict(first_gap_ms=200,peak_gap_ms=600,visible_chunks=4,ttft_s=1,stop=15,start=12,total_s=3,tpot_ms=22)
    recorded=dict(row,peak_gap_window=[13.2,13.8])
    assert pauses({"k":row})==pauses({"k":recorded})
    for span in ([12.2,12.8],[13.1,13.9],[14.6,15.2],[13.9,13.3],None):
        with pytest.raises(ValueError):pauses({"k":dict(row,peak_gap_window=span)})

def test_join_audit_uses_only_migration_timestamps():
    from join_probe import migration_between
    route={"kind":"router","begin":1,"stop":3}
    e={"kind":"ep_guard_commit","stamp":4}
    assert not migration_between([route,e],0,3)
    assert migration_between([route,e],0,5)
    with pytest.raises(KeyError):migration_between([{"kind":"ep_guard_commit"}],0,5)
