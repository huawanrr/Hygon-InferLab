from types import SimpleNamespace as S
import pytest
from benchmarks.trace_replayer.trace_gen import generate_trace
from eight.idle import choose,schedule
from vllm_patches.tier import Catalog,marker
from vllm_patches.idle_store import full_snapshot,estimate,Reclaimer
from vllm_patches.first_input import proof
from vllm_patches.prewarm import Prewarm
from control_plane.cost_model import RestoreVsRecomputeCostModel

def test_announcement():
    trace=generate_trace(8,seed=2026,arrival_span_s=0)
    plan=schedule(trace)
    assert len(plan)==80
    assert sum(v["phase"]=="save" and v["cold"] for v in plan.values())==24
    for (key,t),item in plan.items():
        if item["phase"]=="save":
            assert plan[key,t+1]["phase"]=="wake" and plan[key,t+1]["seed"]==t
            assert choose("B1",item)==("delta","seed")
            assert choose("B2",item)==("delta","save")
        else:
            assert choose("B5",item)==("delta","restore")
    assert choose("B1",None)==("both",None)
    assert choose("B4",None)==("suffix","active")
    assert choose("B3",None)==("suffix",None)

def blocks():
    return [[6],[7],[8],[9],[10],[3,4]],S(blocks=[None]*5+[[S(is_null=False,block_id=i) for i in (1,2,3,4)]])

def test_snapshot():
    fresh,all_ids=blocks()
    assert full_snapshot(fresh,all_ids,8,8,4)[5]==[1,2,3,4]
    assert full_snapshot(fresh,None,0,8,4)==fresh
    with pytest.raises(ValueError):full_snapshot(fresh,all_ids,3,8,4)
    with pytest.raises(ValueError):full_snapshot(fresh,all_ids,4,8,4)
    fresh[5][0]=11
    with pytest.raises(ValueError):full_snapshot(fresh,all_ids,8,8,4)
    fresh[5][0]=3
    fresh[2]=[2]
    with pytest.raises(ValueError):full_snapshot(fresh,all_ids,8,8,4)

def test_catalog(monkeypatch,tmp_path):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    monkeypatch.delenv("BW_COST_PROFILE",raising=False)
    pool=S(blocks=[S(ref_cnt=1) for i in range(12)])
    u=Catalog(pool,4,[3])
    req=S(request_id="r",prompt_token_ids=list(range(32)),num_prompt_tokens=32)
    args=dict(transfer_id="a0",bw_tier="save",bw_local=8,bw_once=True,bw_sid="s")
    fresh,full=blocks()
    assert not u.allocate(req,args,fresh,8,full)
    assert u.saved["s"][1:3]==(16,proof(req.prompt_token_ids[:16]))
    assert u.actions["r"][3:5]==(16,[[6],[7],[8],[9],[10],[1,2,3,4]])
    marker("a0",3).write_text("999")
    u.actions.clear()
    p=dict(transfer_id="a1",bw_tier="restore",bw_local=0,bw_once=True,bw_sid="s")
    u.prepare(req,p)
    assert not u.saved and p["bw_origin"]=="a0" and p["bw_restore_size"]==16
    assert u.allocate(req,p,[*fresh[:5],[1,2,3,4]],16)
    assert u.retire==[("a1","a0",False,999)]
    p=dict(transfer_id="a2",bw_tier="restore",bw_local=0,bw_once=True,bw_sid="s")
    u.prepare(req,p)
    assert "bw_origin" not in p
    u.allocate(req,args,fresh,8,full)
    req.prompt_token_ids[5]=999
    u.prepare(req,p)
    assert "bw_origin" not in p and p["bw_cleanup"]==("a0",999)
    assert not u.saved

def test_cost():
    cfg=dict(p_waiter_ms=300,d_extra_ms_1k=800)
    m=RestoreVsRecomputeCostModel(prefill_ms_per_1k_tok=350,prefill_base_ms=0,prefill_quad_ms_per_1k_sq=0,bw_dram_GBps=1.)
    def predict(q,warm):return estimate(cfg,m,dict(bw_waiters=q),1056,42240,46501,1000000000,0,warm)
    assert not predict(0,True)["restore"] and predict(0,False)["restore"]
    assert predict(31,True)["restore"]
    with pytest.raises(ValueError):estimate(cfg,m,{},1056,42240,42000,10,0,True)

def test_worker_cleanup(tmp_path,monkeypatch):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    prefix="p-archive-3-"
    alive={prefix+"0",prefix+"1","p-other-3-0"}
    def remove(keys):
        alive.difference_update(keys)
        return [0 for k in keys]
    store=S(batch_remove=remove,batch_is_exist=lambda keys:[int(k in alive) for k in keys])
    flash=S(objects={"archive":True},buffers={"archive":[prefix+"0",prefix+"1"]})
    a=S(packets=flash,prefetch=Prewarm(store,3),rank=3,backend=store)
    reaper=Reclaimer(a)
    reaper.schedule("new","archive",True,1024)
    a.prefetch.loading.add("archive")
    reaper.poll()
    assert len(alive)==3 and reaper.pending
    a.prefetch.loading.clear()
    reaper.after=0
    reaper.poll()
    assert not flash.objects and not flash.buffers and not reaper.pending
    assert alive=={"p-other-3-0"}

def test_reclaim_check_does_not_renew_lease(tmp_path,monkeypatch):
    from vllm_patches import idle_store
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    clock=[0.]
    monkeypatch.setattr(idle_store,"time",S(monotonic=lambda:clock[0]))
    checks=[]
    def remove(keys):
        if clock[0]<10:return [0,-706]
        return [-704,0]
    def exists(keys):
        checks.append(clock[0])
        return [0,0]
    store=S(batch_remove=remove,batch_is_exist=exists)
    flash=S(objects={"archive":True},buffers={"archive":["p-archive-3-0","p-archive-3-1"]})
    a=S(packets=flash,prefetch=Prewarm(store,3),rank=3,backend=store)
    reaper=Reclaimer(a)
    reaper.schedule("new","archive",True,1024)
    for t in (0,1,3,6,9):
        clock[0]=t
        reaper.poll()
        assert reaper.pending and not checks and flash.objects and flash.buffers
    clock[0]=12
    reaper.poll()
    assert not reaper.pending and not flash.objects and checks==[12]

def test_warm_unequal_pages():
    from vllm_patches.idle_store import warm_frontier
    from vllm_patches.first_input import proof
    ids=list(range(5000))
    p={"bw_growing":True,"bw_sid":"a"}
    def marker(k,mtp=False):
        end=k+int(mtp)
        return dict(n=k,sid="a",unit=528,end=end,sig=proof(ids[:end]))
    def hint(v,mtp=False):
        return warm_frontier(v,p,ids,2112,3800,1056,mtp)
    for k in (2112,2640):
        assert hint(marker(k))==k and hint(marker(k,True),True)==k-528
    assert not any(hint(marker(k)) for k in (1056,2113,3168,4224))
    for change in (dict(unit=None),dict(unit=0),dict(sid="b"),dict(sig=None),dict(end=2641)):
        assert hint(dict(marker(2640),**change))==0
    m=marker(2640)
    mm=marker(2640,True)
    ids[2640]+=1
    assert hint(m)==2640 and hint(mm,True)==0
    ids[2600]+=1
    assert hint(m)==0

def test_estimate_first_token_tail():
    m=RestoreVsRecomputeCostModel(prefill_ms_per_1k_tok=350,prefill_base_ms=0,prefill_quad_ms_per_1k_sq=0,bw_dram_GBps=8.)
    def guess(k,d=609):
        return estimate(dict(p_waiter_ms=300,d_extra_ms_1k=800),m,{},1056,4224,4224+d,100000000,0,k>0,k)
    for frontier in (0,4224,4752):
        v=guess(frontier)
        assert v["extra"]==609 and v["p_tokens"]==4833-frontier and v["d_extra_ms"]==pytest.approx(487.2)
        assert v["restore"]==(frontier==0)
    assert guess(4752,4219)["p_tokens"]==3691
    for bad in (4223,4833,5280):
        with pytest.raises(ValueError):guess(bad)

@pytest.mark.parametrize("kept,stored,prompt,reusable",[(4752,4224,7205,4224),(7392,7392,10249,6864)])
def test_eagle_lookahead_and_archive_have_distinct_costs(kept,stored,prompt,reusable):
    from vllm_patches.idle_store import warm_frontier
    from vllm_patches.first_input import proof
    m=RestoreVsRecomputeCostModel(prefill_ms_per_1k_tok=350,prefill_base_ms=0,prefill_quad_ms_per_1k_sq=0,bw_dram_GBps=8.)
    ids=list(range(prompt))
    p=dict(bw_growing=True,bw_sid="x")
    hint=dict(n=kept,unit=528,end=kept+1,sig=proof(ids[:kept+1]),sid="x")
    k=warm_frontier(hint,p,ids,stored,prompt,1056,True)
    assert k==reusable
    e=estimate(dict(p_waiter_ms=200,d_extra_ms_1k=800),m,p,1056,stored,prompt,150000000,0,True,k,mtp=True)
    assert e["p_tokens"]==prompt-reusable and e["extra"]==prompt-stored
    assert not warm_frontier(dict(hint,unit=264),p,ids,stored,prompt,1056,True)
    for bad in (stored-1056,stored-527,stored+528):
        with pytest.raises(ValueError):
            estimate({},m,p,1056,stored,prompt,1,0,True,bad,mtp=True)
