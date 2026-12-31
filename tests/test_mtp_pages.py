from types import SimpleNamespace as S
import pytest
from vllm_patches.mtp_pages import source,destination
from vllm_patches.draft_gate import VerifyGate

layout=(5,(0,1,2,3),(4,))

def b(i,hashed=False):
    return S(block_id=i,is_null=i==0,ref_cnt=1,block_hash=b"prior" if hashed else None)

def allocated():
    rows=[[b(0),b(11+i),b(21+i),b(31+i)] for i in range(4)]
    return S(blocks=rows+[[b(41)],[b(51,True),b(52),b(53),b(54)]])

@pytest.mark.parametrize("n",[1,528,529,1056,1057,2112,2113,65005])
def test_separate_scratch(n):
    k=(n+527)//528
    rows=[[0]*(k-1)+[i+1,i+5] for i in range(4)]+[[9],list(range(10,11+k))]
    assert source(rows,n,528,layout)==[[1],[2],[3],[4],[9],list(range(10,10+k))]
    rows[3][k-1]=0
    with pytest.raises(ValueError):source(rows,n,528,layout)

def test_distinct_positions():
    pages=allocated()
    params=dict(bw_local=1056,bw_boundary=2112,bw_inserted=[11,12,13,14])
    assert destination(pages,params,1057,1056,layout)==[[11,21],[12,22],[13,23],[14,24],[41],[52,53]]
    assert destination(pages,dict(bw_local=1056),1056,1056,layout)==[[11],[12],[13],[14],[41],[52]]
    params["bw_inserted"][1]=22
    with pytest.raises(ValueError):destination(pages,params,1057,1056,layout)
    pages.blocks[5][1].ref_cnt=2
    with pytest.raises(ValueError):destination(pages,dict(bw_local=1056),1056,1056,layout)

def test_incremental_mtp_seed():
    from vllm_patches.mtp_pages import prefix
    req=S(num_prompt_tokens=1678,block_hashes=[b"0"],prompt_token_ids=list(range(1678)))
    pool=S(hash_block_size=1056,cached_block_hash_to_block=S(contain=lambda h,i:i==51))
    pages=allocated()
    page=pages.blocks[5][0]
    page.block_hash=b"0"+(5).to_bytes(4,"big")
    page.block_hash_num_tokens=1056
    p=dict(bw_whole=True,bw_actual_local=1056,bw_local=1056,bw_size=1677,bw_cut=1677)
    from vllm_patches.mtp_pages import Coverage
    valid=Coverage(1056)
    assert not prefix(req,pages,p,621,1056,pool,valid)
    assert valid.record(req,pages,1677)==1
    assert prefix(req,pages,p,621,1056,pool,valid)==1677
    assert not prefix(req,pages,dict(p,bw_actual_local=None),621,1056,pool,valid)
    assert not prefix(req,pages,dict(bw_local=1056),0,1056,pool,valid)
    assert prefix(req,pages,dict(bw_local=1056,bw_probe=True,bw_admitted=True),0,1056,pool,valid)==1056
    req.prompt_token_ids[1056]=-1
    assert not prefix(req,pages,p,621,1056,pool,valid)
    req.prompt_token_ids[1056]=1056
    page.block_hash=bytes(bytearray(page.block_hash))
    assert not prefix(req,pages,p,621,1056,pool,valid)
    assert valid.record(req,pages,1677)==1
    assert not prefix(req,pages,p,620,1056,pool,valid)
    assert not prefix(req,pages,dict(p,bw_local=0),621,1056,pool,valid)
    page.ref_cnt=0
    assert not prefix(req,pages,p,621,1056,pool,valid)
    page.ref_cnt=1
    page.block_hash=b"wrong"
    assert not prefix(req,pages,p,621,1056,pool,valid)
    assert prefix(req,pages,dict(p,bw_local=0,bw_actual_local=0),1677,1056,pool)==1677

def test_exact_mtp_seed():
    def decide(seed):
        g=VerifyGate(2,0,lambda live,deny:(live,deny))
        return g.decide(S(num_reqs=2),S(req_ids=["a","b"],num_computed_tokens_np=[1057,0],num_scheduled_tokens=[1,1],num_draft_tokens=0,_bw_imported=seed),False)
    assert decide({"a":1057})
    for seed in ({},{"b":1057},{"a":1056}):assert not decide(seed)

def test_stored_lookahead_identity():
    from vllm_patches.tier import Catalog
    a=S(prompt_token_ids=[1,2,3,4,5,6])
    b=S(prompt_token_ids=[1,2,3,4,7,6])
    old=Catalog(None,4,[0])
    spec=Catalog(None,4,[0],mtp=True)
    assert old.identity(a,4)==old.identity(b,4)
    assert spec.identity(a,4)!=spec.identity(b,4)
    with pytest.raises(ValueError):spec.identity(a,6)

def test_resident_only_on_verified_chain():
    from collections import namedtuple
    from vllm_patches.mtp_pages import Coverage
    row=b(51)
    row.block_hash=b"0"+(5).to_bytes(4,"big")
    row.block_hash_num_tokens=4
    p=dict(bw_probe=True,bw_tier="resident",do_remote_prefill=True)
    req=S(num_prompt_tokens=6,num_tokens=6,prompt_token_ids=[1,2,3,4,5,6],block_hashes=[b"0"],kv_transfer_params=p)
    rows=[[b(i)] for i in range(1,5)]+[[],[row]]
    group=namedtuple("Group","group_ids use_eagle")
    class Finder:
        attention_groups=[group([5],True),group([0,1,2,3],False)]
        full_attention_group_id=5
        def find_longest_cache_hit_per_group(self,hashes,n):
            assert n==5 and self.attention_groups[0].use_eagle
            return rows,[5,5,5,5,0,4]
        def find_longest_cache_hit(self,hashes,n):
            assert n==5 and hashes==[b"0"] and not any(g.use_eagle for g in self.attention_groups)
            return rows,4,0
    manager=S(coordinator=Finder(),create_kv_cache_blocks=lambda r:S(blocks=r),prefix_cache_lookup_enabled=lambda _:True)
    c=Coverage(4)
    miss=(None,0,0,False)
    def live():return c.resident(manager,req,miss)
    assert live()==miss
    assert c.record(req,S(blocks=rows),4)==1 and live()[1]==4
    assert manager.coordinator.attention_groups[0].use_eagle
    p["bw_tier"]="restore"
    assert live()==miss
    manager.block_pool=S(hash_block_size=4,cached_block_hash_to_block=S(contain=lambda h,i:i==51))
    p.update(bw_whole=True,bw_probe=False,bw_tier="save",bw_size=5,bw_cut=5,transfer_id="test",remote_engine_id="i",remote_bootstrap_addr="b")
    hit=live()
    assert hit[1:]==(4,0,True) and hit[0].blocks==([],[],[],[],[],[row])
    manager.coordinator.attention_groups=[group([5],False),group([0,1,2,3],True)]
    assert live()==miss
    manager.coordinator.attention_groups=[group([5],True),group([0,1,2,3],True)]
    assert live()==miss
    manager.coordinator.eagle_group_ids=set(range(6))
    assert live()[1:]==(4,0,True)
    del p["transfer_id"]
    assert live()==miss
    p.update(bw_whole=False,bw_probe=True,bw_tier="resident",transfer_id="test")
    assert live()[1:]==(4,0,False)
    p.update(bw_whole=True,bw_probe=False,bw_tier="save")
    manager.coordinator.attention_groups=[group([5],True),group([0,2,3],True)]
    assert live()==miss
    manager.coordinator.attention_groups=Finder.attention_groups
    p["bw_cut"]=4
    assert live()==miss
    p["bw_cut"]=5
    manager.block_pool.cached_block_hash_to_block.contain=lambda h,i:False
    assert live()==miss
    manager.block_pool.cached_block_hash_to_block.contain=lambda h,i:True
    p["bw_skip"]=True
    assert live()==miss
    p["bw_skip"]=False
    req.prompt_token_ids[4]=8
    assert live()==miss
    p.update(bw_probe=True,bw_whole=False,bw_tier="resident")
    req.prompt_token_ids[4]=8
    assert live()==miss
    req.prompt_token_ids[4]=5
    row.block_hash=bytes(bytearray(row.block_hash))
    assert live()==miss and manager.coordinator.attention_groups[0].use_eagle

@pytest.mark.parametrize("policy",["seed","save"])
def test_absent_mtp_witness_no_transaction(policy):
    from vllm_patches.tier import Catalog
    c=Catalog(None,4,[0],transactional=True,mtp=True)
    r=S(request_id="r",prompt_token_ids=[1,2,3,4])
    p=dict(bw_tier=policy,bw_sid="s",transfer_id="tid")
    assert c.allocate(r,p,[],4) is False
    assert not c.in_progress and not c.latest and not c.saved

@pytest.mark.parametrize("failed",[False,True])
def test_probe_retry_new_local_evidence(monkeypatch,failed):
    pytest.importorskip("vllm")
    from vllm_patches import hetero_plus as hp
    from vllm_patches.mtp_pages import Coverage,prefix
    from vllm_patches.mtp_join import handoff
    from vllm_patches.wake import redo
    calls=[]
    monkeypatch.setattr(hp,"announce",lambda *a,**kw:calls.append((a,kw)))
    h=object.__new__(hp.HeteroCacheConnector)
    h.active=h.producer=h.catalog=False
    h.rank=0
    h.physical=1056
    n=3456
    p=dict(bw_probe=True,bw_tier="resident",bw_wake_limit=1024,bw_cut=3168,transfer_id="probe",do_remote_prefill=True)
    r=S(num_prompt_tokens=n,kv_transfer_params=p)
    assert h.get_num_new_matched_tokens(r,2112)==(None,False)
    assert p["bw_local"]==2112 and calls[0][1]["retry"]
    new=redo(p)
    assert set(new).isdisjoint({"bw_local","bw_probe","bw_actual_local","bw_redirect"})
    new.update(bw_whole=True,bw_size=n,bw_cut=n,transfer_id=p["transfer_id"],bw_prompt=n+1,do_remote_prefill=True,bw_native=True,bw_first=7)
    req=S(request_id="r",num_prompt_tokens=n+1,num_tokens=n+1,num_computed_tokens=n,kv_transfer_params=new,
        block_hashes=[b"a"],prompt_token_ids=list(range(n))+[7])
    size,async_load=h.get_num_new_matched_tokens(req,1056)
    assert async_load and size==2400 and new["bw_local"]==new["bw_actual_local"]==1056
    pages=allocated()
    page=pages.blocks[5][0]
    page.block_hash=b"a"+(5).to_bytes(4,"big")
    page.block_hash_num_tokens=1056
    pool=S(hash_block_size=1056,cached_block_hash_to_block=S(contain=lambda h,i:i==51))
    coverage=Coverage(1056)
    prior=S(block_hashes=[b"a"],prompt_token_ids=list(range(1057))+[8,9])
    assert coverage.record(prior,pages,1056)==1
    proof=prefix(req,pages,new,size,1056,pool,coverage)
    assert proof==n and handoff(req,1,(proof,new["transfer_id"],1056))==7
    assert not prefix(req,pages,dict(new,bw_local=2112),size,1056,pool,coverage)
    h.mtp=h.hybrid_reuse=True
    h.retain_layout=layout
    h.loading,h.pulls,h.pending_imports,h.pending,h.deferred={},{},{},{},{}
    h.pool,h.coverage,h.exclusive=pool,coverage,set()
    h.failed_loads,h.map_probes,h.pending_prompts=set(),[],{}
    h.trace_p,h.trace_d,h.pending_steps,h.step_number=False,True,{},0
    h.register_prompt(req)
    h.update_state_after_alloc(req,pages,size)
    assert h.pending_imports=={"r":(n,p["transfer_id"],1056)}
    monkeypatch.setenv("BW_MTP_JOIN","1")
    monkeypatch.setenv("BW_FIRST_GRAPH","0")
    ticket=S(num_scheduled_tokens={"r":1},total_num_scheduled_tokens=1,scheduled_spec_decode_tokens={})
    idle=S(num_scheduled_tokens={},total_num_scheduled_tokens=0)
    assert not hasattr(h.build_connector_meta(idle),"bw_imported")
    h.loading.pop("r")
    if failed:h.failed_loads.add("r")
    meta=h.build_connector_meta(ticket)
    assert not h.pending_imports
    if failed:
        assert not hasattr(meta,"bw_imported") and not hasattr(meta,"bw_decode_inputs")
    else:
        assert meta.bw_imported=={"r":(n,p["transfer_id"],1056)} and meta.bw_decode_inputs=={"r":7}

@pytest.mark.parametrize("case",["legacy","full","mtp_end","oserr","missing","tracked","watch_error"])
def test_optional_hint_after_ticket(monkeypatch,tmp_path,case):
    pytest.importorskip("vllm")
    from vllm_patches import hetero_plus as hp
    from vllm_patches.idle_store import warm_frontier
    from vllm_patches.first_input import proof
    h=object.__new__(hp.HeteroCacheConnector)
    h.producer=True
    h.physical=528
    h.mtp=case=="mtp_end"
    h.trace_p=True
    h.trace_d=False
    h.pending_steps={"r":1}
    h.pending_prompts={"r":1}
    h.pending_imports={}
    h.catalog=None
    h.active=S(sessions={"s":(0,1584,[(91,b"sig",1584)])},observe=lambda *a:None)
    h.frontier_watch=None
    p=dict(transfer_id="a001",bw_active=True,bw_sid="s",bw_tier="save",bw_growing=True,bw_whole=True,bw_cut=1584,do_remote_decode=True)
    r=S(request_id="r",kv_transfer_params=p,prompt_token_ids=list(range(1584)),status=S(name="FINISHED_LENGTH_CAPPED"),num_computed_tokens=1584)
    order=[]
    def save(path,hint):
        order.append("hint")
        if case=="oserr":raise OSError("read only")
        assert hint["n"]==1584
        if case=="legacy":assert "sig" not in hint
        elif case=="mtp_end":
            assert hint["sig"] is None
            assert warm_frontier(hint,p,r.prompt_token_ids+[2,3],1056,1586,1056,True)==0
        else:assert hint["sig"]==proof(r.prompt_token_ids)
    def finish(*a):
        order.append("main")
        return True,None
    if case in ("tracked","watch_error"):
        from vllm_patches.frontier_watch import FrontierWatch
        from vllm_patches import publication
        h.frontier_watch=FrontierWatch(None)
        def tracked(path,hint):
            assert path==tmp_path/"pkeep-a001" and h.frontier_watch.index[b"sig"]=={"a001"}
            order.append("watch")
            if case=="watch_error":raise OSError("failure after publication setup")
            save(path,hint)
        monkeypatch.setattr(publication,"publish",tracked)
    monkeypatch.setattr(hp.HeteroConnector,"request_finished_all_groups",finish)
    monkeypatch.setattr(hp,"publish",save)
    monkeypatch.setattr(hp,"emit",lambda k,*a,**kw:order.append(k))
    monkeypatch.setenv("BW_FRONTIER_COST","0" if case=="legacy" else "1")
    if case=="missing":monkeypatch.delenv("BW_FEEDBACK",raising=False)
    else:monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    assert h.request_finished_all_groups(r,[])==(True,None)
    assert not h.pending_steps and not h.pending_prompts
    if case=="tracked":
        assert order==["main","watch","hint"] and "a001" in h.frontier_watch.hints
    elif case=="watch_error":
        assert order==["main","watch","pkeep_skip"] and not h.frontier_watch.hints and not h.frontier_watch.index
    else:assert order==(["main"]+([] if case=="missing" else ["hint"])+(["pkeep_skip"] if case in ("oserr","missing") else []))
