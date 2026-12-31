from types import SimpleNamespace as S
import pytest
from vllm_patches import boundary as b
from vllm_patches.hetero_layout import compile_plan
from vllm_patches.first_input import proof
from eight import idle

def page(i):
    return S(block_id=i,is_null=i==0,ref_cnt=1,block_hash=None)

def example():
    params=dict(bw_whole=True,bw_tier="save",bw_size=2113,bw_actual_local=0,transfer_id="unit")
    r=S(prompt_token_ids=list(range(2114)),num_prompt_tokens=2113,num_computed_tokens=0,
        kv_transfer_params=params,block_hashes=[b"1",b"2",b"3",b"4"])
    k=b.choose(params,r.num_prompt_tokens,1056)
    src=[page(i) for i in range(10,14)]
    for i,x in enumerate(src):
        x.block_hash=b"4"+i.to_bytes(4,"big")
        x.block_hash_num_tokens=k
    pins=[]
    pool=S(hash_block_size=528,get_cached_block=lambda h,g:src,touch=pins.extend,
        cached_block_hash_to_block=S(contain=lambda *args:True),get_num_free_blocks=lambda:10,
        get_new_blocks=lambda n:[page(i) for i in range(21,21+n)])
    blocks=S(blocks=[[page(0),page(0),page(i)] for i in range(1,5)]+[[page(5)],[page(6),page(7),page(8)]])
    return pool,r,params,pins,k,blocks

def test_exact_snapshot_excludes_terminal():
    pool,r,p,pins,k,allocated=example()
    assert k==2112
    p["bw_boundary"]=k
    assert b.cap(r,8192,1056)==1056
    assert b.cap(r,512,1056)==512
    assert b.cap(r,1,2112)==1
    offer,held=b.pin(pool,r,p)
    assert held==pins and len(held)==4
    assert offer["proof"]==proof(r.prompt_token_ids[:k])
    p.pop("bw_boundary")
    b.accept(r,p,offer,1056)
    assert p["bw_boundary"]==k
    for bad in (dict(n=1056),dict(proof="wrong"),dict(states=[11]*4)):
        with pytest.raises(ValueError):b.accept(r,p,dict(offer,**bad),1056)
        assert "bw_boundary" not in p
    b.accept(r,p,offer,1056)
    pool.hash_block_size=1056
    b.attach(pool,r,allocated,p,1056)
    ids,n=b.snapshot(allocated,p,1056)
    assert ids==[[21],[22],[23],[24],[],[6,7]] and n==2112
    assert [row[-1].block_id for row in allocated.blocks]==[1,2,3,4,5,8]
    allocated.blocks[5][0].ref_cnt=0
    with pytest.raises(ValueError):b.snapshot(allocated,p,1056)

def test_missed_checkpoint_and_no_storage():
    pool,r,p,pins,k,allocated=example()
    p["bw_boundary"]=k
    pool.get_cached_block=lambda *args:None
    assert b.pin(pool,r,p)==(None,()) and not pins
    pool.hash_block_size=1056
    pool.get_num_free_blocks=lambda:2
    b.attach(pool,r,allocated,p,1056)
    assert "bw_boundary" not in p
    with pytest.raises(ValueError):b.snapshot(allocated,p,1056)

def test_composable_choices():
    for stage in idle.STAGES:
        assert idle.choose(stage,None,True)==("first","active" if stage in ("B4","B5") else None)
        for phase in ("save","wake"):
            visit=dict(phase=phase)
            assert idle.choose(stage,visit,True)==("first",idle.choose(stage,visit)[1])

def test_stale_parameter():
    pool,r,p,pins,k,allocated=example()
    p.update(bw_boundary=k,bw_inserted=[1,2,3,4])
    b.accept(r,p,None,1056)
    assert "bw_boundary" not in p and "bw_inserted" not in p
    pool.hash_block_size=1056
    p.update(bw_boundary=k,bw_actual_local=k)
    for group,row in enumerate(allocated.blocks[:4]):
        v=page(10+group)
        v.block_hash_num_tokens=k
        v.block_hash=r.block_hashes[1]+group.to_bytes(4,"big")
        row[1]=v
    b.attach(pool,r,allocated,p,1056)
    assert "bw_inserted" not in p
    assert b.snapshot(allocated,p,1056)[0][3]==[13]

def test_reopen_exactly_one_checkpoint():
    pool,r,p,pins,k,allocated=example()
    pool.hash_block_size=1056
    p.update(bw_boundary=k)
    b.attach(pool,r,allocated,p,1056)
    r.request_id="r"
    r.num_computed_tokens=p["bw_size"]
    groups=[S(num_cached_block={"r":2},req_to_blocks={"r":row}) for row in allocated.blocks]
    manager=S(coordinator=S(single_type_managers=groups))
    b.reopen(manager,r,1056)
    assert [g.num_cached_block["r"] for g in groups]==[1,1,1,1,2,2]
    b.reopen(manager,r,1056)
    p["bw_inserted"]=[10,21,22,23]
    with pytest.raises(ValueError):b.reopen(manager,r,1056)

def test_deferred_archive(monkeypatch,tmp_path):
    from vllm_patches.tier import Catalog,marker
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    pool,r,p,pins,k,allocated=example()
    r.request_id="r"
    pool.hash_block_size=1056
    p.update(bw_boundary=k,bw_sid="s")
    b.attach(pool,r,allocated,p,1056)
    u=Catalog(pool,1056,[2],transactional=True)
    old=("old",1056,"a",[])
    u.saved["s"]=old
    u.stored.add("old")
    u.allocate(r,p,[],2113,allocated)
    assert u.saved["s"]==old and not u.retire
    u.settle("r")
    assert u.saved["s"]==old and not u.retire
    u.allocate(r,p,[],2113,allocated)
    marker("unit",2).write_text("12")
    u.settle("r")
    assert u.saved["s"][0]=="unit" and len(u.retire)==1 and u.retire[0][1]=="old"
    assert not u.in_progress and u.stored=={"unit"}

@pytest.mark.parametrize("n",[1,1055,1056,1057,2112,2113,2721,6983,64947])
@pytest.mark.parametrize("tier",[None,"active","evict","resident","restore","seed","save"])
def test_only_snapshot_producers_create_extra_boundary(n,tier):
    p=dict(bw_whole=True,bw_active=True,bw_size=n,bw_tier=tier)
    need=tier in ("seed","save")
    target=n//1056*1056 if need else 0
    p["bw_boundary"]=b.choose(p,n,1056)
    assert p["bw_boundary"]==target
    r=S(kv_transfer_params=p,num_computed_tokens=0,num_prompt_tokens=n)
    assert b.cap(r,n)==(target or n)
    assert b.choose({**p,"bw_active":False},n,1056)==target
    assert b.choose({**p,"bw_whole":False},n,1056)==0
    if not need:
        assert b.pin(None,r,p)==(None,())
        b.accept(r,p,None,1056)
        assert "bw_boundary" not in p and p["bw_active"]
        with pytest.raises(ValueError):b.accept(r,p,dict(n=1056,states=[1,2,3,4]),1056)
        assert "bw_boundary" not in p
