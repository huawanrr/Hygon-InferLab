import asyncio
from types import SimpleNamespace as S
import pytest
from control_plane.online import Conversation
from vllm_patches.wake import choose,redo,suffix_tokens,close_probe
from vllm_patches.snapshot_lane import ArchiveNotice,Copies
from vllm_patches.tier import Catalog,marker
from vllm_patches.prefill_priority import cold_cap

def test_physical_limits():
    p=dict(bw_wake_limit=1024,bw_tier="restore",bw_restore_size=7392,bw_cut=9504,bw_origin="a")
    assert choose(p,10249,0)==("first",7392)
    assert choose(p,8416,0)==("store",7392)
    assert choose(p,8417,0)==("first",7392)
    assert choose(p,8416,7392)==("local",7392)
    assert choose(dict(p,bw_origin=None),8200,0)==("first",0)
    assert choose(dict(p,bw_tier="resident"),10249,7392)==("first",7392)
    p=dict(bw_limit=3072,bw_wake_limit=1024)
    assert choose(p,20000,17952)==("first",17952)
    assert choose(p,20000,17309)==("first",17309)
    assert choose(p,20000,18976)==("local",18976)
    assert choose(p,20000,18975)==("first",18975)
    assert choose(dict(p,bw_wake_limit=528),20000,19471)==("first",19471)
    for invalid in (None,False,-1,"3072",1024.5):
        assert choose(dict(p,bw_limit=invalid),20000,19999)==("first",19999)
    assert choose(p,20000,15840)==("first",15840)
    assert choose(p,20000,0)==("first",0)
    with pytest.raises(ValueError):choose(dict(p,bw_wake_limit=2048),20000,0)

def test_front_retry():
    p=redo(dict(bw_tier="restore",bw_probe=True,bw_limit=0,bw_origin="old",bw_active=True,bw_sid="sid",bw_cost=True))
    assert p==dict(bw_active=True,bw_sid="sid",bw_aligned=False,bw_reentered=True)
    assert cold_cap(S(kv_transfer_params=dict(p,bw_whole=True,bw_yield=True,bw_chunk=1584),priority=-1),6500,528)==6500

def test_token_units():
    def h(s):return Conversation(dict(messages=[dict(role="user",content=s)]))
    old=h("seed"*200)
    cur=h("seed"*200+" office"*1200)
    assert cur.follows(old.signature())
    tok=S(encode=lambda x,add_special_tokens:S(ids=x.split()))
    assert suffix_tokens(cur,old.signature(),tok)==1200

def test_probe_wait(tmp_path):
    async def run():
        task=asyncio.create_task(asyncio.sleep(30))
        address=str(tmp_path/"q")
        (tmp_path/"q.closed").write_text("0")
        await close_probe(task,address)
        assert task.cancelled()
        assert not (tmp_path/"q.closed").exists()
        with pytest.raises(TimeoutError):await close_probe(task,address,.001)
    asyncio.run(run())

def test_deferred_catalog(monkeypatch,tmp_path):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    c=Catalog(None,1056,[0],transactional=True)
    for i in range(3):
        rid,tid,sid=f"r{i}",f"a{i}",f"s{i}"
        c.latest[sid]=tid
        c.in_progress[rid]=sid,(tid,1056,"digest",[]),"save"
        c.update({rid},set(),ArchiveNotice({rid},set()))
        assert sid not in c.saved and rid in c.detached
        c.finish_request(rid,dict(bw_normal_finish=i!=1))
        if i==2:c.prepare(None,dict(bw_tier="restore",bw_sid=sid,bw_once=True,transfer_id="new"))
        marker(tid,0).write_text("13")
        c.update(set(),set(),ArchiveNotice(set(),{rid}))
        assert (sid in c.saved)==(i==0)
    assert len(c.retire)==2 and not c.in_progress and not c.detached

def test_failed_deferred_copy(monkeypatch,tmp_path):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    c=Catalog(None,1056,[2],transactional=True)
    c.latest["s1"]="ab"
    c.in_progress["r1"]="s1",("ab",1056,"digest",[]),"save"
    c.update({"r1"},{"r1","other"},ArchiveNotice({"r1"},set()))
    assert c.aborted=={"r1"}
    marker("ab",2).write_text("10")
    c.update(set(),set(),ArchiveNotice(set(),{"r1"}))
    assert not c.saved and not c.detached and not c.aborted and not c.in_progress
    assert c.retire==[("ab","ab",True,0)]
    multi=Catalog(None,1056,[0,1],transactional=True)
    with pytest.raises(ValueError,match="one writer"):multi.update(set(),set(),ArchiveNotice({"x"},set()))
    assert not multi.detached

@pytest.mark.parametrize("n,direct",[(2081,False),(1800,True),(2080,False)])
def test_choose_before_evict(monkeypatch,tmp_path,n,direct):
    from vllm_patches.first_input import proof
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    monkeypatch.delenv("BW_COST_PROFILE",raising=False)
    evicted=[]
    h=b"X"
    block=S(ref_cnt=0,is_null=False,block_hash=h+(5).to_bytes(4,"big"),block_hash_num_tokens=1056)
    pool=S(blocks={5:block},cached_block_hashes_by_block={},hash_block_size=1056,
        cached_block_hash_to_block=S(contain=lambda h,b:True),evict_blocks=evicted.append)
    c=Catalog(pool,1056,[1],transactional=True)
    c.commit("s",("job",1056,proof([1]*1056),[[],[],[],[],[],[5]]),"save")
    marker("job",1).write_text("4096")
    req=S(request_id="id",num_prompt_tokens=n+int(direct),prompt_token_ids=[1]*(n+1),block_hashes=[h])
    p=dict(bw_sid="s",transfer_id="wa",bw_wake_limit=1024,bw_once=True,bw_tier="evict" if direct else "restore",
        bw_whole=direct,bw_direct_first=direct,bw_cut=1056)
    c.prepare(req,p)
    if n==2080:
        assert "s" in c.saved and not c.retire
        assert evicted==[{5}] and choose(p,n,0)==("store",1056)
    else:
        assert not evicted and "bw_origin" not in p
        assert not c.claims and not c.protected and not c.saved and len(c.retire)==1
        if not direct:assert choose(p,n,0)==("first",1056)
    c.cleanup(p)
    c.cleanup(p)
    assert not c.saved and not c.stored and not c.claims
    assert c.retire==[("wa","job",False,4096)]

def archive_case(monkeypatch,tmp_path):
    from vllm_patches.first_input import proof
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    monkeypatch.delenv("BW_COST_PROFILE",raising=False)
    evictions=[]
    h=b"x"
    b=S(block_hash=h+(5).to_bytes(4,"big"),ref_cnt=0,is_null=False,block_hash_num_tokens=1056)
    pool=S(blocks={5:b},cached_block_hashes_by_block={},hash_block_size=1056,
        cached_block_hash_to_block=S(contain=lambda h,x:True),evict_blocks=evictions.append)
    c=Catalog(pool,1056,[1],transactional=True)
    old=("src",1056,proof([1]*1056),[[],[],[],[],[],[5]])
    c.commit("s",old,"save")
    marker("src",1).write_text("4096")
    req=S(request_id="id",num_prompt_tokens=1800,prompt_token_ids=[1]*4800,block_hashes=[h])
    params=dict(bw_sid="s",transfer_id="w",bw_wake_limit=1024,bw_once=True,bw_tier="restore",bw_cut=1056)
    return c,req,params,evictions,old

def test_explicit_evict_long(monkeypatch,tmp_path):
    c,req,p,evicted,_=archive_case(monkeypatch,tmp_path)
    req.num_prompt_tokens=4800
    p.update(bw_tier="evict",bw_whole=True)
    c.prepare(req,p)
    assert evicted==[{5}] and len(c.retire)==1 and not c.saved and not c.claims

def test_busy_then_overwrite(monkeypatch,tmp_path):
    c,req,p,evicted,old=archive_case(monkeypatch,tmp_path)
    c.prepare(req,p)
    assert p["bw_origin"]=="src"
    c.latest["s"]="new"
    c.prepare(req,dict(bw_tier="restore",bw_sid="s",bw_once=True,transfer_id="other"))
    assert c.latest["s"]=="new" and not c.retire and c.saved["s"]==old
    c.commit("s",("new",*old[1:]),"save")
    assert not c.retire and "src" in c.stored
    c.cleanup(p)
    c.cleanup(p)
    assert c.retire==[("w","src",False,4096)] and c.stored=={"new"}
    assert not c.claims and not c.protected and c.saved["s"][0]=="new"

def test_cancel_order(monkeypatch,tmp_path):
    c,req,p,evicted,old=archive_case(monkeypatch,tmp_path)
    assert not c.cancel("s","diff","w")
    c.prepare(req,dict(p,bw_expected="new"))
    assert c.saved["s"]==old and not c.retire and not evicted
    c.prepare(req,p)
    assert not c.cancel("s","src","lost")
    c.cleanup(p)
    assert not c.cancel("s","src","lost") and len(c.retire)==1
    c.commit("s",("two",*old[1:]),"save")
    assert c.cancel("s","two","drop") and not c.saved
    assert c.retire[-1]==("drop","two",True,0)
    c.latest["s"]="future"
    assert c.cancel("s","future","drop") and not c.latest

def test_bad_marker_and_pool_error(monkeypatch,tmp_path):
    c,req,p,evicted,_=archive_case(monkeypatch,tmp_path)
    marker("src",1).write_text("torn")
    c.prepare(req,p)
    assert not c.claims and not c.protected and not evicted and not c.saved and c.retire==[("w","src",False,0)]
    c,req,p,evicted,_=archive_case(monkeypatch,tmp_path)
    req.block_hashes=[]
    with pytest.raises(IndexError):c.prepare(req,p)
    assert not c.claims and not c.protected and not c.saved and len(c.retire)==1

def test_immutable_copy():
    torch=pytest.importorskip("torch")
    cache=torch.arange(128,dtype=torch.uint8).reshape(8,16)
    copier=Copies([cache],128)
    task=("save","ab","ab",1056,[[2,5]],"packed",False,"async",None)
    copy=copier.freeze("a",task)
    ref=cache[[2,5]].clone()
    cache.zero_()
    assert torch.equal(copy[9][0][copy[4][0]],ref)
    assert copier.take().started=={"a"}
    assert copier.acknowledge({"a","b"})=={"b"}
    assert copier.take().completed=={"a"}
    assert Copies([cache],12).freeze("q",task) is None
