from types import SimpleNamespace as Obj
import pytest

from serving.reuse import eligible,lookup,verify_dest

PAGE=1056
CHAIN=5
LAYOUT=CHAIN,(0,1,2,3),(4,)


def prepare(whole=3175,hit=2,common=0,diverged=True):
    p=dict(bw_join=True,bw_whole=True,transfer_id="t",bw_size=whole,bw_cut=whole,bw_prompt=whole+1,do_remote_prefill=True)
    req=Obj(kv_transfer_params=p,num_tokens=whole+1,num_prompt_tokens=whole+1,num_computed_tokens=0,
        block_hashes=[bytes([i])*16 for i in range(whole//PAGE)])
    blocks=[Obj(is_null=False,block_id=500+i,block_hash=h+CHAIN.to_bytes(4,"big"),block_hash_num_tokens=(i+1)*PAGE)
            for i,h in enumerate(req.block_hashes[:hit])]
    live={(b.block_hash,b.block_id) for b in blocks}
    def chain(count):return Obj(blocks=[[],[],[],[],[],blocks[:count]])
    def trim(row,n):
        assert row.blocks[-1]==blocks and n%PAGE==0
        return chain(n//PAGE)
    pool=Obj(hash_block_size=PAGE,cached_block_hash_to_block=Obj(contain=lambda h,i:(h,i) in live))
    manager=Obj(block_pool=pool,coordinator=Obj(full_attention_group_id=CHAIN),empty_kv_cache_blocks=chain(0),
        get_computed_blocks_for_connector=lambda r:(chain(hit),hit*PAGE,0,diverged),
        get_computed_blocks=lambda r:(chain(common),common*PAGE,0),truncate_computed_blocks=trim)
    return manager,req,blocks,live


@pytest.mark.parametrize("data",[
    dict(bw_join=False),dict(bw_skip=True),dict(do_remote_prefill=False),dict(do_remote_decode=True),
    dict(bw_probe=True),dict(transfer_id=""),dict(bw_size=3),dict(bw_cut=4),dict(bw_prompt=1)])
def test_only_confirmed_offer(data):
    _,req,*_=prepare()
    assert eligible(req,PAGE)
    req.kv_transfer_params.update(data)
    assert not eligible(req,PAGE)


def test_skip_native_short_or_rescheduled():
    for n in (1,15,PAGE):
        assert not eligible(prepare(n,0)[1],PAGE)
    _,req,*_=prepare()
    req.num_computed_tokens=1
    assert not eligible(req,PAGE)
    req.num_computed_tokens=0
    req.num_tokens+=3
    assert not eligible(req,PAGE)
    req.kv_transfer_params=None
    assert not eligible(req,PAGE)


@pytest.mark.parametrize("n,hit,common,split,keep,flag",[
    (3175,2,0,True,2,True),(3175,0,0,False,0,False),
    (3168,3,0,True,2,True),(3168,3,2,True,2,False),
    (3168,3,3,False,3,False),(3167,2,0,True,2,True),(3169,3,0,True,3,True)])
def test_native_page_selection(n,hit,common,split,keep,flag):
    m,r,original,_=prepare(n,hit,common,split)
    events=[]
    result=lookup(m,r,PAGE,CHAIN,lambda k,t,**e:events.append(e))
    assert result[1:]==(keep*PAGE,0,flag)
    assert result[0].blocks[-1]==original[:keep] and len(original)==hit
    assert events[0]["local"]+events[0]["external"]==n
    if flag:assert events[0]["external"]>0


@pytest.mark.parametrize("bad",["eviction","changed","short","null","partial","missing","id"])
def test_invalid_local_falls_back_to_whole_transfer(bad):
    m,r,blocks,live=prepare()
    if bad=="eviction":live.clear()
    if bad=="changed":r.block_hashes[1]=b"X"
    if bad=="short":r.block_hashes=[]
    if bad=="null":blocks[1].is_null=True
    if bad=="partial":blocks[0].block_hash_num_tokens=PAGE-1
    if bad=="missing":blocks.pop()
    if bad=="id":blocks[0].block_id=1234
    assert lookup(m,r,PAGE,CHAIN)==(m.empty_kv_cache_blocks,0,0,False)


def test_layout_guard_and_suffix():
    m,r,*_=prepare()
    with pytest.raises(ValueError):lookup(m,r,PAGE,4)
    m.block_pool.hash_block_size=528
    with pytest.raises(ValueError):lookup(m,r,PAGE,CHAIN)
    p=dict(r.kv_transfer_params,bw_actual_local=2112)
    valid=[[32],[41],[5],[24],[29],[49,50]]
    verify_dest(p,valid,1063,PAGE,LAYOUT)
    for i in range(len(valid)):
        bad=valid.copy()
        bad[i]=bad[i][:-1]
        with pytest.raises(ValueError):verify_dest(p,bad,1063,PAGE,LAYOUT)
    for bad in ([41],[0],[-1]):
        with pytest.raises(ValueError):verify_dest(p,[bad,*valid[1:]],1063,PAGE,LAYOUT)
    with pytest.raises(ValueError):verify_dest(p,valid,1062,PAGE,LAYOUT)

