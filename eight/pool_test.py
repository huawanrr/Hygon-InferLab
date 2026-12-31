from types import SimpleNamespace
import random
import json
from collections import Counter
from vllm.v1.core.block_pool import BlockPool
from vllm_patches.keep import ActiveSet,joint

def run():
    pool=BlockPool(121,True,528)
    active=ActiveSet(pool,528,"T",ttl=120,cap=.5)
    keys=[]
    groups=[5,0,1,2,3]
    frozen=[]
    for i in range(24):
        h=(i+1).to_bytes(32,"big")
        request=SimpleNamespace(num_computed_tokens=528,num_prompt_tokens=548,block_hashes=[h])
        params=dict(bw_sid=str(i//2 if i>0 else 90),transfer_id=str(i))
        blocks=pool.get_new_blocks(5)
        for group,b in zip(groups,blocks):pool._insert_block_hash(h+group.to_bytes(4,"big"),b,528)
        assert joint(pool,request,528)[0]==528
        active.observe(request,params)
        pool.free_blocks(blocks)
        keys.append((request,params,blocks))
    assert pool.get_num_free_blocks()==120
    active.release("0")
    req,params,blocks=keys[0]
    active.observe(req,params)
    active.status(req,params,528)
    assert joint(pool,req,528)[0]==528
    placed=pool.get_new_blocks(3)
    assert all(b not in blocks for b in placed) and active.stats["protected"]==3 and active.stats["reclaimed"]==3
    pool.free_blocks(placed)
    hold=pool.get_cached_block(req.block_hashes[0],[0])
    pool.touch(hold)
    frozen=hold[0].block_hash
    rng=random.Random(167)
    held=[]
    for _ in range(3000):
        if held and (rng.random()<.45 or pool.get_num_free_blocks()<9):pool.free_blocks(held.pop(rng.randrange(len(held))))
        else:held.append(pool.get_new_blocks(rng.randrange(1,10)))
        assert hold[0].ref_cnt==1 and hold[0].block_hash==frozen
        ids=[x.block_id for bs in held for x in bs]
        assert len(set(ids))==len(ids) and len(ids)+pool.get_num_free_blocks()==119
    for group in held:pool.free_blocks(group)
    pool.free_blocks(hold)
    assert pool.get_num_free_blocks()==120
    all_blocks=pool.get_new_blocks(120)
    assert len(set(b.block_id for b in all_blocks))==120
    assert pool.get_num_free_blocks()==0 and not joint(pool,req,528)[0]
    pool.free_blocks(all_blocks)
    active.expire(float("inf"))
    assert not active.live and not active.sessions
    print(json.dumps(dict(steps=3000,free=pool.get_num_free_blocks(),stats=dict(active.stats))))

if __name__=="__main__":run()
