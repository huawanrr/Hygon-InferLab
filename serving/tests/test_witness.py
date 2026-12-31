from collections import namedtuple
from types import SimpleNamespace as NS

from serving.reuse import witnessed_suffix
from vllm_patches.mtp_pages import Coverage


def test_only_imported_pages_with_lookahead():
    page=4
    hashes=[bytes([n]) for n in (1,2,3)]
    tokens=list(range(15))
    params=dict(transfer_id="s",bw_whole=True,bw_join=True,do_remote_prefill=True,bw_size=14,bw_cut=14,bw_prompt=15)
    request=NS(kv_transfer_params=params,prompt_token_ids=tokens,num_tokens=15,num_prompt_tokens=15,num_computed_tokens=0,block_hashes=hashes)
    chain=[NS(block_id=i+1,block_hash=h+(5).to_bytes(4,"big"),block_hash_num_tokens=(i+1)*page,is_null=False,ref_cnt=1) for i,h in enumerate(hashes)]
    rows=([],[],[],[],[],chain)
    group=namedtuple("Group","group_ids use_eagle")
    class Coordinator:
        full_attention_group_id=5
        attention_groups=[group([5],True)]
        def find_longest_cache_hit_per_group(self,hashes,max_size):
            assert not self.attention_groups[0].use_eagle and max_size==13
            return rows,(0,0,0,0,0,12)
    pool=NS(hash_block_size=page,cached_block_hash_to_block=NS(contain=lambda h,i:True))
    m=NS(coordinator=Coordinator(),block_pool=pool,prefix_cache_lookup_enabled=lambda r:True,
         create_kv_cache_blocks=lambda r:NS(blocks=r))
    proof=Coverage(page)
    base=(None,8,0,True)
    def hit():
        return witnessed_suffix(m,request,page,proof,base,trace=lambda *a,**k:None)
    assert hit() is base
    assert proof.record(request,NS(blocks=rows),12)==3
    assert hit()[1:]==(12,0,True) and m.coordinator.attention_groups[0].use_eagle
    tokens[12]+=1
    assert hit() is base
    tokens[12]-=1
    chain[-1].block_hash=bytes(bytearray(chain[-1].block_hash))
    assert hit() is base
    proof.record(request,NS(blocks=rows),12)
    pool.cached_block_hash_to_block.contain=lambda h,i:i!=2
    assert hit() is base
    request.kv_transfer_params["bw_whole"]=False
    assert hit() is base
