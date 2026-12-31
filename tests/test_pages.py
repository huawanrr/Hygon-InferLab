import pytest
from types import SimpleNamespace as S
from vllm_patches.pages import validate_layout,install
from vllm_patches.keep import joint

def group(n,k,start=0,bs=128):
    return S(layer_names=[str(i)+k for i in range(start,start+n)],kv_cache_spec=S(block_size=bs))

def test_page_groups():
    g=[group(2,".linear_attn",2*i) for i in range(15)]
    g.append(group(1,".ple"))
    chain=group(10,".self_attn.attn")
    chain.layer_names.extend(group(10,".indexer.compressed_key_cache").layer_names)
    g.extend([chain,group(10,".indexer.raw_key_cache",bs=4)])
    assert validate_layout(S(kv_cache_groups=g),128)==(16,tuple(range(16)))
    g[3].layer_names[0]=g[2].layer_names[1]
    with pytest.raises(ValueError):validate_layout(S(kv_cache_groups=g),128)
    with pytest.raises(ValueError):validate_layout(S(kv_cache_groups=g),256)

def test_adjust(monkeypatch):
    class Context:
        @classmethod
        def _align_hybrid_block_size(cls,cfg,backend):
            c=cfg.cache_config
            c.block_size=c.mamba_block_size=528
            c.mamba_page_size_padded=540672
    monkeypatch.setenv("BW_PAGE","128")
    install(S(Platform=Context))
    c=S(block_size=16,cache_dtype="auto",mamba_cache_mode="align",kv_cache_layout="BLNHC")
    cfg=S(cache_config=c,parallel_config=S(tensor_parallel_size=4),model_config=S(architecture="Qwen4ExpForConditionalGeneration",dtype="torch.bfloat16"))
    for i in range(2):
        Context._align_hybrid_block_size(cfg,None)
        assert c.block_size==c.mamba_block_size==128 and c.mamba_page_size_padded==540672
    c.kv_cache_layout="NHD"
    with pytest.raises(ValueError):Context._align_hybrid_block_size(cfg,None)

def test_sparse_slots():
    h=[bytes([i])*32 for i in range(1,5)]
    def lookup(key,groups):
        t=key[0]
        if t>2 and 3 in groups:return None
        return [S(is_null=False,block_hash_num_tokens=t*128,block_hash=key+g.to_bytes(4,"big"),block_id=g+t*100) for g in groups]
    pool=S(hash_block_size=128,cached_block_hash_to_block=S(contain=lambda x,y:True),get_cached_block=lookup)
    req=S(num_computed_tokens=512,num_prompt_tokens=512,block_hashes=h)
    end,slots=joint(pool,req,128,(1,(0,3,4)))
    assert end==256 and [s[0] for s in slots]==[101,201,200,203,204]

def test_extra_draft_group():
    g=[group(10,".linear_attn",10*i) for i in range(3)]
    g.append(group(1,".ple"))
    chain=group(11,".self_attn.attn")
    chain.layer_names.extend(group(11,".indexer.compressed_key_cache").layer_names)
    g.extend([group(11,".indexer.raw_key_cache",bs=8),chain])
    assert validate_layout(S(kv_cache_groups=g),128)==(5,(0,1,2,3))
    g[4].kv_cache_spec.block_size=4
    with pytest.raises(ValueError):validate_layout(S(kv_cache_groups=g),128)
