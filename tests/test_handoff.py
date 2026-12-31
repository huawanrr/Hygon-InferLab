from types import SimpleNamespace
import pytest
from vllm_patches.handoff import target,truncate,eligible,track_batches
import asyncio

def test_tail():
    for n in (1,2,527,528,529,530,1056,1057,10368,65536):
        t=target(n,528)
        assert t==1 if n==1 else 0<t<n and n-t<=528
        if n>528:assert not t%528

def test_trim():
    r=SimpleNamespace(prompt_token_ids=list(range(999)),_all_token_ids=list(range(999)),num_prompt_tokens=999,max_tokens=8,kv_transfer_params={})
    truncate(r,528)
    assert r.prompt_token_ids==r._all_token_ids==list(range(528))
    assert r.max_tokens==1 and r.num_prompt_tokens==528
    with pytest.raises(ValueError):truncate(r,528)

def test_resident():
    assert eligible(5280,5900)
    assert not eligible(0,12)
    assert not eligible(1056,1600)
    assert not eligible(12000,13025)
    assert not eligible(9000,9000)

def test_tracking():
    async def build(*a):return [1,2],[3,4],[6,8],["b"],None
    w=SimpleNamespace(_build_transfer_params=build)
    track_batches(w)
    s,*rest=asyncio.run(w._build_transfer_params([(i,SimpleNamespace(transfer_id=i)) for i in "abc"],None,None,None))
    assert s.ids==["a","c"] and s==[1,2] and rest==[[3,4],[6,8],["b"],None]
