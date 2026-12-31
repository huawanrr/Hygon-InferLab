import pytest
from vllm_patches.expert_map import summarize

def test_physical_permutation():
    original=list(range(256))
    rotate=original[64:]+original[:64]
    within=original[:64][::-1]+original[64:]
    a=summarize([original,within,rotate])
    assert a["layers"]==3 and a["relocated"]==256 and a["changed"]==320 and a["redistributed"]==1
    assert a["sha"]!=summarize([within,original,rotate])["sha"]
    with pytest.raises(ValueError):summarize([original[:-1]+[0]])

def test_duplicate_tail():
    a=list(range(256))+[0,1,2,3]
    b=[*reversed(a[:65]),*a[65:]]
    c=[*a[:-1],7]
    d=a.copy()
    d[64],d[259]=d[259],d[64]
    assert summarize([a])["changed"]==0
    assert summarize([a,b])["relocated"]==0
    assert summarize([c])["relocated"]==1
    assert summarize([d])["relocated"]==2
    assert summarize([a,b,c,d])["redistributed"]==2
