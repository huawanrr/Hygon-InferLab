import pytest
from vllm_patches.qsa_window import choose_columns

@pytest.mark.parametrize("page",[528,128,64,1056])
def test_upper_bound(page):
    cap=((65536+page-1)//page)*(page//4)
    for n in range(1,65537):
        w=choose_columns(n,4,512,cap)
        if n<2052:assert w==0
        else:assert n//4<=w<=cap

def test_fallback():
    for n,c,k in [(None,4,512),(0,4,512),(1500,1,2048),(4000,4,123)]:
        assert choose_columns(n,c,k,16500)==16500
