import pytest
from vllm_patches.qsa_tile import selected

def launch_settings():
    return dict(NUM_SPLITS=1,TOPK=2051,HEAD_DIM=256,BLOCK_M=4,GROUP_SIZE=4,BLOCK_N=64,NUM_TILES=33,num_warps=2)

def test_tile_geometry():
    before=launch_settings()
    for group in (4,):
        args=dict(before,GROUP_SIZE=group,BLOCK_M=group)
        after=selected(16,4,args)
        assert args["BLOCK_M"]==group and args["num_warps"]==2
        assert after==dict(args,BLOCK_M=16,num_warps=4)
        assert selected(0,8,args)==dict(args,num_warps=8)
    tp1=dict(before,GROUP_SIZE=8,BLOCK_M=8)
    assert selected(0,4,tp1) is tp1
    with pytest.raises(ValueError):selected(8,2,before)
    with pytest.raises(ValueError):selected(0,5,before)

def test_small_or_changed_layout_untouched():
    for k,n in [("HEAD_DIM",128),("TOPK",1024),("NUM_SPLITS",4),("BLOCK_M",16),("GROUP_SIZE",8),
            ("BLOCK_N",16),("NUM_TILES",12),("num_warps",4)]:
        old=dict(launch_settings(),**{k:n})
        assert selected(16,4,old) is old
