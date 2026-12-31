from vllm_patches.local_ipc import packet,validate_extent
import pytest

def test_ranges():
    validate_extent(3,5,3,5)
    for a,n in [(2,5),(3,6),(3,0),(9,-1)]:
        with pytest.raises(ValueError):
            validate_extent(a,n,3,5)

def test_merge():
    assert packet([(1,2,3),(4,5,4),(8,10,1),(11,11,5)])==[(1,2,7),(8,10,1),(11,11,5)]
    assert packet([])==[]
