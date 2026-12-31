import pytest
from vllm_patches.packet_store import pin_node
from vllm_patches.numa_store import bind_file

@pytest.mark.parametrize("prefix",["","bind:"])
def test_placement(monkeypatch,prefix):
    monkeypatch.setenv("BW_NUMA",prefix+"2,2,5,5")
    assert [pin_node(i) for i in range(4)]==[2,2,5,5]

def test_wrong_segment(tmp_path):
    p=tmp_path/"candidate"
    with p.open("x+b") as file:
        file.truncate(4096)
        for node,size in ((64,4096),(-1,4096),(2,8192),(0,4000)):
            with pytest.raises(ValueError):bind_file(file.fileno(),size,node)
