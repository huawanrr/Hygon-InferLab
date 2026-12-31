from types import SimpleNamespace as Obj
import pytest
from vllm_patches.replicas import expand,confirm,inject

def layer(n=260):
    return Obj(moe_config=Obj(num_logical_experts=256,num_experts=n,ep_size=4,num_local_experts=n//4),
        expert_map_manager=Obj(num_fused_shared_experts=0),layer_name="m",
        _map_global_expert_id_to_local_expert_id=lambda i:i-195 if 195<=i<260 else -1)

def layout(n,r):
    return list(range(n))+list(range(r))

@pytest.mark.parametrize("shard",["w1","w2","w3"])
def test_full_physical_coverage(shard):
    weights=tuple(object() for _ in range(256))
    assert expand(layer(256),weights,layout,shard) is weights
    loaded=expand(layer(),weights,layout,shard)
    assert len(loaded)==260 and loaded[:256]==weights and loaded[256:]==weights[:4]
    assert expand(layer(),weights,lambda n,r:list(range(n))+[13,1,19,6],shard)[256] is weights[13]
    for rank in range(4):
        local=loaded[65*rank:65*(rank+1)]
        assert len(local)==65 and all(v is weights[(rank*65+i)%256] for i,v in enumerate(local))
    confirm(layer(),259,shard,True)
    with pytest.raises(ValueError):confirm(layer(),259,shard,False)

def test_closed_for_unknown_mapping():
    for n,rows,m in ((264,256,layout),(260,260,layout),(260,256,lambda n,r:list(range(n+r)))):
        with pytest.raises(ValueError):expand(layer(n),tuple(range(rows)),m,"w1")
    with pytest.raises(ImportError):inject("unknown")
