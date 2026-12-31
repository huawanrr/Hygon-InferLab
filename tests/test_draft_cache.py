from types import SimpleNamespace as S
import pytest
from vllm_patches.draft_cache import project

def test_kv_updates_without_sampling():
    torch=pytest.importorskip("torch")
    idx=[]
    main=[]
    class Index:
        raw_key_cache=S(prefix="raw")
        skip_topk=False
        def __call__(self,x,pos,topk):
            assert self.skip_topk
            idx.append((x.clone(),pos.clone(),len(topk)))
    class Impl:
        def do_kv_cache_update(self,layer,k,v,cache,slots):
            main.append((k.clone(),v.clone(),slots.clone()))
    identity=lambda x:x
    attn=S(layer_name="main",impl=Impl(),indexer=Index(),kv_cache=torch.ones(1),num_kv_heads=1,head_dim=3,
        topk_indices_buffer=torch.zeros(12,3),qkv_proj=lambda x:(2*x,None),
        _project_qkv_gate=lambda x,p:(None,x+p[:,None],x*3,None))
    layer=S(self_attn=attn,ple=None,layer_type="full_attention",attn_hyper_connection=S(mix=lambda x:(None,x[:,:3]+x[:,3:],None)))
    model=S(num_mtp_layers=1,layers=[layer],hc_count=2,hidden_size=3,fc_embedding=lambda e:e*3,pre_fc_norm_embedding=identity,
        embed_input_ids=lambda ids:ids[:,None].expand(-1,3),fc_hidden=lambda t:t+1,pre_fc_norm_hidden=identity)
    tokens=torch.arange(4)
    positions=tokens+14
    states=torch.arange(24).reshape(4,6)
    slots=torch.tensor([45,47,62,-1])
    meta=dict(main=S(num_actual_tokens=3,slot_mapping=slots),raw=S(num_actual_tokens=3))
    assert project(model,tokens,positions,states,meta)==3
    x=(states.view(4,2,3)+1+tokens[:,None,None]*3).sum(1)[:3]
    assert len(idx)==len(main)==1 and idx[0][2]==3 and torch.equal(idx[0][0],x)
    assert not attn.indexer.skip_topk
    assert torch.equal(main[0][0][:,0],2*x+positions[:3,None])
    assert torch.equal(main[0][1][:,0],x*6) and torch.equal(main[0][2],slots[:3])
    meta["raw"].num_actual_tokens=2
    with pytest.raises(ValueError):project(model,tokens,positions,states,meta)
    assert len(idx)==len(main)==1

@pytest.mark.parametrize("n",[1,2])
def test_position_extent(n):
    torch=pytest.importorskip("torch")
    from vllm_patches.draft_cache import position_prefix
    for x in (torch.arange(16),torch.arange(48).reshape(3,16)):
        out=position_prefix(x,n)
        assert out.shape==(*x.shape[:-1],n) and torch.equal(out,x[..., :n])
        with pytest.raises(ValueError):position_prefix(x,17)
