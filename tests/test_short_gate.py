import pytest
from eight.short_gate import meets,graph_counts

def test_graph_per_transfer():
    x={"graph":True}
    rows={"a":{"first_graph":[x]},"b":{"first_graph":[]}}
    assert graph_counts(rows,["a","b"],True)==(1,1)
    with pytest.raises(ValueError):graph_counts(rows,["a","b"],False)
    with pytest.raises(ValueError):graph_counts(rows,["a","a"],True)
    rows["a"]["first_graph"]=[x,x]
    with pytest.raises(ValueError):graph_counts(rows,["a","b"],True)
    rows["a"]["first_graph"]=[dict(graph=False)]
    with pytest.raises(ValueError):graph_counts(rows,["a","b"],True)
    rows["a"]["first_graph"]=[]
    assert graph_counts(rows,["a","b"],False)==(0,0)

def test_token_range():
    from eight.decode_probe import valid_tokens
    assert valid_tokens([0,248319],2)
    for bad in (-1,True,248320,206158430208):
        assert not valid_tokens([0,bad],2)

@pytest.mark.parametrize("k,bad",[("n",255),("c",16),("span",60),("follow95",1.5),("tpot99",45),("tpot99",float("nan"))])
def test_paired_gate(k,bad):
    p={c:dict(c=c,n=c*8,span=0,follow95=1.49,tpot99=44.98) for c in (16,32)}
    assert meets(p) and not meets({16:p[16]})
    p[32][k]=bad
    assert not meets(p)

def test_complete_and_native_modes(capsys):
    from eight.short_gate import handoff_counts
    first=dict(first_graph=[dict(graph=True)],draft_join=[],draft_import=[])
    groups={"a":first,"b":dict(first,first_graph=[])}
    with pytest.raises(ValueError):handoff_counts(groups,["a","b"],True,False)
    a=dict(first_graph=[],draft_join=[dict(graph=True)],draft_import=[{}])
    groups={"a":a,"b":dict(a,draft_join=[])}
    with pytest.raises(ValueError,match="missing or repeated"):handoff_counts(groups,["a","b"],False,True)
    groups["b"]["draft_join"]=[dict(graph=False)]
    with pytest.raises(ValueError,match="incomplete native"):handoff_counts(groups,["a","b"],False,True)
    groups["b"]["draft_join"]=[dict(graph=True)]
    assert handoff_counts(groups,["a","b"],False,True)==(2,2)
    groups["b"]["draft_import"]=[]
    with pytest.raises(ValueError):handoff_counts(groups,["a","b"],False,True)
    with pytest.raises(ValueError):handoff_counts(groups,["a","b"],True,True)
