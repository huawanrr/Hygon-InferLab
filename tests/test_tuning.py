from eight.moe_profiles import pick,table
import pytest

def sample(kind,ratio):
    def obs(ms,b):
        return dict(cfg=dict(b=b),n=2048,different=0,maximum=0,stable=True,ms=[ms]*7,median=ms)
    return dict(role="tp",m=1,local_experts=256,width=128,experts=256,inputs=2048,topk=8,invocation="graph",file="test",
                kind=kind,variants=dict(default=obs(5.,1),alt=obs(5./ratio,2)))

def test_select():
    a,b=sample("uniform",1.12),sample("skew",1.35)
    assert pick((a,b))["choice"]=="alt"
    for k,v in [("different",1),("stable",False),("maximum",.0001)]:
        b=sample("skew",1.35)
        b["variants"]["alt"][k]=v
        assert pick((a,b))["choice"]=="default"
    assert pick((a,sample("skew",1.05)))["choice"]=="default"
    with pytest.raises(ValueError):pick((a,a))

def test_bins():
    r=pick((sample("uniform",1.23),sample("skew",1.25)))
    with pytest.raises(ValueError):table([r])
    cases=[dict(r,m=i) for i in (4,64,80,120,490,2112)]
    out=table(cases)
    assert out[1]==out[32]==out[16384]==r["default"]
    assert out[80]==out[64]==out[2112]==r["config"]
    with pytest.raises(ValueError):table(cases+cases)
