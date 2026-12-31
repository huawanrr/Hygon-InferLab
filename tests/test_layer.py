from eight.layer_check import delta
import pytest

def sample():
    return {"records":[dict(layer=i,name=key,shape=[35,128],dtype="torch.bfloat16",hash=str(i),rows=list(range(35))) for i in range(40) for key in ("attn","mlp")]}

def test_same():
    x=delta(sample(),sample())
    assert x["n"]==80 and x["diverged"]==0 and x["first"] is None

def test_changed():
    a,b=sample(),sample()
    b["records"][21]["hash"]="other"
    b["records"][21]["rows"][23]=888
    b["records"][22]["hash"]="other"
    b["records"][22]["rows"][23]=777
    x=delta(a,b)
    assert x["diverged"]==2 and x["first"]==dict(layer=10,name="mlp",rows=[23])

def test_shape():
    a,b=sample(),sample()
    b["records"][5]["name"]="other"
    with pytest.raises(ValueError):delta(a,b)
    b["records"].pop()
    with pytest.raises(ValueError):delta(a,b)
