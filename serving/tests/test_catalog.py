from serving.archive import AgentCatalog
from vllm_patches.tier import marker


def test_retirement_excludes_reader_and_pending(tmp_path,monkeypatch):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    clock=[0]
    c=AgentCatalog(None,1056,0,False,100,clock=lambda:clock[0],ttl=30)
    def store(i,size):
        marker(i,0).write_text(str(size))
        c.commit(i,(i,1056,"hash",()),"save")
    store("a",40)
    store("b",30)
    c.protected.add("a")
    store("c",30)
    assert list(c.saved)==["a","c"] and c.retire==[("c","b",True,0)]
    c.latest["c"]="pending"
    clock[0]=45
    c.sweep("next")
    assert set(c.charges)=={"a","c"}
    c.protected.remove("a")
    c.latest.clear()
    c.sweep("after")
    assert not c.charges and not c.saved and not c.stored
    assert [r[1] for r in c.retire]==["b","a","c"]
    c.sweep("after")
    assert len(c.retire)==3


def test_supersede_and_reset(tmp_path,monkeypatch):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    c=AgentCatalog(None,1056,1,True,100)
    for i in ["first","second"]:
        marker(i,1).write_text("42")
        c.commit("same",(i,1056,"hash",()),"save")
    assert c.saved["same"][0]=="second" and list(c.charges)==["second"]
    assert c.retire==[("second","first",True,0)]
    assert c.cancel("same","second","cancel")
    assert not c.charges and c.retire[-1]==("cancel","second",True,0)
