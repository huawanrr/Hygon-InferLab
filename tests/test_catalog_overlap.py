from types import SimpleNamespace as S
import pytest
from vllm_patches.tier import Catalog,marker

@pytest.mark.parametrize("cancel",[False,True])
def test_overlap(tmp_path,monkeypatch,cancel):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    u=Catalog(None,1056,[2],transactional=True)
    for tid in ("a","b"):
        r=S(request_id=tid,prompt_token_ids=[3]*1057)
        p=dict(transfer_id=tid,bw_tier="save",bw_sid="same")
        u.allocate(r,p,[],1056)
        (tmp_path/("pkeep-"+tid)).write_text("ok")
        marker(tid,2).write_text("32")
    if cancel:u.finish_request("b",p)
    assert len(u.in_progress)==2 and not u.retire
    u.settle("a")
    u.settle("b")
    kept,gone=("a","b") if cancel else ("b","a")
    assert u.saved["same"][0]==kept and u.stored=={kept}
    assert u.retire==[(gone,gone,True,0)] and not (tmp_path/("pkeep-"+gone)).exists()
    assert not u.latest and not u.in_progress and not u.aborted

@pytest.mark.parametrize("corrupt",["","broken","-42","0"])
def test_corrupt_marker_preserves_good_generation(tmp_path,monkeypatch,corrupt):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    u=Catalog(None,1056,[2],transactional=True)
    for generation,data in (("good","33"),("bad",corrupt)):
        r=S(request_id=generation,prompt_token_ids=[2]*1057)
        p=dict(transfer_id=generation,bw_tier="save",bw_sid="same")
        u.allocate(r,p,[],1056)
        marker(generation,2).write_text(data)
        u.settle(generation)
    assert u.retire==[("bad","bad",True,0)] and u.saved["same"][0]=="good" and u.stored=={"good"}

def test_half_saved(tmp_path,monkeypatch):
    monkeypatch.setenv("BW_FEEDBACK",str(tmp_path))
    u=Catalog(None,1056,[1,2],transactional=True)
    request=S(request_id="r",prompt_token_ids=[1]*1057)
    p=dict(transfer_id="a",bw_sid="s",bw_tier="save")
    u.allocate(request,p,[],1056)
    marker("a",1).write_text("33")
    u.settle("r")
    assert not u.saved and u.retire==[("a","a",True,0)]
    (tmp_path/"pkeep-a").write_text("ok")
    u.finish_request("r",p)
    assert not (tmp_path/"pkeep-a").exists()
