import os
import pytest
from types import SimpleNamespace
from eight.admission import classify,group_records
from eight.cache_path import stage,cutover,anchor

def sample(i,t,changed,sec,tpot):
    return dict(session=i,turn=t,is_break=changed,ttft_s=sec,tpot_s=tpot,total_s=sec+tpot*9,
        completion_tokens=10,prompt_tokens=103,gate_wait=sec/2,d_tail=3,d_local=96,d_external=4,path="pd",p_local=96)

def test_arrivals():
    rows=[sample(0,0,False,2,.03),sample(0,1,False,1,.049),sample(1,0,False,1,.05),sample(1,1,True,2.2,.04)]
    assert list(map(classify,rows))==["new","follow","new","rewrite"]
    data=group_records(rows)
    assert data["all"]["ok"]==1 and data["new"]["n"]==2 and data["rewrite"]["n"]==1
    assert data["all"]["prompt"]==412 and data["all"]["p_planned"]==16
    assert data["follow"]["gate_wait"]==.5 and data["follow"]["ttft95"]==1
    assert data["sessions"]["zero"]==1 and data["sessions"]["min_ok"]==0

@pytest.fixture(autouse=True)
def space(monkeypatch):
    monkeypatch.setattr("eight.cache_path.shutil.disk_usage",lambda p:SimpleNamespace(free=1<<37))

def fixture(tmp_path):
    cache=tmp_path.resolve()/"cache"
    base=tmp_path.resolve()/"persist"
    x=cache/"0000001234"/"rank_2_0"/"a"
    x.mkdir(parents=True)
    (x/"file").write_bytes(b"hello")
    (cache/"torch_aot_compile").mkdir()
    return cache,base,x/"file"

@pytest.mark.skipif(os.name!="posix",reason="Linux scratch")
def test_scratch(tmp_path):
    cache,base,f=fixture(tmp_path)
    base.mkdir()
    a=anchor(base,cache,tmp_path.resolve())
    assert a==anchor(base,cache,tmp_path.resolve())
    assert (a/"torch_compile_cache"/"0000001234").samefile(cache/"0000001234")
    (base/"cache.local").write_text(str(cache))
    with pytest.raises(ValueError):anchor(base,cache,tmp_path.resolve())

@pytest.mark.skipif(os.name!="posix",reason="Linux cache")
def test_move(tmp_path):
    cache,base,f=fixture(tmp_path)
    name="0000001234"
    assert stage(name,cache,base,0)["size"]==5
    assert f.read_bytes()==b"hello" and not (cache/name).is_symlink()
    assert cutover(name,cache,base,0)["count"]==1
    assert f.read_bytes()==b"hello" and f.samefile(base/f.relative_to(cache))
    assert cutover(name,cache,base,0)["already"]
    with pytest.raises(FileExistsError):stage(name,cache,base,0)

@pytest.mark.parametrize("changed",["dest","source","name"])
def test_modified(tmp_path,changed):
    cache,base,f=fixture(tmp_path)
    name="0000001234"
    stage(name,cache,base,0)
    if changed=="source":f.write_bytes(b"new version")
    elif changed=="dest":(base/f.relative_to(cache)).write_bytes(b"olleh")
    else:name="../0000001234"
    with pytest.raises(ValueError):cutover(name,cache,base,0)
    assert f.is_file() and not f.parent.parent.is_symlink()

def test_no_space(monkeypatch,tmp_path):
    cache,base,f=fixture(tmp_path)
    monkeypatch.setattr("eight.cache_path.shutil.disk_usage",lambda p:SimpleNamespace(free=1))
    with pytest.raises(OSError,match="disk full"):stage("0000001234",cache,base,0)
    assert f.read_bytes()==b"hello" and not (base/"0000001234").exists()
