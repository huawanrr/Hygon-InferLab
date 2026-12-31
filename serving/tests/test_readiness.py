from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from serving.readiness import attest,verify
from vllm_patches.publication import publish


def test_concurrent_readiness(tmp_path):
    def send(rank):
        def write(kind,**extra):
            publish(tmp_path/f"ready-{rank}-{kind}.json",dict(kind=kind,rank=rank,pid=rank+10,boot="launch",**extra))
        write("peers",rows=40000896,checked=384,imports=3)
        write("mtp",width=2)
        write("store",node=2 if rank<2 else 5,mib=2048,segments=1,async_lane=True,verify=True)
    with ThreadPoolExecutor(max_workers=4) as workers:list(workers.map(send,range(4)))
    assert len(verify(tmp_path,"launch","interactive"))==4
    with pytest.raises(ValueError):verify(tmp_path,"previous","interactive")
    file=tmp_path/"ready-1-mtp.json"
    data=json.loads(file.read_bytes())
    file.write_text(json.dumps(dict(data,pid=121)),encoding="utf8")
    with pytest.raises(ValueError):verify(tmp_path,"launch","interactive")
    file.rename(tmp_path/"hidden")
    with pytest.raises(FileNotFoundError):verify(tmp_path,"launch","interactive")
    assert len(verify(tmp_path,"launch","balanced"))==4


def test_proof_is_single_use(tmp_path,monkeypatch):
    monkeypatch.setenv("BW_ROLE","consumer")
    monkeypatch.setenv("BW_INSTANCE","boot")
    monkeypatch.setenv("BW_BRIDGE",str(tmp_path))
    attest("mtp",3,width=2)
    with pytest.raises(FileExistsError):attest("mtp",3,width=1)
    receipt,=tmp_path.iterdir()
    assert json.loads(receipt.read_bytes())["width"]==2
    monkeypatch.setenv("BW_ROLE","producer")
    with pytest.raises(ValueError):attest("mtp",2,width=2)
