import os
import sys
import shutil
import subprocess
from pathlib import Path
import pytest
src=Path(__file__).resolve().parents[1]/"eight"
sys.path.insert(0,str(src))
from verify_history import mode
from live_probe import setup

def test_replay_exclusive(tmp_path):
    p=tmp_path/"long_live.jsonl"
    with pytest.raises(ValueError):mode(p)
    Path(str(p)+".generated").touch()
    with pytest.raises(ValueError):mode(p,"live")
    assert mode(p,"fixed")=="fixed"
    Path(str(p)+".replies").touch()
    with pytest.raises(ValueError):mode(p,"live")
    with pytest.raises(ValueError):mode(p,"fixed")
    q=tmp_path/"other.jsonl"
    Path(str(q)+".replies").touch()
    assert mode(q,"live")=="live"
    assert setup("B1")!=setup("B5")

@pytest.mark.skipif(os.name!="posix" or shutil.which("bash") is None,reason="Linux client")
def test_live_clean_headers(tmp_path):
    d=tmp_path/"results/r4/d"
    d.mkdir(parents=True)
    (d/"ready").touch()
    (d/"smoke_live.audit.json").write_text("{}")
    (tmp_path/"eight").mkdir()
    (tmp_path/"eight/long.sh").write_text('test -z "${BENCH_JOIN+x}${BENCH_CHUNK+x}${BW_POLICY+x}" && test "$LIVE" = 1 && echo checked > ran || exit 8')
    env=dict(os.environ,BENCH_JOIN="1",BENCH_CHUNK="123",BW_POLICY="junk")
    def run():
        return subprocess.run(["bash","-c",'python(){ return 0; };export -f python; bash "$1" d dual',"_",str(src/"live.sh")],
            cwd=tmp_path,env=env,capture_output=True)
    r=run()
    assert r.returncode==0 and (tmp_path/"ran").read_text().strip()=="checked",r.stderr
    (d/"long_live.done").touch()
    (d/"long_live.jsonl.generated").touch()
    assert run().returncode!=0
