import os
from pathlib import Path
import shutil
import subprocess
import pytest

@pytest.mark.skipif(os.name!="posix" or not shutil.which("bash"),reason="Linux long client")
@pytest.mark.parametrize("case",["good","dual","ep8","empty","other","partial","after","health","blocked"])
def test_publish_complete_snapshots(tmp_path,case):
    home=Path(__file__).resolve().parents[1]
    (tmp_path/"eight").symlink_to(home/"eight",target_is_directory=True)
    target=tmp_path/"results/r4/check"
    target.mkdir(parents=True)
    (target.parent/"dry.done").touch()
    variant=case if case in ("ep8","dual") else "first"
    (target/"manifest.json").write_text('{"env":{"BW_HET_PROFILE":"mtp"}}')
    env=dict(os.environ,CASE=case,BW_HET_PROFILE="mtp",PYTHONDONTWRITEBYTECODE="1")
    if variant=="first":env.pop("BW_HET_PROFILE")
    script=r"""
curl() {
 local url=${!#}
 if [[ "$CASE" = ep8 && "$url" == *8101/* ]];then touch stray;fi
 if [[ "$url" == *8101/health && "$CASE" = health ]]; then return 7;fi
 if [[ "$url" != */metrics ]]; then return 0;fi
 if [[ "$url" == *8101/metrics ]];then
  if [[ "$CASE" = empty ]];then return 0;fi
  if [[ "$CASE" = partial || ( "$CASE" = after && -e ran ) ]];then echo incomplete;return 18;fi
  if [[ "$CASE" = other || "$CASE" = dual ]];then echo 'queue_size 1';return 0;fi
 fi
 for metric in num_drafts num_draft_tokens num_accepted_tokens;do echo "vllm:spec_decode_${metric}_total{engine=\"0\"} 1";done
}
python() {
 if [[ "$2" == eight/preflight.py ]];then
  touch checked
  [[ "$3" == --authorize && "$4" == results/r4/check && "$5" == 282 && "$CASE" != blocked ]]
  return
 fi
 if [[ "$2" == eight/replay.py ]];then touch ran;return 0;fi
 if [[ "$1" == eight/audit.py ]];then test -e ran;return;fi
 command python "$@"
}
export -f curl python
bash eight/long.sh check "$1" long_B5
"""
    p=subprocess.run(["bash","-c",script,"_",variant],cwd=tmp_path,capture_output=True,env=env,timeout=30)
    success=case in ("good","dual","ep8")
    assert (tmp_path/"checked").exists()==(variant=="first")
    assert not (tmp_path/"stray").exists()
    assert (p.returncode==0)==success,p.stderr
    assert (tmp_path/"ran").exists()==(success or case=="after")
    assert (target/"long_B5.done").exists()==success
    assert (target/"long_B5.8101.before").exists()==(case in ("good","dual","after"))
    assert (target/"long_B5.8101.after").exists()==(case in ("good","dual"))
