import json
from pathlib import Path
import os
import sys
import vllm
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum as M

def main(output):
    if os.environ.get("VLLM_BATCH_INVARIANT")!="1":raise ValueError("run in an isolated process with VLLM_BATCH_INVARIANT=1")
    if output.exists():raise FileExistsError(output)
    reports={}
    for name in ("SHORT_CONV","GDN_ATTN"):
        kind=getattr(M,name)
        backend=kind.get_class()
        matches=backend.supports_batch_invariance()
        row=dict(supports=matches,backend=backend.get_name())
        try:
            assert get_mamba_attn_backend(kind)==backend
            row["selected"]=True
        except RuntimeError as exc:
            row.update(selected=False,message=str(exc))
        if matches!=row["selected"]:raise ValueError(row)
        reports[name]=row
    output.write_text(json.dumps(dict(vllm=vllm.__version__,checks=reports),indent=2))
    print("verified",reports)

if __name__=="__main__":main(Path(sys.argv[1]))
