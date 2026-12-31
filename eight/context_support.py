import json
import hashlib
import sys
import inspect
from pathlib import Path
from types import SimpleNamespace as S
import torch
import vllm
from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock,Qwen4ExpQSAAttention

def guard(name,layer,kwargs,message):
    path=Path(inspect.getfile(layer))
    try:layer(**kwargs)
    except NotImplementedError as exc:
        if message not in str(exc):raise
        frame=exc.__traceback__
        while frame.tb_next:frame=frame.tb_next
        key=frame.tb_lineno
        return dict(name=name,module=layer.__module__,layer=layer.__name__,line=key,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),result=type(exc).__name__,message=str(exc))
    raise RuntimeError("unanticipated capability "+name)

def main(out):
    probes=[]
    for p,d in ((4,1),(1,4)):
        cfg=S(model_config=S(dtype=torch.bfloat16),cache_config=S(cache_dtype="auto"),
            parallel_config=S(prefill_context_parallel_size=p,decode_context_parallel_size=d))
        probes.append(guard("PCP4" if p==4 else "DCP4",Qwen4ExpQSAAttention,
            dict(vllm_config=cfg,config=S(),layer_id=3),"context parallelism"))
    probes.append(guard("SP MoE",Qwen4ExpSparseMoeBlock,
        dict(vllm_config=S(parallel_config=S(use_sequence_parallel_moe=True))),"sequence-parallel MoE"))
    report=dict(version=vllm.__version__,torch=torch.__version__,kind="constructor guards only",results=probes)
    print(json.dumps(report))
    with out.open("x") as f:json.dump(report,f,indent=2)

if __name__=="__main__":main(Path(sys.argv[1]))
