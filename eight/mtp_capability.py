from hashlib import sha256
from pathlib import Path
import inspect
import json
import sys
from types import SimpleNamespace as S
import vllm
from vllm.config import VllmConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.v1.spec_decode.dynamic.utils import validate_and_normalize_dynamic_sd_schedule

def run(path):
    method=VllmConfig._maybe_disable_dynamic_sd_for_data_parallel
    filename=Path(inspect.getfile(method))
    digest=sha256(filename.read_bytes()).hexdigest()
    trials=[]
    for size in (1,4):
        requested=[[1,8,1],[9,64,0]]
        spec=S(num_speculative_tokens=1,num_speculative_tokens_per_batch_size=validate_and_normalize_dynamic_sd_schedule(requested))
        spec.uses_dynamic_speculative_decoding=lambda:SpeculativeConfig.uses_dynamic_speculative_decoding(spec)
        cfg=S(speculative_config=spec,parallel_config=S(data_parallel_size=size))
        before=spec.uses_dynamic_speculative_decoding()
        method(cfg)
        trials.append(dict(dp=size,requested=requested,before=before,enabled=spec.uses_dynamic_speculative_decoding(),
            schedule=spec.num_speculative_tokens_per_batch_size,width=spec.num_speculative_tokens))
    result=dict(version=vllm.__version__,sha256=digest,call=method.__qualname__,line=inspect.getsourcelines(method)[1],
        scope="installed configuration method, no forward",trials=trials)
    print(json.dumps(result),flush=True)
    with path.open("x") as f:json.dump(result,f,indent=2)

if __name__=="__main__":run(Path(sys.argv[1]))
