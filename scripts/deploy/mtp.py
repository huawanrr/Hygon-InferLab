import json
import sys
from pathlib import Path
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

root=Path(sys.argv[1])
root.mkdir(exist_ok=True)
m="/dev/shm/models/qwen4-35b-a3b"
spec=dict(method="mtp",num_speculative_tokens=1,num_speculative_tokens_per_batch_size=[[1,8,1],[9,64,0]])
for port in (8100,8101):
    opts=dict(enable_expert_parallel=True,enable_eplb=True)
    args=["--enable-expert-parallel","--enable-eplb"]
    if port==8101:
        opts["speculative_config"]=dict(spec)
        args+=["--speculative-config",json.dumps(spec)]
    cfg=EngineArgs(model=m,tokenizer=m+"/tokenizer-compat",tensor_parallel_size=4,
        max_model_len=65536,max_num_seqs=64,enable_prefix_caching=True,
        compilation_config={"cudagraph_mode":"full_decode_only"},**opts).create_engine_config()
    print("configured",port,cfg.parallel_config.enable_eplb,cfg.num_speculative_tokens,flush=True)
    (root/f"{port}.args").write_text("\n".join(args)+"\n")
