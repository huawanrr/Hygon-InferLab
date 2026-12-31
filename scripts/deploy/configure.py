import json,sys
from pathlib import Path
root=Path(sys.argv[1])
root.mkdir(exist_ok=True)
for port,role in [(8100,"kv_producer"),(8101,"kv_consumer")]:
    data=dict(kv_connector="BWConnector",kv_connector_module_path="vllm_patches.bw_connector",
              kv_role=role,kv_connector_extra_config={"mooncake_protocol":"tcp","num_workers":4})
    (root/f"{port}.json").write_text(json.dumps(data))
if "--check" in sys.argv:
    from vllm.engine.arg_utils import EngineArgs
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    m="/dev/shm/models/qwen4-35b-a3b"
    cfg=EngineArgs(model=m,tokenizer=m+"/tokenizer-compat",tensor_parallel_size=4,
        kv_transfer_config=data,max_model_len=65536,enable_prefix_caching=True,
        compilation_config={"cudagraph_mode":"full_decode_only"}).create_engine_config()
    print("config passed",cfg.kv_transfer_config,KVConnectorFactory.supports_hma_config(cfg.kv_transfer_config))
