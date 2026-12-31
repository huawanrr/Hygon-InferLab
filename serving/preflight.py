import importlib.metadata
import json
import os
from pathlib import Path
import sys

from .engine import ROOT,command,PORTS

def validate():
    from vllm.entrypoints.launchers.cli_args import make_arg_parser,validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm.tool_parsers import ToolParserManager
    from vllm.reasoning import ReasoningParserManager
    from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from .adapters import PeerEmbedding,JoinRunner
    from .connector import AgentConnector
    from .scheduler import AgentScheduler
    if not issubclass(PLEVocabParallelEmbedding,PeerEmbedding) or not issubclass(GPUModelRunner,JoinRunner):
        raise RuntimeError("Missing decoder branch")
    if (ROOT/"vllm_patches").as_posix() in sys.path or any(k.endswith(".sitecustomize") and k.startswith("vllm_patches") for k in sys.modules):
        raise RuntimeError("Experiment hooks are not allowed")
    if Path(sys.modules.get("sitecustomize",os).__file__).resolve()==ROOT/"vllm_patches/sitecustomize.py":
        raise RuntimeError("Unwanted startup override")
    profile=os.environ.get("BW_AGENT_PROFILE","core")
    if profile=="interactive":
        from .adapters import MTPRunner
        if not issubclass(GPUModelRunner,MTPRunner):raise RuntimeError("Missing MTP branch")
    if profile!="core":
        from .stack_connector import StackConnector
        from .stack_scheduler import StackDecodeScheduler,StackPrefillScheduler
        from mooncake.store import MooncakeDistributedStore
        import blake3
        from .branch import compatible,installed,SCHED
        compatible((installed()/SCHED).read_text(),{"Scheduler":{
            "_build_kv_connector_meta":"connector scheduler_output","_free_blocks":"request",
            "_handle_invalid_blocks":"invalid_block_ids num_scheduled_tokens","_update_waiting_for_remote_kv":"request"}})
    cli_env_setup()
    parser=make_arg_parser(FlexibleArgumentParser())
    data={}
    for port in PORTS:
        args=parser.parse_args(command(port,profile=profile)[4:])
        validate_parsed_serve_args(args)
        if args.enable_log_requests:raise ValueError("Turn off request logging")
        data[port]=args.kv_transfer_config.kv_role
        if port==8101:
            data["tool"]=ToolParserManager.get_tool_parser(args.tool_call_parser).__name__
            data["reasoning"]=ReasoningParserManager.get_reasoning_parser(args.reasoning_parser).__name__
    data["profile"]=profile
    data["connector"]=(AgentConnector if profile=="core" else StackConnector).__name__
    data["scheduler"]=(AgentScheduler if profile=="core" else StackPrefillScheduler).__name__
    data["image"]=importlib.metadata.version("vllm")
    try:data["mistral"]=importlib.metadata.version("mistral-common")
    except importlib.metadata.PackageNotFoundError:data["mistral"]=None
    print("PRECHECK",json.dumps(data),flush=True)

if __name__=="__main__":validate()
