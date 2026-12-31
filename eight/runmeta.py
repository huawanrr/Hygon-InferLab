import json
import sys
import os
import time
import hashlib
import platform
import importlib.metadata
from pathlib import Path

def metadata():
    names="""OMP_NUM_THREADS BW_TOPK BW_WINDOW BW_WINDOW_PROVE BW_QSA_TILE BW_QSA_CHECK BW_QSA_FIXED BW_QSA_MIN BW_SP BW_KEEP BW_FIRST BW_FIRST_GRAPH BW_MTP_JOIN BW_FRONTIER_COST BW_FRONTIER_TRACK BW_TAIL_YIELD BW_HP_CHUNK BW_QOS BW_MATCHED_TP BW_ASYNC
             VLLM_TUNED_CONFIG_FOLDER BW_STEPS BW_D_STEPS BW_D_CADENCE BW_BOUNDARY BW_HYBRID_REUSE BW_COLD BW_REWRITE BW_SPILL BW_PAGE BW_UNIT BW_RETAIN BW_D_GRAPH BW_BRIDGE_CACHE
             BW_PACK BW_TTL BW_STORE BW_NUMA BW_STORE_MIB BW_STAGING_MIB BW_TAIL_TOKENS
             BW_PROF BW_LAYER_CHECK BW_BRIDGE_ASYNC BW_EP_LOG BW_HP_BATCH BW_HD_BATCH BW_RANK_CHECK BW_MODE BW_SCHED_POLICY BW_MAX_AGE BW_FRESH
             BW_PREFILL_ALIGN BW_MAX_OPEN BW_LIVE_GUARD BW_LONG_TIER BW_PREFETCH_MIB BW_STORE_ASYNC BW_STORE_VERIFY BW_EARLY_SAVE BW_HET_PROFILE BW_EPLB BW_REDUNDANT BW_FOCUSED BW_EP_PLAN BW_EP_ACCUM BW_VERIFY_LIMIT BW_FIXED_DRAFT VLLM_DISABLE_COMPILE_CACHE CANDIDATES CLIENTS""".split()
    fields={n:os.environ[n] for n in names if n in os.environ}
    files={}
    for pattern in ("control_plane/*.py","tests/*.py","vllm_patches/*.py","vllm_patches/*.cpp","scripts/deploy/*.py","scripts/deploy/*.sh","scripts/bench/*.py","eight/*.py","eight/*.sh","eight/*.81??","four/run_live_agent_bench.py","four/isolated.py","benchmarks/trace_replayer/*.py"):
        for p in Path(".").glob(pattern):
            if p.is_file():files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    versions={}
    for package in ("vllm","torch","triton","aiohttp","tokenizers","mooncake-transfer-engine"):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    config=Path("/dev/shm/models/qwen4-35b-a3b/config.json")
    return dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),env=fields,versions=versions,
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None,
            python=platform.python_version(),sources=files)

if __name__=="__main__":
    with Path(sys.argv[1]).joinpath("manifest.json").open("x") as f:
        json.dump(metadata(),f,indent=2,sort_keys=True)
