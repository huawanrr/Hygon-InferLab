from pathlib import Path
import json
import sys

GIB=1<<30

def check_budget(limit,stats):
    fixed=sum(stats.get(k,0) for k in ("anon","shmem","kernel"))
    if limit-fixed<160*GIB:
        raise RuntimeError(f"Only {(limit-fixed)/GIB:.1f} GiB outside anon/shmem/kernel. Use a clean four-card instance without a staged tmpfs checkpoint.")

def prepare(src,dst):
    src=src.resolve(strict=True)
    if not (src/"tokenizer-compat/tokenizer.json").is_file() or len(list(src.glob("*.safetensors")))!=33:
        raise ValueError("Expected Qwen4 33 shards and tokenizer-compat")
    cfg=json.loads((src/"config.json").read_text(encoding="utf8"))
    cfg.update(architectures=["Qwen4ExpForConditionalGeneration"],model_type="qwen4_exp",language_model_only=True)
    cfg["text_config"]["model_type"]="qwen4_exp_text"
    cfg["vision_config"]["model_type"]="qwen4_exp"
    dst.mkdir()
    for f in src.iterdir():
        if not f.name.startswith(".") and f.name!="config.json":
            (dst/f.name).symlink_to(f,target_is_directory=f.is_dir())
    (dst/"config.json").write_text(json.dumps(cfg),encoding="utf8")
    assert all((dst/f.name).samefile(f) for f in src.glob("*.safetensors"))

if __name__=="__main__":
    cg=Path("/sys/fs/cgroup")
    limit=(cg/"memory.max").read_text().strip()
    stats=dict((k,int(v)) for k,v in (line.split() for line in (cg/"memory.stat").read_text().splitlines()))
    if limit=="max":
        raise RuntimeError("Check host memory limit before loading PLE")
    check_budget(int(limit),stats)
    prepare(Path("../SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B"),Path(sys.argv[1]))
