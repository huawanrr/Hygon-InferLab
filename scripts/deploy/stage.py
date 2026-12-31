from pathlib import Path
import shutil,json
src=Path("../SothisAI/model/Aihub/Qwen4-35B-A3B/main/Qwen4-35B-A3B")
dst=Path("/dev/shm/models/qwen4-35b-a3b")
shards=list(src.glob("*.safetensors"))
assert len(shards)==33
if not dst.exists():
    assert shutil.disk_usage("/dev/shm").free>=110*2**30
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns(".git",".cache"))
    cfg=json.loads((src/"config.json").read_text())
    shutil.copyfile(src/"config.json",dst/"config.orig.json")
    cfg.update(architectures=["Qwen4ExpForConditionalGeneration"],model_type="qwen4_exp",language_model_only=True)
    cfg["text_config"]["model_type"]="qwen4_exp_text"
    cfg["vision_config"]["model_type"]="qwen4_exp"
    (dst/"config.json").write_text(json.dumps(cfg))
assert all((dst/p.name).stat().st_size==p.stat().st_size for p in shards)
assert json.loads((dst/"config.json").read_text())["model_type"]=="qwen4_exp"
assert (dst/"tokenizer-compat/tokenizer.json").is_file()
print("33 shards and tokenizer present")
