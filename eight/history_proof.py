import json
import os
import shutil
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

TOKENIZER=Path("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
TOKENIZER_HASH="acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
SOURCES=("eight/verify_history.py","eight/replay.py","eight/audit.py","benchmarks/trace_replayer/trace_gen.py","scripts/bench/run_live_agent_bench.py")
TARGETS={"ep8live":{"long_live"},"duallive":{"long_live"},"hfinal":{"long_live_B5","long_live_B1"}}

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

FROZEN_REPLAY="24c7a6c248378dafc3261e3657129816c790629bd2ebb75ef30c39170d06f60d"

def replay_source(p):
    if p.stem not in TARGETS.get(p.parent.name,set()):return None
    d=p.parent
    path=d.parent/"snapshots"/("source_"+d.name)/"eight"/"replay.py"
    manifest=json.loads((d/"manifest.json").read_bytes())
    if manifest["sources"]["eight/replay.py"]!=FROZEN_REPLAY or digest(path)!=FROZEN_REPLAY:
        raise ValueError(("unverified archived history client",d.name))
    return path

def verify_frozen(p,copy,strict):
    from importlib.util import spec_from_file_location,module_from_spec
    path=replay_source(p) if "eight/replay.py" in SOURCES else None
    if path is None:return strict(copy,"live")
    spec=spec_from_file_location("replay",path)
    module=module_from_spec(spec)
    prior=sys.modules.get("replay")
    try:
        sys.modules["replay"]=module
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=FROZEN_REPLAY:raise ValueError("archived replay changed")
        exec(compile(raw,str(path),"exec"),vars(module))
        return strict(copy,"live")
    finally:
        if prior is None:sys.modules.pop("replay",None)
        else:sys.modules["replay"]=prior

def inventory(p,base):
    client=replay_source(p) if "eight/replay.py" in SOURCES else None
    return dict(deployment=p.parent.name,job=p.stem,tokenizer=TOKENIZER_HASH,
        sources={name:digest(client if name=="eight/replay.py" and client else base/name) for name in SOURCES},
        captures={f.name:digest(f) for f in (p,Path(str(p)+".replies"),p.with_suffix(".history.json"))})

def rerun(p):
    from verify_history import strict
    if digest(TOKENIZER)!=TOKENIZER_HASH:raise ValueError("unexpected history tokenizer")
    with tempfile.TemporaryDirectory(prefix="bw-history-") as name:
        copy=Path(name)/p.name
        for suffix in ("",".replies"):
            shutil.copyfile(str(p)+suffix,str(copy)+suffix)
        verify_frozen(p,copy,strict)
        fresh=copy.with_suffix(".history.json")
        if fresh.read_bytes()!=p.with_suffix(".history.json").read_bytes():
            raise ValueError(("history differs after tokenization",p))
        return digest(fresh)

def validate(p,base,write=False):
    from verify_history import mode
    mode(p,"live")
    if p.stem not in TARGETS.get(p.parent.name,set()):raise ValueError(("unregistered live replay",p))
    proof=p.with_suffix(".retokenized.json")
    before=inventory(p,base)
    expected=dict(before)
    expected["recomputed"]=expected["captures"][p.with_suffix(".history.json").name]
    if write or TOKENIZER.is_file() or os.getenv("BW_REPLAY_RETOKENIZE")=="1":
        if rerun(p)!=expected["recomputed"] or inventory(p,base)!=before:
            raise ValueError(("history source changed",p))
        if write and not proof.exists():
            with proof.open("x",encoding="utf8") as out:json.dump(expected,out,indent=1)
    if not proof.is_file() or json.loads(proof.read_bytes())!=expected:
        raise ValueError(("missing or changed retokenization proof",p))
    return expected

if __name__=="__main__":
    for name in sys.argv[1:]:
        p=Path(name)
        validate(p,Path.cwd(),True)
        print("verified with tokenizer",p)
