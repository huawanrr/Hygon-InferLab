import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"results"/"r4"
PATTERNS=("eight/*.py","eight/*.sh","eight/*.81??","eight/reference.jsonl","scripts/deploy/conductor.py","scripts/deploy/probe_wait.py",
    "scripts/deploy/pair.sh","scripts/deploy/configure.py","scripts/deploy/stage.py",
    "scripts/bench/*.py","four/*.py","four/compare.sh","control_plane/*.py","benchmarks/trace_replayer/*.py",
    "vllm_patches/*.py","vllm_patches/*.cpp","vllm_patches/kv_connector_gs/*.py","tests/*.py",
    "R5_RESULTS.md","R5_RUN.md","figures/r5/*.png","figures/r5/*.svg","figures/r5/*.md",
    "EIGHT_RESULTS.md","EIGHT_RUN.md","EIGHT_RESUME.md","NEON_REVIEW.md","HETERO_PLAN.md","PAUSE.md","FOUR_CARD_RESULTS.md",
    "figures/r4/*.svg","figures/r4/*.png","figures/r4/*.md","figures/r4/*.json")
EXCLUDE={"bridge","feedback","cache.local","__pycache__","ipcs","profile8101","profile8100"}
SAFE_LOGS={"8100.log","8101.log","router.log","8111.log"}
CREDENTIALS=re.compile(rb'(?i)(?:[a-z]{3,8}20\d\d_\d{3}\.\d{16,}|(?:ssh|sftp)://|-----BEGIN [A-Z ]*PRIVATE KEY-----|authorization[" ]*:[ "\x27]*bearer\s+[a-z0-9_.+-]{5,}|(?:password|api[_-]?key|secret[_-]?key)["\x27 ]*[:=]\s*["\x27][^\s"\x27]{5,}|(?:ssh\.)[A-Za-z0-9.-]+\.cn|C:[\\/]+Users[\\/]+[^\\/\s]+[\\/])')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def trace(f):
    data=[]
    with f.open(errors="replace",encoding="utf8") as log:
        for line in log:
            if "BW_TRACE " in line:
                event=json.JSONDecoder().raw_decode(line.split("BW_TRACE ",1)[1])[0]
                if not isinstance(event,dict) or "kind" not in event or "tid" not in event:
                    raise ValueError(("invalid trace",f))
                data.append("BW_TRACE "+json.dumps(event,separators=(",",":"),allow_nan=False)+"\n")
            elif "BW_SEND " in line:
                match=re.search(r"BW_SEND (\d+) (\d+) (-?\d+)",line)
                if match:data.append(match.group(0)+"\n")
    return "".join(data).encode()

def paths():
    files={p for pattern in PATTERNS for p in BASE.glob(pattern)}
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.is_symlink() or any(s in EXCLUDE for s in p.parts):continue
        if "snapshots" in p.parts:
            if p.suffix in (".py",".sh",".cpp",".8100",".8101"):files.add(p)
            continue
        if p.suffix in (".md",".json",".jsonl",".generated",".replies",".done",".extra",".verdict") or p.name in SAFE_LOGS or p.name in ("verdict","ready") or (p.name in ("complete","done","assessed") and not p.stat().st_size):
            files.add(p)
    for f in sorted(files):
        if f.resolve()!=f or not f.is_file() or f.stat().st_size>256*2**20:raise ValueError(("not a safe file",str(f)))
        yield f

def records():
    for f in paths():
        relative=f.relative_to(BASE).as_posix()
        if f.name in SAFE_LOGS:
            data=trace(f)
        else:
            data=f.read_bytes()
        if f.suffix==".json":json.loads(data)
        if CREDENTIALS.search(data):raise ValueError(("check sensitive fields",relative))
        yield relative,data

def verify(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError("corrupt archive")
        indexed=json.loads(z.read("SHA256.json"))
        if set(z.namelist())!=set(indexed)|{"SHA256.json"} or len(indexed)+1!=len(z.namelist()):raise ValueError("bad file set")
        for k,want in indexed.items():
            if k.startswith(("/","\\")) or ".." in Path(k).parts or ":" in k or "\\" in k:raise ValueError("bad relative path")
            value=z.read(k)
            if sha(value)!=want or CREDENTIALS.search(value):raise ValueError(("bad entry",k))
    return dict(entries=len(indexed),bytes=path.stat().st_size,sha256=sha(path.read_bytes()))

def build(dest):
    if dest.suffix.lower()!=".zip":raise ValueError(dest)
    if dest.exists():raise FileExistsError(dest)
    files=dict(records())
    listing={k:sha(v) for k,v in files.items()}
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,v in files.items():z.writestr(k,v)
        z.writestr("SHA256.json",json.dumps(listing,indent=2,sort_keys=True))
    return verify(dest)

if __name__=="__main__":
    if len(sys.argv)==1:
        files=dict(records())
        print("checked",len(files),sum(map(len,files.values())))
    elif sys.argv[1]=="--verify":print(verify(Path(sys.argv[2])))
    else:print(build(Path(sys.argv[1])))
