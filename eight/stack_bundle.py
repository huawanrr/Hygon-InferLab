import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from .bundle import CREDENTIALS
from serving.engine import ROOT,directory,sources
from serving.smoke import SUITES,parse_events
from serving.tests.verify import read,rows
from serving.tests.verify_stack import inspect_stack


def clean_log(path):
    events=parse_events(path.read_bytes())
    return "".join("BW_TRACE "+json.dumps(row,allow_nan=False,separators=(",",":"))+"\n" for row in events).encode()


def build(tag,path):
    d=directory(tag)
    audit=inspect_stack(d)
    assert read(d/"verified.json")==audit
    files={}
    def add(p,blob=None):
        relative=p.relative_to(ROOT).as_posix()
        assert not p.is_symlink() and relative not in files
        data=blob if blob is not None else p.read_bytes()
        if CREDENTIALS.search(data):raise RuntimeError(("Remove private material",relative))
        files[relative]=data
    for name,h in sources("interactive").items():
        p=ROOT/name
        assert sha256(p.read_bytes()).hexdigest()==h
        add(p)
    for p in sorted((ROOT/"serving/tests").glob("*.py")):add(p)
    for name in ["serving/pools.json","examples/stack_agent.py","STACK_RUN.md","STACK_RESULTS.md"]:add(ROOT/name)
    for name in ["verified.json","active.json","activation.json","pools.json","manifest.json","abort.json","devices.json","checks.json"]:add(d/name)
    for suite in [*SUITES,"stack","agent_tools","miss","overlap","same"]:
        for ext in (".audit.json",".jsonl"):add(d/(suite+ext))
    for port in ("8100","8101"):
        p=d/(port+".log")
        add(p,clean_log(p))
    p=d/"8102.log"
    keep=[]
    for line in p.read_text().splitlines():
        if line.startswith("{") and json.loads(line).get("event")=="request":keep.append(line)
    add(p,("\n".join(keep)+"\n").encode())
    if (d/"baseline.json").exists():add(d/"baseline.json")
    index={k:sha256(v).hexdigest() for k,v in sorted(files.items())}
    files["SHA256.json"]=(json.dumps(index,indent=1)+"\n").encode()
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for k,v in sorted(files.items()):
            meta=zipfile.ZipInfo(k,(2026,12,31,0,0,0))
            meta.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(meta,v)
    with zipfile.ZipFile(path) as z:
        assert not z.testzip() and set(z.namelist())==set(files)
        assert all(sha256(z.read(k)).hexdigest()==v for k,v in index.items())
    h=sha256(path.read_bytes()).hexdigest()
    with path.with_suffix(path.suffix+".sha256").open("x",encoding="ascii",newline="\n") as out:out.write(h+"  "+path.name+"\n")
    print("STACK_ARCHIVE",len(index),path.stat().st_size,h)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    build(args.tag,args.out.resolve())
