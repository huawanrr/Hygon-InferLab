import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import stat
from pathlib import Path

ROOT=Path("/root/.cache/vllm/torch_compile_cache")
PERSIST=Path("/root/private_data/bw1000-cache-r4")
SCRATCH=Path("/dev/shm")

def anchor(folder,root=ROOT,shm=SCRATCH):
    note=folder/"cache.local"
    if note.exists():
        cache=Path(note.read_text().strip())
        if cache.parent!=shm or not re.fullmatch("bwcache[.][a-z0-9_]+",cache.name):
            raise ValueError("unknown scratch anchor")
        if cache.is_dir():
            if cache.resolve()!=cache or cache.stat().st_uid!=os.getuid() or stat.S_IMODE(cache.stat().st_mode)!=0o700:
                raise ValueError("untrusted cache")
            return cache
    if shutil.disk_usage(shm).free < 32*2**30:raise OSError("insufficient scratch space")
    cache=Path(tempfile.mkdtemp(prefix="bwcache.",dir=shm))
    dest=cache/"torch_compile_cache"
    dest.mkdir()
    for parent,pat in [(root,r"[a-f0-9]{10}"),(root/"torch_aot_compile",r"[a-f0-9]{64}")]:
        out=dest/parent.relative_to(root)
        out.mkdir(exist_ok=True)
        for p in sorted(parent.iterdir()):
            if p.is_dir() and re.fullmatch(pat,p.name):
                (out/p.name).symlink_to(p,target_is_directory=True)
    note.write_text(str(cache)+"\n")
    return cache

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()

def inspect(src,since):
    if not src.is_dir() or src.is_symlink() or src.resolve()!=src:raise ValueError(src)
    files={}
    for p in sorted(src.rglob("*")):
        if p.is_symlink() or (not p.is_file() and not p.is_dir()):raise ValueError(p)
        if p.is_file():
            a=p.stat()
            if a.st_nlink!=1 or a.st_mtime<since:raise ValueError(p)
            files[str(p.relative_to(src))]=[a.st_size,a.st_mtime_ns]
    if not files:raise ValueError("empty source")
    return files

def stage(name,root=ROOT,base=PERSIST,since=1798560000):
    if not re.fullmatch("[a-f0-9]{10}",name):raise ValueError("invalid hash")
    src=root/name
    dest=base/name
    if base.resolve()!=base or root.resolve()!=root or dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    files=inspect(src,since)
    base.mkdir(exist_ok=True)
    if shutil.disk_usage(base).free<sum(s for s,_ in files.values())+2**30:raise OSError("disk full")
    report=base/(name+".json")
    if report.exists():raise FileExistsError(report)
    checks={}
    def copy(a,b):
        a,b=Path(a),Path(b)
        k=str(a.relative_to(src))
        if k not in files:raise ValueError(a)
        h=hashlib.sha256()
        with a.open("rb") as f,b.open("xb") as out:
            for chunk in iter(lambda:f.read(4<<20),b""):
                h.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        shutil.copystat(a,b)
        if digest(b)!=h.hexdigest() or b.stat().st_size!=files[k][0]:raise ValueError(k)
        checks[k]=[h.hexdigest(),*files[k]]
        return str(b)
    shutil.copytree(src,dest,copy_function=copy)
    if files!=inspect(src,since) or set(checks)!=set(files):raise ValueError("source changed")
    with report.open("x") as out:
        json.dump(dict(name=name,source=str(src),destination=str(dest),files=checks),out,indent=2)
    return dict(stage=name,count=len(checks),size=sum(x[0] for x in files.values()))

def cutover(name,root=ROOT,base=PERSIST,since=1798560000):
    if not re.fullmatch("[a-f0-9]{10}",name):raise ValueError("invalid hash")
    src=root/name
    dest=base/name
    if base.resolve()!=base or root.resolve()!=root:raise ValueError("invalid root")
    saved=json.loads((base/(name+".json")).read_text())
    if saved["source"]!=str(src) or saved["destination"]!=str(dest) or saved["name"]!=name:
        raise ValueError("source or destination changed")
    hashes=saved["files"]
    if src.is_symlink() and src.samefile(dest):return dict(verified=name,already=True)
    files=inspect(src,since)
    if files!={k:v[1:] for k,v in hashes.items()} or set(files)!=set(inspect(dest,since)):raise ValueError("stale copy")
    for k,(h,n,_) in hashes.items():
        if digest(src/k)!=h or digest(dest/k)!=h:raise ValueError(k)
    if files!=inspect(src,since):raise ValueError("active cache")
    backup=root/(name+".r4_moving")
    if backup.exists() or backup.is_symlink():raise FileExistsError(backup)
    src.rename(backup)
    try:
        src.symlink_to(dest,target_is_directory=True)
    except BaseException:
        backup.rename(src)
        raise
    if not src.samefile(dest) or inspect(backup,since)!=files:raise ValueError("invalid redirect")
    for k,(h,n,_) in hashes.items():
        if not (src/k).samefile(dest/k) or (src/k).stat().st_size!=n:raise ValueError(k)
    for k in files:(backup/k).unlink()
    for d in sorted(backup.rglob("*"),reverse=True):d.rmdir()
    backup.rmdir()
    return dict(verified=name,count=len(files),size=sum(v[0] for v in files.values()),destination=str(dest))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("scratch","stage","cutover"))
    p.add_argument("key")
    args=p.parse_args()
    if args.action=="scratch":print(anchor(Path(args.key)))
    else:
        if args.key!="d3f119d0d3":raise ValueError("only the R4 cache generated on Dec 30 is eligible")
        print(time.ctime(),args.action,args.key,flush=True)
        print(json.dumps(dict(stage=stage,cutover=cutover)[args.action](args.key)),flush=True)
