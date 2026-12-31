import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

WARNING="[ROCT-Thunk-Interface/src/rocmgr.c:435, WARNING]: Version mismatch"

def loaded(pid):
    return sorted({r.split()[-1] for r in Path(f"/proc/{pid}/maps").read_text().splitlines() if "libhsa-runtime64.so" in r})

def probe():
    n=ctypes.c_int()
    hip=ctypes.CDLL("/opt/dtk/lib/libamdhip64.so")
    rc=hip.hipGetDeviceCount(ctypes.byref(n))
    print(json.dumps(dict(rc=rc,devices=n.value,torch="torch" in sys.modules,vllm="vllm" in sys.modules,hsa=loaded("self"))))

def command(*cmd):
    return subprocess.check_output(cmd,stderr=subprocess.STDOUT).decode(errors="replace")

def record(d):
    hal=Path("/opt/hyhal")
    v=(hal/".info/version").read_text().splitlines()
    probe_run=subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),"probe"],capture_output=True,text=True,
        timeout=40,check=True,env={k:v for k,v in os.environ.items() if k not in ("HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES")})
    p=json.loads(probe_run.stdout.strip().splitlines()[-1])
    if p["rc"] or p["devices"]!=8 or p["torch"] or p["vllm"] or len(p["hsa"])!=1:raise ValueError(p)
    active={port:loaded(int((d/(port+".pid")).read_text()))for port in ("8100","8101")}
    if any(h!=p["hsa"] for h in active.values()):raise ValueError(("runtime mismatch",active))
    libs={}
    for name in ("libhsa-runtime64.so","libhsakmt.a","libhydmi.so"):
        path=hal/"lib"/name
        raw=path.read_bytes()
        expected,=[s.split()[0] for s in v if s.endswith("/lib/"+name)]
        libs[name]=dict(path=str(path.resolve()),sha256=hashlib.sha256(raw).hexdigest(),
                        matches_hal_manifest=hashlib.md5(raw,usedforsecurity=False).hexdigest()==expected)
    if not all(r["matches_hal_manifest"] for r in libs.values()):raise ValueError("HAL manifest mismatch")
    header=(hal/"include/hymgr.h").read_text()
    src=command("objdump","--disassemble=_Z13check_versionv","-l",str(hal/"lib/libhsakmt.a"))
    location=src.split("<_Z13check_versionv>:")[-1]
    calls=[x.strip()for x in header.splitlines() if "CTYPE_CHECK_VERSION" in x or "case SRV_STATUS_VERSION_MISMATCH:" in x]
    mapping=dict(header=calls,check_version_line435="hymgr.c:434" in location and "$0x1b3," in location)
    infos=command("rocminfo")
    report=dict(hal=v[0],kernel=Path("/sys/module/hycu/version").read_text().strip(),hip=command("hipconfig","--version").strip(),
        dtk=Path("/opt/dtk/.info/version-dev").read_text().strip(),runtime=p["hsa"],actual=active,files=libs,
        status=mapping,hip_probe=p,hip_warning=(probe_run.stdout+probe_run.stderr).count(WARNING),
        rocminfo_warning=infos.count(WARNING),warning=WARNING)
    with (d/"roct.json").open("x") as out:json.dump(report,out,indent=1)
    print(report["hal"],p,report["hip_warning"],report["rocminfo_warning"],mapping)

if __name__=="__main__":
    if sys.argv[1]=="probe":probe()
    else:record(Path(sys.argv[1]))
