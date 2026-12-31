from hashlib import sha256
from pathlib import Path
import json
import sys
from runmeta import metadata

def verify(folder,current):
    expected=json.loads((folder/"manifest.json").read_bytes())
    if not expected.get("config_sha256") or not expected.get("sources") or not expected.get("versions"):
        raise ValueError("incomplete manifest")
    for key in ("sources","versions","config_sha256","python"):
        if current[key]!=expected[key]:raise ValueError(("changed deployment",key))
    if any(v["env"].get("OMP_NUM_THREADS")!="1" for v in (expected,current)):
        raise ValueError("invalid thread count")
    snapshot=folder.parent/"snapshots"/("source_"+folder.name)
    for path,h in expected["sources"].items():
        p=snapshot/path
        if not p.resolve().is_relative_to(snapshot.resolve()) or not p.is_file() or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(("missing or changed frozen file",path))
    return len(expected["sources"])

if __name__=="__main__":print("live sources",verify(Path(sys.argv[1]),metadata()))
