import json
from pathlib import Path
from collections import Counter
root=Path("/dev/shm/models/qwen4-35b-a3b")
files=list(root.glob("*.safetensors"))
assert len(files)==33
sizes=Counter()
for p in files:
    with p.open("rb") as f:
        header=json.loads(f.read(int.from_bytes(f.read(8),"little")))
        for k,v in header.items():
            if "data_offsets" not in v:continue
            key=next((s for s in ("mtp.","visual","experts.",".ple.") if s in k),"other")
            sizes[key]+=v["data_offsets"][1]-v["data_offsets"][0]
base=sizes[".ple."]+sizes["other"]
out=dict(total_gib=sum(sizes.values())/2**30,bytes=sizes,estimate_gib={str(i):(base+sizes["experts."]/i)/2**30 for i in (1,4,6,8)})
print(json.dumps(out,indent=2))
