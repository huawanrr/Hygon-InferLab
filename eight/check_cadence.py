import json,sys
from pathlib import Path
from cadence_report import analyze,groups
d=Path(sys.argv[1])
group=groups(d)
for p in sorted(d.glob("cad*/c*.parts.json")):
 z=analyze(json.loads(p.read_text())["records"],group)
 print(p,z["summary"],flush=True)
 p.with_name(p.name.replace(".parts.",".cadence.")).write_text(json.dumps(z,indent=2))
