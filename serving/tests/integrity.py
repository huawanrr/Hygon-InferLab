import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[2]
    manifest=root/"SHA256.json"
    if not manifest.is_file():raise SystemExit("Run this check from a fresh extraction of the Agent archive")
    files=json.loads(manifest.read_bytes())
    if not files or "serving/engine.py" not in files:raise ValueError("Missing serving files")
    for name,expected in files.items():
        p=(root/name).resolve(strict=True)
        if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError(("File did not match",name))
    print("AGENT_INTEGRITY",len(files))


if __name__=="__main__":main()

