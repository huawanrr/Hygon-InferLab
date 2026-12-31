import json,hashlib,ast
from pathlib import Path
import importlib.util
v=Path(importlib.util.find_spec("vllm").origin).parent
evidence=[]
for name in ("amd/qsa.py","amd/model.py","common/ple.py","amd/model_state.py","amd/ple_layer.py"):
    p=v/"models/qwen4_exp"/name
    body=p.read_text()
    items=[]
    for n in ast.walk(ast.parse(body)):
        if isinstance(n,ast.If) and any(x in ast.unparse(n.test) for x in ("context_parallel_size","sequence_parallel_moe")):
            items.append(dict(line=n.lineno,guard=ast.unparse(n.test),action=ast.unparse(n.body[0])[:200]))
    evidence.append(dict(name=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),guards=items))
print(json.dumps(evidence,indent=2))
