import uuid,json
from parity import build_long_code_context, post
from pathlib import Path

prefix=build_long_code_context()
question=prefix+"Which pd_ratio is configured? Reply only with the ratio."
prior=prefix+"Which canary_header_value is in config/production_token.yaml? Reply only with the value."
results=[]
for port in (8101,8102,8100):
    salt=uuid.uuid4().hex
    for mode in ("cold","repeat","after_needle"):
        if mode=="after_needle":
            salt=uuid.uuid4().hex
            post(port,prior,salt)
        res=post(port,question,salt)
        print(port,mode,res["text"],res["logp"][0],flush=True)
        results.append(dict(port=port,mode=mode,**res))
        Path("results/pd/differential.json").write_text(json.dumps(results,indent=2))
