import json
import os
import sys
import uuid
import time
from pathlib import Path
from verify_server import build_long_code_context
from compare_tokens import query,compare

def run(path):
    if path.exists():raise FileExistsError(path)
    prompts=["Complete this Python function.\ndef multiply(x, y):",
        build_long_code_context()+"Which pd_ratio is configured? Reply only with the ratio."]
    rows=[]
    for case,text in enumerate(prompts):
        source={}
        for cycle,order in enumerate(([0,1,2,3],[3,2,1,0])):
            for rank in order:
                os.environ["BW_DIAG_DP"]=str(rank)
                start=time.monotonic()
                obj=query(8101,text,uuid.uuid4().hex,"both","bwdiag"+str(rank)+uuid.uuid4().hex)
                if not cycle:source[rank]=obj
                row=dict(case=case,rank=rank,repeat=cycle,result=obj,seconds=time.monotonic()-start,started=start,finished=time.monotonic(),wall=time.time(),
                    vs_first=compare(source[0],obj),within=compare(source[rank],obj))
                print(case,cycle,rank,repr(obj["text"][:16]),row["within"]["max_abs_logp"],row["vs_first"]["max_abs_logp"],flush=True)
                rows.append(row)
                path.write_text(json.dumps(rows,indent=2))
    if len(rows)!=16:raise ValueError("incomplete")

if __name__=="__main__":run(Path(sys.argv[1]))
