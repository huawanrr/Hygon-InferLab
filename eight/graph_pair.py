import hashlib
import json
import sys
import uuid
from pathlib import Path
from tokenizers import Tokenizer
from answer_check import first_difference,query
from verify_server import build_long_code_context
from trace_parts import events,index

def cases():
    base=build_long_code_context()
    target="Which canary_header_value is in config/production_token.yaml? Reply only with the value."
    tok=Tokenizer.from_file("/dev/shm/models/qwen4-35b-a3b/tokenizer-compat/tokenizer.json")
    huge=build_long_code_context(240000)
    ids=tok.encode(huge,add_special_tokens=False).ids
    assert len(ids)>52000
    long_text=tok.decode(ids[-52000:],skip_special_tokens=False)+target
    return [(0,"What is 19 + 23? Return only the number."),(1,"Complete this Python function.\ndef multiply(x, y):"),
            (2,base+target),(3,base+"Which pd_ratio is configured? Reply only with the ratio."),(2,long_text)]

def run(root,rank,label):
    folder=root/label
    folder.mkdir(exist_ok=True)
    assert not (folder/"done").exists()
    data=[]
    for i,(idx,text) in enumerate(cases()):
        checks={}
        for name,port,join in [("graph",8102,"graph"),("eager",8102,"off"),("direct",8101,None)]:
            f=folder/f"{i}_{name}.json"
            sha=hashlib.sha256(text.encode()).hexdigest()
            if f.exists():
                a=json.loads(f.read_text())
                assert a["input_hash"]==sha and a["rank"]==rank and a["join"]==join and a["port"]==port
            else:
                a=query(port,idx,text,uuid.uuid4().hex,rank,"first",join)
                a.update(input_hash=sha,join=join)
                f.write_text(json.dumps(a,allow_nan=False))
            print(i,name,a["correct"],a["finish"],a["usage"]["prompt_tokens"],len(a["ids"]),flush=True)
            checks[name]=a
        records=list(checks.values())
        n=records[0]["usage"]["prompt_tokens"]
        if not all(r["usage"]["prompt_tokens"]==n for r in records) or i==4 and n<50000:raise ValueError("input length")
        data.append(dict(i=i,n=n,checks=checks))
    groups,routes=index(events(root))
    kind="draft_join" if json.loads((root/"manifest.json").read_text())["env"].get("BW_MTP_JOIN")=="1" else "first_graph"
    rows=[]
    for v in data:
        a,b,c=v["checks"].values()
        ids=[]
        for r,on in ((a,True),(b,False)):
            x=routes[(r["id"]+"-"+str(rank),0)]
            g=groups[x["tid"]]
            if x["path"]!="first" or len(g[kind])!=int(on) or any(not t["graph"] for t in g[kind]):
                raise ValueError(("unexpected graph execution",r["id"],x["path"],g[kind]))
            ids.append(x["tid"])
        rows.append(dict(i=v["i"],n=v["n"],tids=ids,graph=first_difference(a,b),direct=first_difference(a,c),
            answers=[r["correct"] for r in (a,b,c)],stop=[r["finish"] for r in (a,b,c)]))
    (folder/"summary.json").write_text(json.dumps(rows,indent=1,allow_nan=False))
    print("graph",sum(r["graph"]["same"] for r in rows),sum(r["graph"]["strict"] for r in rows),"direct",sum(r["direct"]["same"] for r in rows),"correct",sum(sum(r["answers"]) for r in rows),flush=True)
    (folder/"done").touch()

if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
