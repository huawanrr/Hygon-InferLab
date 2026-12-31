import json
import sys
import uuid
from pathlib import Path
from urllib.request import Request
from unittest.mock import patch
import answer_check
from trace_parts import events,index

def assess(d,folder):
    by_id,requests=index(events(d))
    def read(file):return json.loads(file.read_bytes())
    base=read(d/"first_answers"/"3_direct.json")
    p=read(d/"first_answers"/"3_producer.json")
    rows=[]
    for chunk in (0,1584,4224):
        trial=read(folder/f"{chunk}.json")
        if not (base["prompt_hash"] and trial["prompt_hash"]==base["prompt_hash"]==p["prompt_hash"] and
                trial["correct"] and trial["finish"]=="stop"):raise ValueError("wrong question or answer")
        r=requests[trial["id"]+"-0",0]
        g=by_id[r["tid"]]
        if r["path"]!="first" or r["growing"] or g["P_hit"][0]["local"] or g["D_hit"][0]["local"] or g["load_invalid"]:
            raise ValueError("unexpected prefix reuse")
        sizes=[ev["counts"][ev["tid"].index(r["tid"])] for ev in g["P_batch"]]
        if sum(sizes)!=base["usage"]["prompt_tokens"] or chunk and max(sizes)>chunk:raise ValueError("chunk coverage")
        rows.append(dict(chunk=chunk,sizes=sizes,tid=r["tid"],first=trial["logp"][0],
            direct=answer_check.first_difference(trial,base),producer=answer_check.first_difference(trial,p)))
    return dict(n=base["usage"]["prompt_tokens"],hash=base["prompt_hash"],direct=base["logp"][0],producer=p["logp"][0],rows=rows)

def main(d):
    from graph_pair import cases
    folder=d/"q4_chunks"
    folder.mkdir()
    idx,text=cases()[3]
    for chunk in (0,1584,4224):
        def req(url,body,headers):
            return Request(url,body,{**headers,"X-BW-Prefill":"interleave","X-BW-Cold-Chunk":str(chunk)})
        with patch.object(answer_check,"Request",req):
            data=answer_check.query(8102,idx,text,uuid.uuid4().hex,0,"first","graph")
        (folder/f"{chunk}.json").write_text(json.dumps(data,indent=1,allow_nan=False))
    result=assess(d,folder)
    (folder/"audit.json").write_text(json.dumps(result,indent=1,allow_nan=False))
    for x in result["rows"]:print(x["chunk"],x["sizes"],x["first"],x["direct"]["same"],x["producer"]["strict"])

if __name__=="__main__":main(Path(sys.argv[1]))
