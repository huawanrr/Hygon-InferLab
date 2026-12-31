import json,re
from pathlib import Path

def counter(p,name):
    match=re.findall(r"^vllm:spec_decode_num_"+name+r"_total\{[^}]+\} ([0-9.e+]+)",p.read_text(),re.M)
    if not match: raise ValueError(str(p))
    return sum(int(float(x)) for x in match)

def compare(root):
    out=[]
    for c in (1,8,16):
        d=root/"mtp"
        if not (d/f"after{c}.txt").exists(): continue
        def delta(k):
            return counter(d/f"after{c}.txt",k)-counter(d/f"before{c}.txt",k)
        draft=delta("draft_tokens")
        accepted=delta("accepted_tokens")
        a,b=[json.loads((root/m/f"c{c}.json").read_text())["summary"] for m in ("ep","mtp")]
        assert a["total_prompt_tokens"]==b["total_prompt_tokens"]
        assert not a["failed"] and not b["failed"]
        out.append(dict(concurrency=c,drafts=draft,accepted=accepted,acceptance=accepted/draft if draft else None,
            completion=b["total_completion_tokens"],drafts_per_output=draft/b["total_completion_tokens"],
            ep_tps=a["output_tok_per_s"],mtp_tps=b["output_tok_per_s"],
            ep_tpot_p50=a["tpot_p50_ms"],mtp_tpot_p50=b["tpot_p50_ms"],
            ep_tpot_p99=a["tpot_p99_ms"],mtp_tpot_p99=b["tpot_p99_ms"]))
    return out

if __name__=="__main__":
    results=compare(Path("results"))
    Path("results/mtp/spec_stats.json").write_text(json.dumps(results,indent=2))
    for r in results: print(r)
