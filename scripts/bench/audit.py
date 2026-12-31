from pathlib import Path
import json
from collections import Counter
from run_live_agent_bench import percentile
def audit(root):
    datasets={}
    inputs={}
    for mode in ("ep8","dp","pd","ppd","ipc","ep","mtp"):
        for path in sorted((root/mode).glob("c[0-9]*.json"),key=lambda p:int(p.stem[1:])):
            data=json.loads(path.read_text())
            s,rows=data["summary"],data["records"]
            c=s["concurrency"]
            n=c*8
            assert not s["failed"] and n==len(rows)==s["total_requests"]==s["succeeded"]
            assert {(r["session"],r["turn"]) for r in rows}=={(i,j) for i in range(c) for j in range(8)}
            assert all(r["out_chars"] and r["completion_tokens"] and r["ttft_s"]>0 and r["tpot_s"] is not None for r in rows)
            assert sum(r["completion_tokens"] for r in rows)==s["total_completion_tokens"]
            assert sum(r["prompt_tokens"] for r in rows)==s["total_prompt_tokens"]
            sig=sorted((r["session"],r["turn"],r["is_break"],r["prompt_tokens"]) for r in rows)
            assert inputs.setdefault(c,sig)==sig
            counts=Counter((r["ttft_s"]>=2,r["tpot_s"]>=.05) for r in rows)
            ttft=percentile([r["ttft_s"] for r in rows],95)
            tpot=percentile([1000*r["tpot_s"] for r in rows],95)
            assert (ttft,tpot)==(s["ttft_p95_s"],s["tpot_p95_ms"])
            datasets[f"{mode}/{c}"]=dict(n=n,ok=counts[False,False],first_only=counts[True,False],decode_only=counts[False,True],both=counts[True,True],ttft95=ttft,tpot95=tpot,strict=ttft<1.5 and tpot<40)
    lines=["# 逐请求复核","","按会话号和轮次核对唯一性、输入长度、上下文改写标记、非空输出和 token 数。相同并发档的输入长度逐条一致。每行前四项按 M1 的 2 秒与 50 毫秒门槛互斥计数。最后一列按计划书示例判断整档 TTFT P95 < 1.5 秒且 TPOT P95 < 40 毫秒。两种口径分开使用。","","| 部署 / 并发 | 达标 | 仅首字超时 | 仅解码超时 | 均超时 | TTFT P95 秒 | TPOT P95 毫秒 | 整档达标 |","|---|---:|---:|---:|---:|---:|---:|---|"]
    for k,d in datasets.items():
        lines.append("| "+k+" | "+" | ".join(str(d[i]) for i in ("ok","first_only","decode_only","both","ttft95","tpot95"))+" | "+("是" if d["strict"] else "否")+" |")
    (root.parent/"AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(datasets),sum(v["n"] for v in datasets.values()),sum(v["strict"] for v in datasets.values()))
if __name__=="__main__": audit(Path(__file__).resolve().parents[2]/"results")
