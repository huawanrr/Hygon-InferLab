from run_live_agent_bench import percentile
import json

def sections(root):
    lines=["","## 连续前缀轮的分段记录","","分项为 P95，独立分位数不能相加。P 服务从首次分配到完成，包含调度。D 残差含 HTTP 开销和反馈探测等待。未发起的阶段计零。P 零命中仅统计经过 P 的续轮。","","|档位|续轮数|P 零命中|D 零命中|零传输|反馈|旁路|P 排队秒|P 服务秒|IPC 毫秒|D 残差秒|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in sorted(root.glob("*/*/c*.parts.json")):
        obj=json.loads(f.read_text(encoding="utf8"))
        g=[x for x in obj["records"] if x["turn"] and not x["is_break"]]
        assert all(x["ranks"]==2 for x in g if x["d_external"])
        assert all(x["feedback"] and x["feedback"][2]==0 for x in g if x["path"]=="ppd")
        counts=[len(g),sum(x["p_local"]==0 for x in g),sum(x["d_local"]==0 for x in g),sum(x["d_external"]==0 for x in g),sum(bool(x["feedback"]) for x in g),sum(x["path"]=="ppd" for x in g)]
        parts=[percentile([x[k]*(1000 if k=="ipc" else 1) for x in g],95) for k in ("p_queue","p_service","ipc","d_residual")]
        lines.append("|"+f.relative_to(root).as_posix().split(".parts")[0]+"|"+"|".join(map(str,counts+parts))+"|")
    return lines

legend="tp4 为单 TP4，dual 为双 TP2，pd 为 2P+2D。burst 为同步，gap 为错峰。legacy 与 both 为同步四会话的原交接与增量交接。resident 目录只计入完整组。cap96 与 dual96 均为 96% 预算，分别是 2P+2D 和双 TP2，bypass 与 burst 在同引擎、同步负载下分别开启与关闭驻留反馈。其余配置预算 92%，达标数与达标吞吐按同预算双 TP2 比较。"
