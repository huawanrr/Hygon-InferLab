import json
from pathlib import Path
from analyze import analyze
root=Path("results")
lines=["# Qwen4-35B-A3B 在 8 张 BW1000 上的回放记录","",
"完整 BF16，TP4 每组 4 卡，最大长度 65,536，每组最多 64 条序列。沿用 M1 的合成 Coding Agent 工作负载。每个会话连续 8 轮，随机种子 42，单次最多生成 128 tokens，关闭思考。每档换用独立 cache_salt，同档共享系统前缀。各档仅运行一次。","",
"沿用 M1 的请求级 SLO，首个非空内容在 2 秒内返回，平均每个后续 token 耗时低于 50 ms。表中达标吞吐按达标请求数除以整轮墙钟时间计算。","",
"| 部署 | 并发 | 成功/总数 | 输出 tok/s | 前缀命中 | TTFT P95 秒 | TPOT P99 ms | 达标率 | 达标请求/s |",
"|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
detail=[]
for mode in ("ep8","dp","pd","ppd","ipc","ep","mtp"):
    for p in sorted((root/mode).glob("c[0-9]*.json"),key=lambda x:int(x.stem[1:])):
        m=json.loads(p.read_text())["summary"]
        if m["failed"]:
            lines.append(f'| {mode} | {m["concurrency"]} | {m["succeeded"]}/{m["total_requests"]} | 无效 | | | | | |')
            continue
        a=analyze(p)
        hit=m["prefix_cache_hit_rate"]
        hit="—" if hit is None else f"{100*hit:.2f}%"
        lines.append(f'| {mode} | {m["concurrency"]} | {m["succeeded"]}/{m["total_requests"]} | {m["output_tok_per_s"]} | {hit} | {m["ttft_p95_s"]} | {m["tpot_p99_ms"]} | {m["slo_goodput_pct"]}% | {a["all"]["per_s"]} |')
        detail.append("| "+mode+" | "+str(m["concurrency"])+" | "+" | ".join(str(a[k]["ttft95"]) for k in ("first","follow","break"))+" |")
lines+=["","ep8 为 TP8 开启专家并行，8 张卡混部。dp 为双 TP4，会话按编号奇偶固定到实例。pd 为 TP4 预填充、TP4 解码，ppd 允许短后缀在解码实例直接执行。ipc 在 pd 基础上启用本机 HIP IPC。ep 和 mtp 仅使用一组 TP4，均启用 EP 和 EPLB，后者另开动态 MTP。dp 的命中率按两实例本地计数求和后计算。pd、ppd 和 ipc 仅采集解码端本地命中，不能据此推算远端传输率。","",
"## 不同轮次的首字延迟","",
"| 部署 | 并发 | 首轮 P95 秒 | 连续前缀 P95 秒 | 上下文改写 P95 秒 |","|---|---:|---:|---:|---:|",*detail,"",
"每档开始时同时发起全部会话，首轮包含排队与预填充。后续轮的前缀由脚本生成，不包含模型上一轮实际输出。该负载用于公平复测旧基线，不能外推到 15 至 50 轮的生产轨迹。","",
"双 TP4 采用 vLLM 默认线程数，其余实例每进程限制为 1 个 OpenMP 线程。各配置有独立预热和 JIT 开销，EP 与 MTP 未严格同步，数据不宜解释为单一变量的因果效应。PD 直连对照有 1 道题的 Markdown 格式不同，服务性能数据仅供诊断。\n\n原始数据在 results 各部署目录。每个 c*.json 包含参数、Prometheus 增量与逐请求记录。"]
Path("BENCHMARK.md").write_text("\n".join(lines)+"\n",encoding="utf8")
