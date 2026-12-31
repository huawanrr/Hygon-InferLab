# 复核指南

[项目首页](../README.md) · [部署手册](../STACK_RUN.md) · [真卡验收](../STACK_RESULTS.md) · [历史实验](experiments.md)

只想看两组请求如何走完，运行第一节即可。要改网关、调度或缓存逻辑，再按第二节建立独立环境。真卡测试需要匹配的厂商镜像和八张空闲 BW1000。

## 1　只读记录，不加载模型

在仓库根目录使用 Python 3.10 或以上版本。`-S` 禁用已安装的第三方包，便于确认离线入口只用标准库。

```bash
python -B -S examples/replay.py
python -B -S -m benchmarks.trace_replayer.history
```

两个入口均可追加 `--json`。第一条从 [active](../evidence/demo_active.json) 和 [park](../evidence/demo_park.json) 的客户端记录开始，对照 [live01](../evidence/live01.json) 中的请求 ID、路由、页数、读回来源、对象回收与草稿计数。正常输出中的两条续轮分别走 `guarded-ppd`、`mooncake-restore`，均为 3,168 + 141 个 token。

第二条读取 [replay 索引](../evidence/replay/index.json)，核对文件和参考回复摘要。对 10 组长回放逐请求核对会话顺序、提示摘要、长度和计时恒等式，再计算达标数、吞吐和分位数。两组同步短测使用独立的到达方式和墙钟时长。程序不会把它们混入长测分母。

## 2　建立测试环境

以下依赖仅用于离线核验与模拟服务。**不要用它们覆盖海光节点上的厂商推理环境。** Linux 的旧实验测试会在 Bash 子进程中调用 `python`，因此要先激活环境。WSL 用户建议克隆到 Linux 文件系统。

### Linux / WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m serving.tests.integrity
python -B -m serving.tests.verify_stack stack04
python -B -m pytest -q -p no:cacheprovider
```

### Windows / PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -B -m serving.tests.integrity
.\.venv\Scripts\python.exe -B -m serving.tests.verify_stack stack04
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider
```

`integrity` 检查 [SHA256.json](../SHA256.json) 所列的 126 个文件。`verify_stack` 从筛选过的请求和引擎事件重建验收统计，并用 [manifest.json](../results/agent/stack04/manifest.json) 校验 58 个运行文件。不要使用 `python -O` 跳过断言。修改运行文件后，历史验收会因摘要不一致拒绝通过，应在新标签下重新实测。

|复核环境|通过|跳过|范围|
|---|---:|---:|---|
|Ubuntu 24.04 / WSL，Python 3.12|749|34|干净虚拟环境，含 Linux 文件锁和 Unix socket|
|Windows，Python 3.13|732|51|相同测试依赖，额外跳过 Linux 专用项|
|海光节点的原始发布包|143|0|当时的 `serving/tests`，与本仓库全套计数分开|

前两行使用 [requirements-test.txt](../requirements-test.txt) 和 [pytest.ini](../pytest.ini)。可选 Torch、厂商 vLLM 与未收录的全量历史归档会影响跳过数量。用 `-rs` 查看原因。旧版 aiohttp 应用的 `NotAppKeyWarning` 仍会显示。硬件探针的路径隔离测试使用模拟 I/O，不测磁盘带宽。

WSL 复核时观察到系统时钟在几十毫秒内向前跳了约 19 秒，导致健康记录提前过期。隔离测试使用单调时钟，断开连接用例有超时和清理保障。实际服务的 SQLite 账本仍依赖稳定的系统时钟。原始验收快照保留在提交 `5010d87`，可以执行 `git diff 5010d87..HEAD -- serving` 查看测试层变动。

## 3　数据从哪里来

|记录|用途和限制|
|---|---|
|[stack04](../results/agent/stack04/)|同一启动的 35 条正常网关请求、3 条直连 D 对照和 4 项故障注入。`8100.log` 与 `8101.log` 仅保留结构化事件，`8102.log` 仅保留请求记录|
|[live01](../evidence/live01.json)|发布包重新解压、启动后的两组工具调用。删除了节点部署绝对路径。四条请求独立于前述 35 条|
|[逐请求表](../evidence/replay/)|固定参考历史对应的 2,820 条长轨迹时序与 384 条短测记录。长测表保留提示摘要、实际 token 数、请求起止、缓存路径和归档计数|
|[解码与恢复](../evidence/decoder.json)|D 端三次固定长度解码观测和受控驱逐的配对记录。与网关端到端响应分开|
|[参考工作负载](../eight/reference.jsonl)|合成代码会话、固定参考回复及摘要。导出时对全量生成文本做过一致性校验。各部署的完整生成文本没有纳入仓库|

完整请求的墙钟时间来自最晚结束减最早开始。TPOT 以首字之后的时间除以后续输出 token 数。长测表中的 `peak_gap_ms` 是可见流片段的最大间隔，一个片段可能包含多个 token。`live01` 两次非流式响应的 `ttft_ms` 为空，应读取 `elapsed_ms`。

## 4　使用真卡重验

按照[运行手册](../STACK_RUN.md)在独占的八卡节点启动新标签，先检查 `/state`，再运行 [stack_agent.py](../examples/stack_agent.py)。手册末尾给出完整功能与故障注入顺序。需要统计精确请求数量时请使用单独启动的测试实例。不要在承载其他流量的服务上执行中断、取消或强制丢失预留的测试。

`live01` 的四个解码 rank 均报告 MTP 和 NUMA 挂载就绪。镜像仍有 ROCT 版本、分词器配置探测及草稿缓存组识别告警。验收同时核对了真实缓存命中、快照提交、校验读回与草稿接受事件。`stack04` 主动停服时出现过一次 `EngineDeadError`，顺序见[停服记录](../results/agent/stack04/checks.json)。
