# Hygon-InferLab

**海光 BW1000 八卡上的多轮 Agent 推理服务。** 用四张卡并行处理长提示，另外四张卡负责解码。工具返回后，系统先看历史状态还在哪里，再决定把这一轮交给谁。

[系统架构](docs/architecture.md) · [部署接入](STACK_RUN.md) · [八卡验收](STACK_RESULTS.md) · [历史实验](docs/experiments.md) · [复核](docs/verification.md)

![单机八卡架构。0–3 号卡负责预填，4–7 号卡负责解码，两池通过 HIP IPC 交接状态。短续轮可复用显存或从 Mooncake 恢复。](docs/assets/architecture.svg)

## 工具回来了，3,309 个 token 要重算多少？

模型调用了 `lookup_ticket(73)`。客户端把工具结果和完整对话一起交还给网关。两组对话的第二轮都有 **3,309 个输入 token**，其中 **3,168 个**已有可用状态，解码池只需补算 **141 个**。区别在于那段历史放在哪里。

|会话|实际路径|完整响应|
|---|---|---:|
|活跃|`guarded-ppd`|505.081 ms|
|休眠后唤醒|`mooncake-restore`|609.851 ms|

活跃会话命中 7 个受保护的显存页。休眠会话从主存校验读回 138,643,456 字节，消费后回收 9 个对象。两次都得到 `COBALT27`。

模型生成了真实工具调用，客户端模拟了工单系统。[live01](evidence/live01.json) 的四条非流式请求用于核对路径。表中只列两次续轮的完整响应，无法据此估算首字分位数或普遍加速比。

## 不用显卡也能复核

在仓库根目录用 Python 3.10 以上版本运行。以下命令只读取仓库内的记录，使用标准库，既不下载模型，也不连接推理服务。

```bash
python examples/replay.py
python -m benchmarks.trace_replayer.history
```

第一条命令把客户端响应头与引擎事件按请求 ID 对齐，检查受保护页、快照归属、校验读回、对象回收和 MTP 计数。第二条从逐请求时间重算 10 组长回放和两组短压测。想自己改变判断条件，可以从 [达标判定](eight/audit.py) 和 [历史数据复核](benchmarks/trace_replayer/history.py) 开始。

## 在八卡节点运行

实测模型为 **Qwen4-35B-A3B**，BF16，输入和输出合计最多 65,536 token。需要海光版 vLLM、相应 DTK 镜像、模型权重、分词器和 Mooncake。先按[运行手册](STACK_RUN.md)准备环境。服务仅监听节点回环地址，示例标签每次启动需更换。

```bash
python -B -m serving.branch --check
python -B -m serving.engine start demo01 --profile interactive
curl -fsS http://127.0.0.1:8102/state
python -B examples/stack_agent.py
python -B examples/stack_agent.py --park
```

接入现有客户端时，使用 `POST /v1/chat/completions`，保持 `X-Session` 与 `cache_salt` 一致，逐轮传回完整的 `messages`。首轮或繁忙时由预填池处理，短续轮满足条件时才允许解码池直接接手。所有用户可见的回复、采样、工具解析与停止条件由解码池统一处理。

|启动配置|适用场景|功能|
|---|---|---|
|`interactive`|低并发工具调用|活跃前缀保护、Guarded PPD、Mooncake、单步 MTP。网关有 4 个候选名额|
|`balanced`|解码负载较重|保留前三项，关闭 MTP，8 个候选名额|
|`core`|对照与回退|基础跨池服务。省略 `--profile` 时使用此配置|

三种配置都使用八张卡。名额按候选数计算，`n=2` 占两个名额。停止服务前先检查 `/state` 中的 `active`，确认在途请求结束后运行 `python -B -m serving.engine stop demo01`。

## 结果怎么读

- **当前服务**　[stack04 验收](results/agent/stack04/verified.json)通过 35 条正常网关请求，包含 18 条 Agent 用例。另有 3 条直连对照和 4 项故障注入。两组忙时交接中，D 端外部补入量从 1,082 降至 26 token，[实际搬运字节减少 27.2%](results/agent/stack04/baseline.json)。
- **历史性能实验**　同一批 8 个会话、282 轮输入中，双 TP4 与异构 B1 的达标吞吐分别为 **19.071 和 45.708 token/s**。B1 的全量首字 P95 也从 29.063 秒升至 34.422 秒。该实验使用 P 先出首字的旧链路，[实验报告](docs/experiments.md)说明了它和当前版本的差异。
- **使用边界**　现有证据覆盖受控单机、功能验收与小规模故障注入。当前四项集成配置尚未完成高并发长稳、跨主机容灾或跨并行策略的逐 token 数值等价验证。

## 从哪里读代码

|想了解的问题|入口|
|---|---|
|网关如何接收请求、选择副本和释放预留|[gateway.py](serving/gateway.py) · [ledger.py](serving/ledger.py) · [policy.py](serving/policy.py)|
|D 怎么确认显存里真的还有这段历史|[stack_scheduler.py](serving/stack_scheduler.py) · [reuse.py](serving/reuse.py) · [retention.py](serving/retention.py)|
|P/D 如何传状态，休眠后怎样恢复|[stack_connector.py](serving/stack_connector.py) · [bridge_async.py](vllm_patches/bridge_async.py) · [tier.py](vllm_patches/tier.py)|
|MTP 怎样避免复用不完整的草稿页|[mtp_pages.py](vllm_patches/mtp_pages.py) · [mtp_join.py](vllm_patches/mtp_join.py)|
|怎样检查运行环境和版本适配|[branch.py](serving/branch.py) · [readiness.py](serving/readiness.py) · [服务测试](serving/tests/)|
|怎样重做实验或检查历史取舍|[实验目录说明](docs/experiments.md) · [指标代码](eight/audit.py) · [回归测试](tests/)|

仓库保留源码、合成工作负载、筛选过的事件和指标。模型、厂商镜像、第三方安装包、登录凭证与原始进程日志均由运行方自行管理。
