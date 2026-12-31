# 仓库结构与源码导读

[项目首页](../README.md#仓库结构) · [八卡架构](architecture.md) · [部署手册](../STACK_RUN.md) · [测试与复核](verification.md)

第一次看代码，建议从一条已经跑完的请求开始。打开[工单工具的第二轮回复](../evidence/demo_active.json)，在 `result` 中能看到三个响应头。

```text
X-BW-Route     guarded-ppd
X-BW-Decision  resident
X-BW-Local     3168
```

这表示解码池（D）确认本地有 3,168 个 token 的可用前缀，直接算完后缀，跳过了预填池（P）。**网关怎么知道 D 的显存里还有这段历史？** 沿着下面五步走一遍，就能找到负责判断的代码。

![在线服务代码关系。工具结果经网关、会话账本和路由策略进入引擎。调度器和连接器检查负载、物理页和快照，决定是否要从 P 交接。](assets/repository.svg)

## 跟一次工具续轮读代码

1. **客户端把工具结果发回来。** 在 [stack_agent.py](../examples/stack_agent.py) 的 `run` 里，第一次 `ask` 拿到工具调用。客户端追加模型发出的调用和带相同 `tool_call_id` 的结果，保留会话标识，再执行第二次 `ask`。
2. **网关找到上次服务这个会话的副本。** [Gateway.forward](../serving/gateway.py) 先渲染完整对话，再调用 [Ledger.reserve](../serving/ledger.py) 申请名额。账本能估计历史重合长度。这个估计写在 `X-BW-Estimated-Prefix`，此时还没检查物理页。
3. **策略决定是否让 D 先查缓存。** [policy 和 Exchange.run](../serving/policy.py) 检查会话、归档意图、池内是否已有请求和预估后缀。满足条件时，网关发出 D 请求，同时等待调度决定。若池中已有其他请求，直接安排 P 预填。
4. **D 核对实际可用的前缀。** [StackDecodeScheduler](../serving/stack_scheduler.py) 的 `_get_local_prefix_cache_hit` 通过 [OnlinePPD](../control_plane/router_ppd.py) 检查本副本的负载、页压力和解码耗时，再查缓存。显存里缺少完整状态时，[StackConnector.snapshot](../serving/stack_connector.py) 尝试匹配主存快照。
5. **结果回到网关。** [StackConnector.decide](../serving/stack_connector.py) 发布决定。[Exchange.choose](../serving/policy.py) 核对请求、目标副本和前缀长度，网关再把结果放进响应头。若 D 已经探测过却无法接手，原来的 D 请求可以等待 P 交接，无需重复提交一次生成。

把[活跃会话](../evidence/demo_active.json)换成[休眠会话](../evidence/demo_park.json)，再看这三个头。`X-BW-Local` 仍是 `3168`，路由和原因却变成 `mooncake-restore` 与 `archive`。**长度相同，状态的来源不同。** [完整架构说明](architecture.md#前缀在哪里谁来算后缀)给出了读回、校验和回收事件。

## 改一项功能，先看哪些文件

|想查的问题|实现和对应测试|
|---|---|
|为什么本轮绕过了 P，或者被判定为忙？|[网关策略](../serving/policy.py)做初筛，[调度器](../serving/stack_scheduler.py)调用[负载和长度规则](../control_plane/router_ppd.py)。对照[策略流程测试](../serving/tests/test_policy_flow.py)和[忙时请求](../results/agent/stack04/same.jsonl)。|
|工具还没回来，谁在留住显存页？|[retention.py](../serving/retention.py) 持有和释放物理页引用。[test_stack.py](../serving/tests/test_stack.py) 覆盖保护与驱逐，[live01](../evidence/live01.json) 可查 `protect` 和 `protected_return`。|
|休眠后，快照何时能恢复？|[archive.py](../serving/archive.py) 跟踪归属与占用，[tier.py](../vllm_patches/tier.py) 和 [packet_store.py](../vllm_patches/packet_store.py) 管理读写。查看[目录回收测试](../serving/tests/test_catalog.py)和[快照未命中记录](../results/agent/stack04/miss.audit.json)。|
|D 已有可用页，为什么还要传数据？|[reuse.py](../serving/reuse.py) 确认可复用的部分，[bridge_async.py](../vllm_patches/bridge_async.py) 处理跨池传输。看[复用测试](../serving/tests/test_reuse.py)和[两版搬运量](../results/agent/stack04/baseline.json)。|
|MTP 如何保证草稿状态和上下文一致？|[mtp_pages.py](../vllm_patches/mtp_pages.py) 与 [mtp_join.py](../vllm_patches/mtp_join.py) 核对缓存块和后继 token。看[边界测试](../serving/tests/test_witness.py)和[工具调用验收](../results/agent/stack04/agent_tools.audit.json)。|
|客户端断开后，谁释放 P 端占用？|[gateway.py](../serving/gateway.py) 处理取消，[tickets.py](../serving/tickets.py) 管理交接票据。看[票据测试](../serving/tests/test_tickets.py)和[四次故障注入](../results/agent/stack04/abort.json)。|

## 服务、测试和历史实验怎样区分

### 启动当前服务

按[运行手册](../STACK_RUN.md)准备好节点后，从 [serving/engine.py](../serving/engine.py) 启动。`start` 通过 [branch.py](../serving/branch.py) 建立适配分支，按配置启动 [Mooncake](../serving/store.py) 和两池引擎，经过 [readiness.py](../serving/readiness.py) 检查后开放网关。`command` 选择调度器和连接器，`sources` 列出该配置需要做版本核对的文件。

[control_plane/](../control_plane/) 和 [vllm_patches/](../vllm_patches/) 包含当前服务与历史实验共用的模块。排查某次启动具体用了什么配置，可以看[运行清单](../results/agent/stack04/manifest.json)中的 `commands`、`options` 和 `sources`。当前服务不需要把 `vllm_patches/` 单独加进 `PYTHONPATH`。

### 在普通电脑上复核

从仓库根目录运行。前两行只需要 Python 3.10 及以上版本的标准库，第三行按[测试环境说明](verification.md)准备。

```bash
python -B -S examples/replay.py
python -B -S -m benchmarks.trace_replayer.history
python -B -m serving.tests.verify_stack stack04
```

|入口|读取的材料和输出|
|---|---|
|[工单回放](../examples/replay.py)|从 [evidence/](../evidence/) 中取两组工单请求，按 ID 核对路由、读回和 MTP 计数。|
|[指标复算](../benchmarks/trace_replayer/history.py)|用[逐请求表](../evidence/replay/)和[参考会话](../eight/reference.jsonl)重算历史指标，达标条件见 [eight/audit.py](../eight/audit.py)。|
|[八卡验收](../serving/tests/verify_stack.py)|核验 [results/agent/stack04/](../results/agent/stack04/) 中的已归档请求和运行文件摘要，输出与[八卡验收](../STACK_RESULTS.md)对应。|

[serving/tests/](../serving/tests/) 同时有离线测试和需要真机的测试程序。[tests/](../tests/) 覆盖共享模块、历史回归与记录复算。只想验证归档是否完整，可以先运行 `python -B -m serving.tests.integrity`，它会检查 [SHA256.json](../SHA256.json) 中列出的文件。

### 追溯早期性能实验

[four/](../four/) 保留四卡试验，[eight/](../eight/) 收录八卡消融及分析工具。[scripts/deploy/](../scripts/deploy/) 中的 `conductor.py` 属于早期部署路径，[scripts/bench/](../scripts/bench/) 和 [scripts/hw_probe/](../scripts/hw_probe/) 分别提供基准脚本和硬件探针。比较历史吞吐时先看[实验口径](experiments.md)，当前服务的接入与故障验证另见[验收记录](../STACK_RESULTS.md)。
