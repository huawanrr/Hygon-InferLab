# Hygon-InferLab

**面向多轮 Agent 对话的海光八卡推理服务。** Qwen4-35B-A3B 运行在一台配备 8 张 BW1000 的服务器上。四张卡并行读长提示，另外四张卡生成工具调用和最终回复。工具返回后，服务可以复用显存里的计算结果，也能从同机主存恢复会话前缀。

[仓库结构](#仓库结构) · [新增特性](#新增特性) · [请求详解](docs/architecture.md) · [部署](STACK_RUN.md) · [验收](STACK_RESULTS.md) · [实验](docs/experiments.md) · [复核](docs/verification.md)

## 八卡框架图

![八卡分工。网关把长提示交给 0–3 号卡预填，4–7 号卡解码。两池用 HIP IPC 传递缺失的状态，D 可以把快照写到同机主存并恢复。](docs/assets/architecture.svg)

首轮请求从网关进入左侧的**预填池（P）**。四张卡共同完成一次预填（TP4），再把注意力缓存（KV）和线性状态交给右侧的**解码池（D）**。D 有四个副本分担不同请求（DP4），执行专家层时四卡协作（EP4）。用户看到的回复始终由 D 生成。

## 新增特性

你让 Agent 查 73 号工单，模型发出 `lookup_ticket(73)`。工具返回状态时，客户端会把整段对话再发一次。**这 3,309 个输入 token，模型还要全部重算吗？**

这次只需补算 **141 个**。前面能接着用的 3,168 个 token 叫作**前缀**，剩下要算的部分叫作**后缀**。启动时选 `--profile interactive`，就能让下面四项能力一起工作。

|新增能力|在这次工具调用里做什么|
|---|---|
|**活跃前缀保护**|等工具返回时，把最近使用的缓存页暂留在显存里。保护期限为 90 秒，空间紧张时可提前释放。|
|**Guarded PPD**|D 空闲、前缀可用、后缀够短时，D 直接补算后缀。这样跳过 P 的做法叫旁路。|
|**Mooncake**|会话休眠后，如果显存缺页，D 可以从同机主存读回匹配的快照，校验后继续。|
|**单步 MTP（MTP1）**|生成回复时，先草拟一个候选 token。如果主模型接受它，这一步就能多生成一个 token。|

## 工具返回后，走哪条路？

![三条续轮路径。短续轮满足负载条件时，优先用 D 显存中的前缀，其次从 Mooncake 恢复。繁忙、后缀太长或没有可用前缀时交给 P 预填。最后都由 D 生成。](docs/assets/turn-routing.svg)

同一张工单测了两组，首轮都保存了快照。第二轮都复用了同样长的前缀，回复也都是 `COBALT27`，但取回前缀的方式不同。

|工具返回时|响应头 `X-BW-Route`|本轮完整响应|
|---|---|---:|
|[显存仍有历史](evidence/demo_active.json)|`guarded-ppd`|505.081 ms|
|[休眠后唤醒](evidence/demo_park.json)|`mooncake-restore`|609.851 ms|

活跃会话命中 7 个受保护的显存页，省去了主存读取。休眠会话从 Mooncake 校验读回 138,643,456 字节，随后回收 9 个对象。[输入只多了 49 个 token，为什么要补算 141 个？](docs/architecture.md#为什么要补算-141-个-token)

**D 端增量复用在忙时仍然生效。** 另一组[忙时交接对照](results/agent/stack04/baseline.json)走 `pd-native-output`。P 负责预填，D 复用通过核验的本地页。两条用例中，每次外部补入量都从 1,082 降至 26 个 token，实际搬运字节减少 **27.2%**。

工单示例来自 [live01 的四条非流式请求](evidence/live01.json)。模型发出真实工具调用，由客户端模拟工单系统。表中各有一次续轮观测，计时到完整回复返回，不能用来估算首字分位数或普遍加速比。

## 仓库结构

跟着[示例客户端](examples/stack_agent.py)读一次工具调用，从图的左上角开始。只想复核已有结果，可以直接跳到[离线回放](#不用显卡也能复核)。

![代码框架。客户端把工具结果发给网关，账本选择副本，策略模块初筛。引擎核验缓存后按负载和前缀状态决定如何交接。](docs/assets/repository.svg)

```text
Hygon-InferLab/
├── examples/        客户端与离线回放
├── serving/         八卡服务
│   ├── engine.py    启动两池和网关
│   ├── gateway.py   接入与响应
│   ├── policy.py    路由与交接
│   └── tests/       服务验收
├── control_plane/   负载与旁路条件
├── vllm_patches/    传输与引擎适配
├── evidence/        请求与回放数据
├── results/agent/   八卡验收记录
├── benchmarks/      生成负载与复算
├── tests/           回归测试
├── four/            早期四卡实验
├── eight/           八卡消融与分析
├── scripts/         实验与硬件探针
└── docs/            架构与源码导读
```

当前服务从 [serving/engine.py](serving/engine.py) 启动。[scripts/deploy/](scripts/deploy/) 里保留了早期实验的部署脚本。要定位某一项功能，可以看[源码导读](docs/repository.md)，里面把每项功能对应的实现、测试和实测记录放在一起。

## 不用显卡也能复核

准备好 Git 和 Python 3.10 或更高版本。克隆后，两条 Python 命令只用标准库读取仓库内的记录，无需下载模型或连接推理服务。

```bash
git clone https://github.com/huawanrr/Hygon-InferLab.git
cd Hygon-InferLab
python examples/replay.py
python -m benchmarks.trace_replayer.history
```

第一个 Python 脚本按请求 ID 核对客户端和引擎记录，检查显存页、快照读写、回收与 MTP 计数。可以在输出中找到这两行。

```text
active -> guarded-ppd -> COBALT27
park   -> mooncake-restore -> COBALT27
```

第二个脚本从逐请求时间[重算历史指标](benchmarks/trace_replayer/history.py)，覆盖 10 组长回放和两组短压测。

## 在八卡节点运行

八卡实测使用 BF16，输入和输出合计最多 65,536 个 token。需要海光版 vLLM、相应 DTK 镜像、模型权重、分词器和 Mooncake。先按[运行手册](STACK_RUN.md)准备环境。服务仅监听节点回环地址，示例标签每次启动需更换。

```bash
python -B -m serving.branch --check
python -B -m serving.engine start demo01 \
  --profile interactive
curl -fsS http://127.0.0.1:8102/state
python -B examples/stack_agent.py
python -B examples/stack_agent.py --park
```

接入现有客户端时，使用 `POST /v1/chat/completions`，保持 `X-Session` 与 `cache_salt` 一致，逐轮传回完整的 `messages`。[示例客户端](examples/stack_agent.py)展示了怎样把工具调用和工具结果配对。响应头 `X-BW-Route` 给出路径，`X-BW-Decision` 给出原因。

|启动配置|怎么选|
|---|---|
|`interactive`|低并发工具调用。四项能力全开，网关有 4 个候选名额。|
|`balanced`|解码负载较重。保留保护、旁路和快照，关闭 MTP，8 个候选名额。|
|`core`|基础跨池服务，用于对照和回退。省略 `--profile` 时默认使用，8 个候选名额。|

三种配置都使用八张卡。名额按候选数计算，`n=2` 占两个名额。停止服务前先检查 `/state` 中的 `active`，确认在途请求结束后运行 `python -B -m serving.engine stop demo01`。

## 结果怎么读

- **当前服务**　[stack04 验收](results/agent/stack04/verified.json)通过 35 条正常网关请求，包含 18 条 Agent 用例。另有 3 条直连对照和 4 项故障注入。用例包含工具调用、思考、停止串、流式输出、结构化约束、采样和续轮。[故障注入记录](results/agent/stack04/abort.json)覆盖参数非法、D 拒绝、预留丢失与客户端断开。
- **历史性能实验**　同一批 8 个会话、282 轮输入中，双 TP4 与异构 B1 的达标吞吐分别为 **19.071 和 45.708 token/s**。B1 的全量首字 P95 也从 29.063 秒升至 34.422 秒。该实验使用 P 先出首字的旧链路，[实验报告](docs/experiments.md)说明了它和当前版本的差异。
- **使用边界**　现有证据覆盖受控单机、功能验收与小规模故障注入。当前四项集成配置尚未完成高并发长稳、跨主机容灾或跨并行策略的逐 token 数值等价验证。

仓库保留源码、合成工作负载、筛选过的事件和指标。模型、厂商镜像、第三方安装包、登录凭证与原始进程日志均由运行方自行管理。
