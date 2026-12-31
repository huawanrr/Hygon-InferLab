# 一条工具续轮怎样经过八张卡

[项目首页](../README.md) · [客户端接入](../STACK_RUN.md) · [离线复核](verification.md)

一条带工具的 Chat Completions 请求有两个容易混淆的问题。**它上次在哪张卡上运行？那张卡现在还持有可用的前缀吗？** 网关从会话记录回答第一个问题，解码调度器检查物理页和状态后回答第二个问题。两个判断之间，页面可能已经被别的请求占用。

![网关、预填池、解码池和两层存储的关系](assets/architecture.svg)

## 1　先看首轮

[工具示例](../examples/stack_agent.py)请模型查询 73 号工单。客户端为本次会话生成一个标识，把它放入 `X-Session` 和 `cache_salt`。模拟工单系统只接收模型输出的函数名和参数，工具结果在第二轮才写入消息。

|步骤|本轮发生的事|从这里进入代码|
|---|---|---|
|渲染|网关请后端按真实聊天模板渲染。首轮长提示得到 3,260 个 token。先检查提示加生成上限，再申请资源|[Gateway.forward](../serving/gateway.py) · [context_limit](../serving/protocol.py)|
|准入|账本核对健康状态、冷请求数、候选数和在途 token 预算，选池和 D rank。相同会话只允许一个请求占用预留|[Ledger.reserve](../serving/ledger.py)|
|预填|P 端接收前 3,259 个提示 token。`interactive` 用实际末 token 约束衔接位置，记录 `draft_witness`|[Exchange.prompt](../serving/policy.py) · [prefill](../serving/protocol.py)|
|交接|D 端先找能复用的块。缺失的注意力数据及所需线性状态经 HIP IPC 送到目标 rank。导入完成后释放 P 的票据|[StackConnector](../serving/stack_connector.py) · [异步搬运](../vllm_patches/bridge_async.py)|
|生成|D 端处理最后一个提示 token，继续采样，生成 `lookup_ticket({"ticket":73})`。工具解析、思考、停止串和结构化约束一直由同一生成端维护|[Exchange.run](../serving/policy.py) · [网关转发](../serving/gateway.py)|

这里的 P 端输出只用于衔接。旧实验中 `first` 会让 P 先发送用户可见的首 token，那条链路有独立的[性能记录](experiments.md)。多候选、提示打分等特殊输入由 [native_reason](../serving/protocol.py) 选取后端原生路径。

## 2　再看同一条工具回复

客户端把 `assistant.tool_calls` 和带对应 `tool_call_id` 的 `tool` 消息追加到对话。模板渲染出 3,309 个 token。D 端完整页的边界间隔为 1,056 个 token，本次确认能复用三段，共 3,168 个 token。

|网关返回的路径|要满足什么|还需要做什么|
|---|---|---|
|`guarded-ppd`|解码端已有完整、可用的历史状态|在本地算剩余的 141 个 token，再生成回答|
|`mooncake-restore`|显存中缺少完整前缀，同会话、同 rank 的主存快照通过核验|将快照恢复到 D，校验后算 141 个 token|
|`pd-native-output`|负载忙、后缀太长、历史被改写或快照条件不满足|P 做预填。D 仍可复用已经确认的注意力页，避免整段重传|

**为什么会有三段逻辑前缀，却命中了七个物理页？** 这里的 1,056 描述的是 token 轴上的边界。注意力和线性状态由不同的 KV 组承载，一个可恢复前缀需要多个组一起成立。工具示例中 `protected_return.matched` 统计的是 D 上被命中的物理页数，不能用 7 × 1,056 反推提示长度。

### 谁决定能不能旁路

1. [policy](../serving/policy.py) 先筛掉无会话、无温历史、显式关闭、正在申请归档、池中已有在途工作和明显过长的请求。估算命中只用于减少无效探测。短会话也可以保持 rank 亲和，账本不会凭空给它记一页命中。
2. [StackDecodeScheduler](../serving/stack_scheduler.py) 在调度时检查本 rank 是否繁忙。默认要求块池压力低于 85%，最近解码步耗时的衰减估计低于 42 ms。实测前缀至少覆盖提示的 75%，新增后缀为 1–1,024 个 token。阈值来自 [OnlinePPD](../control_plane/router_ppd.py)。
3. 本地状态优先。缺少完整状态时，[snapshot](../serving/stack_connector.py) 检查归档提交、占用、身份、实际增量和存储标记。只有注意力页、没有对应线性状态时，仍需 P 提供末状态。
4. 若 D 已发起探测却不能旁路，它通过 `agent_decision` 返回拒绝理由，挂起当前请求，等待 P 交接。网关沿用该 D 请求，避免为一次未命中再次提交生成。[未命中记录](../results/agent/stack04/miss.audit.json)覆盖标记不可用和超预算两种情况。

## 3　同一个前缀的生命周期

**活跃时。** [ProtectedPrefixes](../serving/retention.py) 按内容和物理页身份筛选后调用 `pool.touch` 持有引用。两池各有 10% 页数预算，期限 90 秒。续轮到达、预算紧张、重置或后续调度发现到期时释放。普通续轮不会只因为需要保护就强拆快照边界。

**休眠时。** 默认 `auto` 可以给带工具的长冷请求申请归档。显式 `park` 会在保存成功后尝试移出符合条件且已无引用的 D 页。P 的页边界为 528，D 为 1,056。[boundary.choose](../vllm_patches/boundary.py) 仅为实际需要写入检查点的请求申请额外切分。已有共享引用的页保持可用。

**唤醒时。** [AgentCatalog](../serving/archive.py) 跟踪快照所属会话、占用与到期时间，目录用量预算为本地容量的 80%，有效期为 1,800 秒。示例中 `store_get` 读回 138,643,456 字节。`agent_restore.ok` 证实恢复成功，随后 `tier_gc.remaining` 为 0。只看归档申请头、预取次数或写入字节，都无法证明恢复发生过。主存快照随服务生命周期存在，不承担跨重启的数据持久化。

**MTP 页是否能继续用。** [Coverage](../vllm_patches/mtp_pages.py) 记录块身份、哈希和后继 token。[witnessed_suffix](../serving/reuse.py) 只有在实际缓存和这些证明仍一致时才扩展可复用长度。物理块重用、历史分叉或证明缺失会缩短复用范围。`interactive` 在部署时启用单步 MTP，`balanced` 在部署时关闭它。

## 4　进程、启动证明和故障处理

|位置|负责的状态|检查方式|
|---|---|---|
|网关 `8102`|同机两个 worker，默认共用 SQLite WAL。会话、预留、健康和恢复探测在账本中更新|查看 `/state` 的 `profile`、`retry`、`active`、`epoch` 和能力字段|
|P `8100`|0–3 号卡组成一个 TP4 实例，冷请求默认按最多 1,584 token 分块|看 `P_in`、`P_batch`、`P_out` 和 `release`|
|D `8101`|4–7 号卡组成四个 TP1 副本。DP4 分担请求，EP4 协作执行专家层，PLE 表跨卡分片|[进程检查](../serving/tests/record.py)核对设备、进程归属和命令行|
|主存|四个 D rank 各挂载 2 GiB，NUMA 节点依次为 2、2、5、5，每个 rank 配有 192 MiB 中转区|[启动证明](../serving/readiness.py)核对同一次启动的 PLE、Store 和 MTP 记录|

[启动器](../serving/engine.py)通过 [branch](../serving/branch.py) 检查厂商 vLLM 的接口结构，在进程私有目录生成适配分支。不同镜像仍需重验。旧实验的 `vllm_patches/sitecustomize.py` 只属于历史路径，启动服务时不要把该子目录直接放入 `PYTHONPATH`。

网关将单次请求失败与实例重启分开记录。连续失败会触发摘流，恢复需要实际生成探测。检测到后端实例标识变化后，旧亲和信息才失效。P 已发布、D 尚未接手时，网关可取消票据。D 接管后由当前所有者完成释放，防止重复归还。具体状态迁移见 [Ticket.cancel](../serving/tickets.py) 和 [4 条故障记录](../results/agent/stack04/abort.json)。

默认 SQLite 账本使用系统时间判断健康期限和租约。部署节点应保持时钟稳定。多机容灾、跨节点快照、外网身份校验都不在此次单机验收范围内。
