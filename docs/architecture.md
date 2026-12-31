# 一条工具调用怎样经过八张卡

[项目首页](../README.md) · [仓库与源码](repository.md) · [客户端接入](../STACK_RUN.md) · [八卡验收](../STACK_RESULTS.md) · [离线复核](verification.md)

用户问「73 号工单现在是什么状态？」模型先请求调用 `lookup_ticket(73)`。客户端查询工单系统，把结果交还给模型，模型才回答 `COBALT27`。**一次问答经过了两次模型请求**，第二次仍然携带完整对话。下面沿着[这两轮实测记录](../evidence/live01.json)看系统如何避免重复计算。

## 八卡如何分工

![单机八卡。网关连接 TP4 预填池和 DP4 加 EP4 解码池。两池各自保护显存页，D 可向同机的 Mooncake 写入快照并读回。](assets/architecture.svg)

- **网关**接收消息，先按聊天模板把文字、工具描述和角色标记转成 token。账本记录每个会话上次分给了哪个解码副本，下一次尽量送回同一个副本。
- **预填池（P）** 让四张卡分担同一次矩阵运算，并行处理长提示。通过 HIP IPC，同机的解码进程可以接收缺失的注意力缓存（KV）和线性状态。
- **解码池（D）** 有四个副本，每个副本称为一个 rank。不同请求可分给不同副本，计算专家层时四张卡再协作。具体哪一段历史仍可用，由接到这条请求的副本核对。

## 首轮怎样生成工具调用

[示例客户端](../examples/stack_agent.py)把同一个会话标识放入请求头 `X-Session` 和请求体 `cache_salt`。首轮消息中附有工具的说明和参数格式。等模型给出函数名与参数，客户端才执行工具。

1. **渲染消息。** [网关](../serving/gateway.py)请后端按聊天模板渲染，得到 3,260 个 token。先检查[提示加生成上限](../serving/protocol.py)是否超过上下文容量。
2. **选择副本。** [会话账本](../serving/ledger.py)检查健康状态、冷请求数、候选数和在途 token 预算，再选池与 D 副本。同一会话同时只接受一个在途请求。
3. **并行预填。** [网关构造 P 请求](../serving/policy.py)，只送入前 3,259 个提示 token。`interactive` 用实际末 token 约束衔接位置，通过 `draft_witness` 记录是否一致。
4. **交接缓存。** [连接器](../serving/stack_connector.py)先核对 D 能复用的块，再通过 [HIP IPC](../vllm_patches/bridge_async.py)发送缺失的注意力数据和所需线性状态。完成导入后释放 P 的票据，P 就能回收这批页。
5. **生成工具调用。** D 处理最后一个提示 token，给出函数名 `lookup_ticket` 和参数 `{"ticket":73}`。用户可见的采样、工具解析、思考、停止串和结构化约束都留在 D 端处理。

这里的 P 端输出只用于衔接。旧实验中 `first` 会让 P 先发送用户可见的首 token，那条链路有独立的[性能记录](experiments.md)。多候选、提示打分等特殊输入由 [native_reason](../serving/protocol.py) 选取后端原生路径。

## 为什么要补算 141 个 token

客户端保留原来的 `messages`，先追加模型的 `assistant.tool_calls`，再追加工具结果。工具消息里的 `tool_call_id` 指向上一步的调用。两次请求使用相同的 `X-Session` 和相同的 `cache_salt`，这样服务才能找到并核对原来的前缀。

![首轮输入 3,260 个 token，末尾 92 个位于完整页边界之外。续轮共 3,309 个，复用 3,168 个，需要补算 141 个。](assets/prefix-window.svg)

首轮和续轮的输入长度只差 **49**。为什么 D 还要算 **141** 个 token？关键在于缓存的边界。

1. **先找复用位置。** D 每隔 1,056 个 token 才有一个完整的恢复边界。这次核验通过三段，合计 `3 × 1,056 = 3,168` 个 token。
2. **再看边界之后还有多少。** 首轮共 3,260 个 token，末尾有 `3,260 − 3,168 = 92` 个落在边界之外。第二轮渲染后共 3,309 个，输入净增 49 个。于是后缀长 `3,309 − 3,168 = 92 + 49 = 141`。

这里的 49 是两次完整提示的长度差，包含工具调用、工具回复及模板变化。真正决定工作量的是本轮长度和**最后一个通过核验的边界**。如果改写了早期对话，能复用的部分还会缩短。

**为什么三段前缀占了七个物理页？** 1,056 衡量每段包含多少个 token。注意力数据和线性状态分组存放，同一段前缀可能要取多个组里的页才能恢复。记录里的 `protected_return.matched` 统计命中的物理页数，不能直接乘以 1,056。

## 前缀在哪里，谁来算后缀

![满足负载和长度条件时，先查显存，再查主存。其余情况交给 P，最后在 D 生成和验证候选。](assets/turn-routing.svg)

[示例客户端](../examples/stack_agent.py)用同一段工单对话演示前两条路。回放里的 `active` 是场景名，该组请求用默认的 `auto` 策略。第三条来自单独的忙时用例。可以直接按响应头 `X-BW-Route` 和 `X-BW-Decision` 查下面的记录。

|路由与原因|实际发生的事|
|---|---|
|`guarded-ppd` · `resident`|[显存命中](../evidence/demo_active.json)。两轮都用 `auto`。首轮也写入了快照，但 D 仍持有可用的完整前缀，因此直接算 141 个 token，跳过 P 和主存读回。|
|`mooncake-restore` · `archive`|[休眠唤醒](../evidence/demo_park.json)。首轮用 `park` 归档后移出 7 个 D 页。第二轮用 `wake`，从同机主存恢复 3,168 个 token 的状态，再算 141 个。|
|`pd-native-output` · `busy`|[池内已有解码请求](../results/agent/stack04/same.jsonl)。网关不让 D 接手额外的预填。P 并行处理提示，再把缺少的状态交给 D。|

**怎么确认快照已从主存读回？** `X-BW-Local: 3168` 在前两例中都出现，它给出选中的前缀长度。`X-BW-Archive: requested` 只表示请求保存。要区分命中来源，可以复制响应头中的 `X-BW-Request`，到 [live01 事件记录](../evidence/live01.json)中找对应的 `tid`。

- **保存**看首轮的 `store_put` 和 `tier_commit.success`。两组都成功。
- **显存复用**看续轮的 `protected_return.matched`。活跃组命中 7 个物理页，没有 `store_get`。
- **主存恢复**看续轮的 `store_get.verified` 和 `agent_restore.ok`。休眠组校验读回 138,643,456 字节，读回环节耗时 140.897 ms，整次续轮耗时 609.851 ms。随后 `tier_gc.remaining` 归零，9 个对象都已回收。

### 谁决定能不能跳过 P

1. [policy](../serving/policy.py) 先筛掉无会话、无温历史、显式关闭、正在申请归档、池中已有在途工作和明显过长的请求。估算命中只用于减少无效探测。短会话也可以保持 rank 亲和，账本不会凭空给它记一页命中。
2. [StackDecodeScheduler](../serving/stack_scheduler.py) 在调度时检查本 rank 是否繁忙。默认要求块池压力低于 85%，最近解码步耗时的衰减估计低于 42 ms。实测前缀至少覆盖提示的 75%，新增后缀为 1–1,024 个 token。阈值来自 [OnlinePPD](../control_plane/router_ppd.py)。
3. 本地状态优先。缺少完整状态时，[snapshot](../serving/stack_connector.py) 检查归档提交、占用、身份、实际增量和存储标记。只有注意力页、没有对应线性状态时，仍需 P 提供末状态。
4. 若 D 已发起探测却不能旁路，它通过 `agent_decision` 返回拒绝理由，挂起当前请求，等待 P 交接。网关沿用该 D 请求，避免为一次未命中再次提交生成。[未命中记录](../results/agent/stack04/miss.audit.json)覆盖标记不可用和超预算两种情况。

### 忙时回到 P，还能少搬多少数据

[同副本](../results/agent/stack04/same.jsonl)和[不同副本](../results/agent/stack04/overlap.jsonl)两组测试各保持一条流式请求在途，再发一条 3,195 个 token 的续轮。最后一个提示 token 留给 D，因此 P 到 D 需要交接的范围是前 3,194 个 token。

|每次交接|早期版本 `stack02`|当前版本 `stack04`|
|---|---:|---:|
|D 已确认可用|2,112 token|3,168 token|
|从 P 补入|1,082 token|26 token|
|实际搬运|90,204,736 字节|65,671,744 字节|

[复用检查](../serving/reuse.py)核对块身份、内容和后继 token 后，多确认了 1,056 个 token 的状态。这样 `3,194 − 3,168 = 26`。仍要传输按页组织的数据和线性末状态，所以实际字节数减少 **27.2%**。这是[两组同输入的交接对照](../results/agent/stack04/baseline.json)，两个版本还存在其他差异，不能把这个比例换算成端到端加速比。

## 前缀保留多久，MTP 怎样复用

**等工具返回时，哪些页会留在显存里？** [ProtectedPrefixes](../serving/retention.py) 按内容和物理页身份筛选后调用 `pool.touch` 持有引用。两池各有 10% 页数预算，期限 90 秒。续轮到达、预算紧张、重置或后续调度发现到期时释放。普通续轮不会只因为需要保护就强拆快照边界。

**什么时候写 Mooncake？** 默认 `auto` 可以给带工具的长冷请求申请归档。显式 `park` 会在保存成功后尝试移出符合条件且已无引用的 D 页。P 的页边界为 528，D 为 1,056。[boundary.choose](../vllm_patches/boundary.py) 仅为实际需要写入检查点的请求申请额外切分。已有共享引用的页保持可用。

**快照可以留多久？** [AgentCatalog](../serving/archive.py) 跟踪快照所属会话、占用与到期时间，目录用量预算为本地容量的 80%，有效期为 1,800 秒。恢复成功的快照按一次性消费回收，未使用的快照可能被替换或淘汰。主存快照随服务生命周期存在，不承担跨重启的数据持久化。

**MTP1 和三条路有什么关系？** 不论前缀来自哪条路，D 都负责生成最终回复。启用 MTP1 后，每步可以多提出一个候选 token，主模型验证通过才采用。工单示例里，两组会话各提出 17 个候选，均被接受。计数包含每组的首轮和续轮。小样本只能证明功能生效，不能预估其他任务的接受率。

草稿模型也要使用正确的历史。[Coverage](../vllm_patches/mtp_pages.py) 记录块身份、哈希和后继 token。[witnessed_suffix](../serving/reuse.py) 只有在实际缓存和这些证明仍一致时才扩展可复用长度。物理块重用、历史分叉或证明缺失会缩短复用范围。`interactive` 在部署时启用单步 MTP，`balanced` 在部署时关闭它。

## 进程、启动检查和故障处理

|位置|负责的状态与检查方式|
|---|---|
|网关 `8102`|同机两个 worker，默认共用 SQLite WAL。会话、预留、健康和恢复探测在账本中更新。查看 `/state` 的 `profile`、`retry`、`active`、`epoch` 和能力字段。|
|P `8100`|0–3 号卡组成一个 TP4 实例，冷请求默认按最多 1,584 token 分块。看 `P_in`、`P_batch`、`P_out` 和 `release`。|
|D `8101`|4–7 号卡组成四个 TP1 副本。DP4 分担请求，EP4 协作执行专家层，PLE 表跨卡分片。[进程检查](../serving/tests/record.py)核对设备、进程归属和命令行。|
|主存|四个 D rank 各挂载 2 GiB，NUMA 节点依次为 2、2、5、5，每个 rank 配有 192 MiB 中转区。[启动证明](../serving/readiness.py)核对同一次启动的 PLE、Store 和 MTP 记录。|

[启动器](../serving/engine.py)通过 [branch](../serving/branch.py) 检查厂商 vLLM 的接口结构，在进程私有目录生成适配分支。不同镜像仍需重验。旧实验的 `vllm_patches/sitecustomize.py` 只属于历史路径，启动服务时不要把该子目录直接放入 `PYTHONPATH`。

网关将单次请求失败与实例重启分开记录。连续失败会触发摘流，恢复需要实际生成探测。检测到后端实例标识变化后，旧亲和信息才失效。P 已发布、D 尚未接手时，网关可取消票据。D 接管后由当前所有者完成释放，防止重复归还。具体状态迁移见 [Ticket.cancel](../serving/tickets.py) 和 [4 条故障记录](../results/agent/stack04/abort.json)。

默认 SQLite 账本使用系统时间判断健康期限和租约。部署节点应保持时钟稳定。多机容灾、跨节点快照、外网身份校验都不在此次单机验收范围内。
