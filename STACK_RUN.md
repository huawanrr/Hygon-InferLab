# 海光八卡 Agent 服务运行手册

`interactive` 把 Mooncake 分层缓存、带保护条件的短后缀旁路、活跃前缀保护和单步 MTP 放在同一套 Chat Completions 服务里。0–3 号卡组成 TP4 预填池，4–7 号卡组成 TP1 × DP4 + EP4 解码池。模型为 `Qwen4-35B-A3B`，BF16，输入与输出共用 65,536 个 token 的上下文预算。实测范围见[验证报告](STACK_RESULTS.md)。

## 先看一条真实请求

在有权限的节点内使用 `http://127.0.0.1:8102/v1`。下列两组对话各只发两次 Chat 请求。示例在本地模拟工单工具的返回值，模型负责生成函数调用、解析工具结果并作答。均不调用外部工单系统。

```bash
curl -fsS http://127.0.0.1:8102/state
python -B examples/stack_agent.py
python -B examples/stack_agent.py --park
```

第一组保持会话活跃，第二组保存快照后再唤醒。空闲且命中缓存时，第二轮分别显示 `guarded-ppd` 和 `mooncake-restore`，示例答案均为 `COBALT27`。压力高或可用前缀不足时，退回 `pd-native-output` 是正常的调度选择。运行示例需要已启动的引擎，不属于离线验收。

### 接入现有客户端

- 每轮传回完整 `messages`，包括真实的 `assistant.tool_calls` 和带相同 `tool_call_id` 的 `tool` 消息。在请求头传稳定的 `X-Session`。服务端以模型名、`cache_salt` 和会话标识建立亲和，默认同会话只允许一条在途请求。建议为不同租户设置不同的不可猜测盐值，同一会话的盐值保持不变。
- `X-BW-Cache` 与 `X-BW-PPD` 均为可选请求头。没有会话标识时仍能用模型，跳过会话级归档、保护和旁路。同一请求的采样、思考、工具解析、停止串和结构化约束由 D 端原生处理。P 处理提示中除最后一个 token 以外的输入，MTP 模式下还要证实预测的衔接 token 与实际末 token 相同。
- `n>1`、提示打分等特殊请求在后端原生处理，路由名为 `native`。不在这种请求上申请 `park` 或 `wake`。网关不接受客户端直接提供内部 KV 票据、数据并行 rank 或模型执行参数。

|请求头|实际行为|
|---|---|
|`X-BW-Cache: auto`|默认保护有标识的会话。有工具、未禁用工具调用、非温续轮、提示超过 1,056 token 时申请保存一份快照。普通对话不会每轮写盘。|
|`X-BW-Cache: active`|保护当前前缀，允许在合法命中下旁路或恢复，不要求新增快照。|
|`X-BW-Cache: park`|超过一页时显式申请归档。提交成功后，D 尝试归还仅属于该快照且已无引用的缓存页。共享页仍可命中。|
|`X-BW-Cache: wake`|先检查本地完整前缀，再按会话和内容核验快照。两者都不可用时由 P 处理。|
|`X-BW-Cache: off`|退出会话级保护、分层存取与旁路。引擎的普通前缀缓存与部署时选定的 MTP 模式仍然有效。|
|`X-BW-PPD: off`|单次禁止 D 端旁路和分层恢复，保留常规跨池增量交接。|

响应头 `X-BW-Stack` 给出配置，`X-BW-Route` 给出所选路径，`X-BW-Decision` 说明原因。`X-BW-Local` 是调度探测确认的前缀长度，`X-BW-Estimated-Prefix` 是网关估算。`X-BW-Archive: requested` 仅说明申请了归档。核算成功率时按 `X-BW-Request` 对照 `8100.log`、`8101.log` 的 `BW_TRACE`，保存看 `store_put` 和成功的 `tier_commit`，恢复看 `store_get.verified` 和 `agent_restore.ok`，回收看 `tier_gc.remaining`。

## 缓存为什么能复用

1. 只有会话亲和成立、网关观察到池中没有其他在途请求、后缀长度可能满足要求时，网关才让 D 先做判断。同一个 D 请求可继续等待 P，避免未命中时创建两次生成。D 还会检查本 rank 忙闲、解码步耗时与物理页压力。
2. D 直接处理后缀需要满足四个条件。实测前缀覆盖率至少 75%，真实后缀不超过 1,024 token，块池压力低于 85%，最近解码步耗时的衰减估计低于 42 ms。仅有注意力页且没有对应线性状态时，D 仍需要 P 提供末状态。预算按 token 计算。
3. 保护中的前缀在 P、D 各自的块池中持有真实引用，预算为各自物理页数的 10%，保护时间 90 秒。收到下一轮、到期、重置缓存或可用页紧张时释放。到期清理由下一次调度触发。保护不会要求普通续轮强拆 1,056 token 的检查点。
4. 归档按快照边界保存完整页、线性状态与必要的注意力数据。每个 D rank 绑定 2 GiB 主存和 192 MiB 中转区，节点顺序为 2、2、5、5。交接与读回使用独立流，只有确认目标页没有在途引用时才省去计算流依赖。异步保存仍需等本条请求的归档确认，可能增加它的首字等待。
5. 快照按同一会话、同一 D rank 和相同前缀匹配。MTP 额外核验下一 token。接收端只在校验成功后发布可复用页。物理页换代、下一 token 不同或证明不完整时退回较短的已确认前缀。恢复成功的快照按一次性消费回收，未采用的快照保留到替换或淘汰。每个目录最多 128 条，按本地注册容量的 80% 触发旧快照淘汰，保留当前写入和受保护的读回。30 分钟超时在后续请求到达时检查，存储租约可能让实际释放晚几秒。
6. 低并发使用原生 MTP1。普通交接使用单 token 图，草稿验证可用双 token 图，混合批次允许回退。吞吐型部署可在启动时改用 `balanced`，避免高并发下每步维护草稿缓存的负担。

## 启动与回退

|配置|卡数|默认网关额度|能力|
|---|---|---|---|
|`interactive`|8|4 个候选名额|全部四项，D 端原生 MTP1，按低并发部署|
|`balanced`|8|8 个候选名额|相同的存储、保护和短后缀策略，P/D 均关闭 MTP|
|`core`|8|8 个候选名额|保留原 Agent 跨池能力，作为回退路径。省略 `--profile` 时使用此档。|

三档在一台八卡机上按顺序切换。四个候选名额并不等于四张卡。`n=2` 的请求占两个名额。部署共用网关端口 8102 和内部引擎端口 8100、8101。等待在途请求结束后才切换，重启会失去内存快照、会话状态和缓存。网关健康检查会核对后端实际配置。启动凭据由 D 端各个 rank 单独原子发布，启动器检查同次启动的进程身份、分片、挂载和 MTP 宽度后开放入口。

### 在原节点重新启动

在项目根目录运行。示例标签只可使用一次。`status` 和 `stop` 需要使用实际启动标签。执行 `stop` 前核对 `/state` 中的活动请求数。停服不会关闭云实例。

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -B -m serving.engine start demo01 --profile interactive
python -B -m serving.engine status demo01
curl -fsS http://127.0.0.1:8102/health
curl -fsS http://127.0.0.1:8102/state
```

```bash
python -B -m serving.engine stop demo01
python -B -m serving.engine start demo02 --profile balanced
```

回退到最初的 Agent 部署可在同样的停服流程后换用 `--profile core`。原始 Agent 交付包另行保存。服务入口只绑定回环地址，适用于受控单机。这里没有对公网开放端口或启用多租户网关认证。

### 从新解压目录部署

依赖海光 BW1000 八卡、同机 HIP peer 访问、Linux、同版本 DTK/vLLM 镜像、足够的共享内存和上述 NUMA 拓扑。用 `--model` 指定含 `tokenizer-compat` 的模型目录，默认路径为 `/dev/shm/models/qwen4-35b-a3b`。该路径在重启后需要重新准备。模型、镜像、编译缓存和第三方安装包没有打入源码包。

节点原有离线 wheel 分别装入 `results/agent/deps/parser` 和 `results/agent/deps/store`。在新目录部署时，从有权使用的镜像或存储准备相同依赖。原节点已经安装过。示例中的 `WHEELS` 指向这两个安装包所在的目录。

```bash
python -B -m pip install --no-index --no-compile --no-deps --target results/agent/deps/parser "$WHEELS"/mistral_common-1.12.0-py3-none-any.whl
python -B -m pip install --no-index --no-compile --no-deps --target results/agent/deps/store "$WHEELS"/mooncake_transfer_engine-0.3.14+dtk2604.2612171607.g14bf71-cp310-cp310-manylinux_2_35_x86_64.whl
python -B -m serving.branch --check
```

仅当镜像已有其他依赖并验证兼容时使用 `--no-deps`。此镜像的 NumPy 1.24.3 低于解析器依赖声明的 1.25 下限，已验证的是 Qwen 的使用路径。不要把 `vllm_patches` 子目录本身加入 `PYTHONPATH`。启动器为 P/D 各生成进程私有的适配目录，不改镜像中的 vLLM 文件。适配目录只在已加载 CUDA 专用分配器时走它的资源清理逻辑。

## 如何复核

在干净解压目录中先做离线检查。需要 Python 3.10 以上及项目的测试依赖。只有最后一组命令需要模型和八卡。

```bash
python -B -m serving.tests.integrity
python -B -m pytest -q -p no:cacheprovider serving/tests
python -B -m serving.tests.verify_stack stack04
```

真卡复核请使用新的启动标签和专用测试服务，不要对有其他用户流量的服务做故障注入。以下命令要求该服务刚启动且没有其他流量，每个结果文件只写一次。

```bash
set -e
TAG=demo01
python -B -m serving.smoke "$TAG" probe
python -B -m serving.tests.stack_probe "$TAG"
python -B -m serving.tests.stack_tools "$TAG"
python -B -m serving.tests.stack_miss "$TAG"
python -B -m serving.tests.live_fault "$TAG"
python -B -m serving.tests.stack_overlap "$TAG" --rank 2
python -B -m serving.tests.stack_overlap "$TAG" --rank 1 --same --out same
for part in tools output pages; do python -B -m serving.smoke "$TAG" "$part"; done
python -B -m serving.tests.stack_live "$TAG"
python -B -m serving.tests.verify_stack "$TAG" --write
```
