# MiniServe 规格（SPEC）

状态：v0.5，已按三轮独立审计补齐 P0 并清理新旧矛盾条款，待用户审。已拍板范围：真实小 Transformer、epoll 网络层进 v1、项目名 MiniServe、可视化在基准之后。

本文只写可验证的合同：类型与所有权、输入输出、状态变化、单步时序、坏输入、错误语义、不变量和实验口径。背景、论文出处、开发节奏和对外表述不写入本文。

## 0. 全局约定与配置

### 0.1 并发与确定性

- 核心（Scheduler、BlockManager、Engine、Sampler、EventLog）只由一个核心线程调用；网络线程只能通过有界队列提交命令和接收输出，不得直接调用核心对象。
- 功能模式下，相同配置、权重、随机种子和命令序列必须产生相同 token 序列、状态迁移和事件顺序。基准模式按墙钟投递到达，调度结果允许随机器负载变化，确定性只保证单请求贪心输出不变；墙钟不参与单步内部决策。
- 失败操作保持原状态不变，除非条款明确写出副作用。所有批量分配必须先检查容量再提交，禁止半分配后靠调用方清理。

### 0.2 错误模型

核心 API 不抛异常跨模块，使用 `Result<T, Error>`。错误枚举固定为：

```text
InvalidArgument, InvalidState, NotFound, AlreadyFinished,
OutOfBlocks, QueueFull, IoError, ConfigError
```

构造期配置错误返回 `ConfigError` 且不产生对象；运行期坏输入返回 `InvalidArgument`；对终态请求重复取消返回 `AlreadyFinished`，不重复释放资源。

### 0.3 配置合同

```cpp
struct ModelConfig {
  int vocab_size = 256;       // 字节级 token，0..255；EOS 固定为 0
  int d_model = 256;
  int num_layers = 4;
  int num_heads = 4;          // head_dim = d_model / num_heads，必须整除
  int max_positions = 1536;
};
struct ServeConfig {
  int block_tokens = 16;      // 允许 4/8/16/32
  int num_blocks = 1024;      // 物理块总数
  int max_prompt_tokens = 1024;
  int max_new_tokens = 512;
  int max_running_sequences = 64;
  int max_branches_per_request = 8;
  double logits_abs_tol = 1e-5;
  double logits_rel_tol = 1e-5;
  uint64_t seed = 42;
  enum class KvLayout { Contiguous, Paged } kv_layout = KvLayout::Paged;
  enum class SchedMode { Static, Iteration } sched_mode = SchedMode::Iteration;
  bool prefix_sharing = true;
  bool benchmark_mode = false;  // 强制生成长度、忽略 EOS 提前结束
  int max_batch_tokens = 4096;  // 每步输入 token 总预算
};
```

校验规则：所有尺寸为正；`max_prompt_tokens + max_new_tokens <= max_positions`；`num_blocks * block_tokens` 及 KV 字节数计算不得溢出 `size_t`；非法配置构造失败。权重文件必须带头部（magic、版本、上述维度、张量字节数、校验和），任一不匹配或截断均为 `ConfigError`，不得进入可服务状态。

## 1. 类型、所有权与模块边界

### 1.1 所有权表（P0-1）

| 对象 | 所有者 | 其他模块如何访问 |
|---|---|---|
| `Request`（用户请求、分支聚合、输出回调） | Scheduler | 网络层只持有 RequestId |
| `Sequence`（一条生成分支、token 历史、状态、块表） | Scheduler | Engine 只接收只读 `SequenceView` |
| `BlockTable`（逻辑块号→BlockId 数组） | Sequence 本身 | BlockManager 不保存块表，只处理 BlockId |
| 物理块、引用计数、前缀索引、KV 存储 | BlockManager | Engine 通过 `KvBlockView` 读写指定块 |
| 模型权重 | Engine | 只读；mmap 或内存加载不改变合同 |
| 事件日志 | EventLog | 核心写入；指标与可视化只读消费 |

- 一个 Request 含 1..`max_branches_per_request` 个 Sequence（并行采样分支）。Request 在全部 Sequence 进入终态后完成；任一分支取消只取消该分支，整请求取消取消全部分支。
- Sequence 的块表只由 Scheduler 修改；BlockManager 只增减引用计数和维护前缀索引；Engine 不得 retain/release、不得改块表。
- 批次描述符 `Batch` 由 Scheduler 每步构造，含若干 `BatchItem{sequence_id, phase, input_tokens, position_offset, kv_len_before, block_table_snapshot}`。Engine 返回 `StepOutput{sequence_id, logits}`，Sampler 返回所选 token；Scheduler 是唯一把 token 写回 Sequence 历史和状态机的一方。

### 1.2 依赖方向

```text
Network -> CommandQueue -> Scheduler -> BlockManager
                              |  \-> Engine -> KvBlockView(BlockManager)
                              |  \-> Sampler
                              \-> EventLog
OutputQueue <- Scheduler
```

Engine 依赖 BlockManager 提供的块视图接口，不依赖 Scheduler；BlockManager 不依赖 Scheduler/Engine；网络层不依赖 BlockManager/Engine。

## 2. BlockManager 与 KV 存储

### 2.1 物理存储（P0-6）

- BlockManager 构造时一次性分配 KV 存储：`[num_blocks][num_layers][2][block_tokens][num_heads][head_dim]` 的 float32 连续数组。BlockId 是槽位号；块被释放后槽位可复用，旧句柄失效由所有权纪律保证，误用旧 BlockId 属调用方 bug，测试以引用计数不变量兜底。
- `block_view(block, layer)` 返回该块该层 K/V 的可写 span；调用方只能在 Scheduler 授权的步内使用，不得跨步保存指针。
- 连续布局基线不使用 BlockManager：每 Sequence 预留 `max_prompt+max_new` 的连续 KV，准入时按整段预留计费。两种布局共用同一套算子，差异只在 KV 寻址函数：连续布局按位置偏移，分页布局经块表 gather。布局由启动配置 `kv_layout = contiguous|paged` 决定，运行中不可切换。

### 2.2 分配与引用计数

- `allocate()`：有空闲块则返回 BlockId、引用计数置 1；无空闲块时先尝试淘汰前缀缓存（见 2.3），仍无则返回 `OutOfBlocks` 且状态不变。
- `retain(block)` / `release(block)`：前置条件是块当前已分配。计数归零且不在前缀索引中时回空闲池；计数归零但在前缀索引中时转为纯缓存块（见 2.3）。对空闲/未知块操作返回 `InvalidArgument`，状态不变。
- 引用计数构成：每个 Sequence 块表中的每个条目计 1；前缀索引对每个登记块计 1（缓存引用）。不存在其他引用来源。BlockManager 另维护 `seq_refs`（Sequence 引用数）与 `in_index` 布尔，COW 判定看 `seq_refs > 1`，不靠总计数猜来源；总引用计数 = seq_refs + (in_index ? 1 : 0)，此式进不变量断言。
- 父哈希碰撞：索引条目保存完整 token 前缀的校验哈希链（每块保存父块校验值），lookup 时逐级比对；校验不一致视为未命中。接受 64 位哈希的残余碰撞概率并在报告中明示，不宣称绝对不可能误命中。
- LRU 更新时机：lookup 命中与 register 成功时更新为最近使用；淘汰只选 seq_refs==0 的纯缓存块。
- 分支 done 在该分支进入终态时立即发送，不等全部分支结束；Request TERMINAL 只表示聚合完成。

### 2.3 前缀缓存生命周期（P0-4）

- 前缀缓存是持久缓存：块登记后由索引持有 1 个缓存引用，Sequence 全部释放后块仍可被后续请求命中，直到被淘汰。
- 键为 `(parent_hash, tokens)`，`tokens` 必须是完整一块；半块登记/查询返回 `InvalidArgument`。根父哈希固定为常量 `ROOT_HASH`；`block_hash = H(parent_hash, tokens)`，H 为 64 位 FNV-1a 或等价确定性哈希；索引同时保存 token 序列用于碰撞校验，哈希相同但 token 不同视为未命中。
- `lookup(parent_hash, tokens)`：命中返回 BlockId 并 retain（调用方获得 1 个引用）；未命中状态不变。
- `register(parent_hash, tokens, block)`：块必须已写满且内容与 tokens 对应。顺序写死：
  - 键不存在：先 `in_index=true`（索引引用建立，总计数+1），调用方 seq_refs 不变；返回 block。
  - 键已存在（已有块 E）：先 retain(E) 使 seq_refs(E)+1，再把调用方块表条目由 block 改为 E，最后 release(block)；返回 E。任何中间状态引用计数不归零、块表不指向已释放块。此顺序进测试。
- 淘汰：`allocate()` 无空闲块时，按 LRU 淘汰纯缓存块（引用计数==1 且仅索引引用），释放其缓存引用并移出索引；被 Sequence 引用的块永不淘汰。淘汰次数与命中/未命中次数必须计数并写事件。
- 关闭前缀共享的配置下，不登记、不查询，块计数归零即回空闲池。

### 2.4 COW 与分叉（P0-5）

- `fork` 语义在 Scheduler 层：子 Sequence 复制父的 token 历史与块表，对每个块 retain；父子此后独立完成/取消，互不影响。
- 写入规则：Sequence 追加 token 前，若目标尾块 seq_refs >1（被其他 Sequence 共享；索引引用不算写入冲突），必须先 COW：分配新块、复制整块 KV、原块 release、新块引用计数 1、块表条目替换、COW 计数加 1 并写事件。无空闲块时返回 `OutOfBlocks`，原共享关系不变，由 Scheduler 走抢占流程。
- 共享满块只读，追加进入下一新块，不触发 COW。
- 若尾块仅被本 Sequence 与前缀索引引用（计数==2 且一块已满），追加发生在下一块，无冲突；未满块永不登记进索引，因此不存在“与缓存共享未满尾块”的情况。
- 入口：提交请求时 `branches = n` 创建 n 个共享 prompt 的 Sequence；基准负载用此入口触发 COW，COW 次数必须出现在指标中，次数为 0 时不得宣称验证了 COW。

### 2.5 不变量

- 空闲块 + 已分配块 = `num_blocks`；已分配块含纯缓存块。
- 引用计数之和 = 全部 Sequence 块表条目数 + 前缀索引条目数。
- 索引中的块都是满块，键包含完整父前缀；同 token 不同父哈希永不命中。
- 共享块在 COW 前内容不变；所有 Sequence 释放且缓存清空后空闲块回到初始值。

## 3. Scheduler 与单步协议

### 3.1 提交与取消

```cpp
struct SubmitRequest {
  vector<uint8_t> prompt;       // 1..max_prompt_tokens
  int max_new_tokens;           // 1..配置上限
  int branches = 1;             // 1..max_branches_per_request
  SamplingParams sampling;      // temperature=0 为贪心；>0 用 seed 派生随机流
};
submit(req) -> Result<RequestId>
cancel(request_id) -> Result<void>   // 终态返回 AlreadyFinished
```

坏输入在入口拒绝且不分配任何块。RequestId 由 Scheduler 单调分配，进程内不复用。

### 3.2 状态机

```text
WAITING -> PREFILL -> DECODE -> FINISHED
WAITING/PREFILL/DECODE -> CANCELLED
PREFILL/DECODE -> PREEMPTED -> WAITING
```

状态只在调度步边界迁移；取消命令在步边界生效，正在执行的 Engine 计算不被打断，该步产出的 token 若请求已被取消则丢弃且不发送。

### 3.3 准入规则（P0-3）

- 准入只预留 prompt 所需块：先逐块 lookup 前缀，命中块直接引用，未命中块数 = 需新分配数；空闲块（含可淘汰纯缓存块）足够且运行 Sequence 数未达上限时才准入，否则留在 WAITING，lookup 增加的引用必须全部回滚。
- 不预留生成长度。decode 扩块失败时走抢占（3.5），这是分页并发收益的来源，必须在实验报告中明示此口径。
- 连续布局准入按 `max_prompt+max_new` 整段预留计费，与分页口径差异本身就是被测变量，报告必须同时给出两种口径的预算等价换算（相同总 KV 字节）。
- 等待队列 FCFS；队首因块不足无法准入时，后到请求不得越过（防饥饿），除非队首请求本身超过块池总容量——此类请求在提交时即以 `InvalidArgument` 拒绝（prompt 块数 > num_blocks）。
- 静态调度模式：同一批全部 Sequence 终态前不补入新请求；已完成 Sequence 的块在整批结束时才释放（复刻旧系统槽位浪费），此行为只在静态模式生效并写入事件。

### 3.4 单步时序（P0-2）

每步严格按以下顺序，事件序号与此一致：

1. 处理命令队列中的提交/取消（取消先于准入判定）。
2. 准入：按 3.3 从 WAITING 补入（迭代模式每步可补；静态模式仅整批空闲时成批补入，批大小上限为 `max_running_sequences`）。
3. 组批：PREFILL 的 Sequence 输入为 prompt[prefill_start..]（见 3.7）；DECODE 的 Sequence 输入为上一步采样 token。同一批可混合 prefill 与 decode；线性层拍平全部输入 token，attention 按 Sequence 经各自块表计算（selective batching）。
4. 扩块准备：为每个将写入新位置的 Sequence 确保可写尾块（必要时 COW 或分配新块）；任一失败则按 3.5 抢占后重试本步组批，不执行半批计算。
5. Engine 计算：写入新 K/V，输出每个 Sequence 的 logits。
6. Sampler 采样：贪心取 argmax（并列取最小 token）；温度采样用 `seed` 与 SequenceId、步号派生的确定性随机流。
7. 写回：采样 token 追加到 Sequence 历史，生成计数加 1；prefill 步采样出的首 token 计入 `max_new_tokens`。
8. 登记前缀：本步写满的块按 2.3 登记（仅分页+共享开启时）。
9. 完成判定：采样 token 为 EOS(0) 或生成计数达到上限 → FINISHED；EOS token 本身不写入 KV 历史、不发送给客户端，只发送结束事件。完成时 release 全部块引用（静态模式延迟到整批结束，见 3.3）。
10. 输出：非 EOS token 按 Sequence 顺序写入输出队列；已取消请求的 token 丢弃。

### 3.5 抢占（P0-8）

- 触发点：仅当 decode 扩块或 COW 分配失败，且淘汰纯缓存块后仍无空闲块。
- 受害者：运行中 Sequence 里到达最晚者（同批取 SequenceId 最大者），但不得抢占本步正在扩块的 Sequence 本身；若只剩它自己，则它等待下一步（不自抢占），并记录一次 `stall` 事件。
- 抢占动作：release 受害者全部块引用，状态置 PREEMPTED 后回 WAITING 队首之后的位置（保留原到达序，排在未准入新请求之前）；已生成 token 保留在历史中。
- 恢复：重新准入时对 prompt+已生成 token 全量重算 prefill（recompute），重算 token 数 = 历史长度，计入指标；前缀命中可抵扣其中满块部分。
- 等价要求：贪心采样下，被抢占恢复的 Sequence 最终输出必须与未抢占时一致；此条进测试。
- 防饥饿：同一 Sequence 被抢占次数达到 3 次后获得保护，不再被选为受害者，直到它完成或取消；若全部运行 Sequence 受保护，扩块者 stall。

### 3.6 模块协同状态机

系统不是一台状态机，而是五台状态机在步边界对齐。任何模块不得绕过步边界直接改另一模块的状态。

**Sequence**（Scheduler 拥有）：

```text
WAITING --准入成功--> PREFILL --首步完成--> DECODE --EOS/达上限--> FINISHED
WAITING/PREFILL/DECODE --取消生效--> CANCELLED
PREFILL/DECODE --被抢占--> PREEMPTED --立即--> WAITING（保留历史与原到达序）
DECODE --扩块失败且无可抢占者--> DECODE（stall，本步不进批次）
```

**Request**（Scheduler 拥有，聚合分支）：

```text
OPEN --收到取消命令--> CANCEL_PENDING --步边界处理--> CLOSING
OPEN/CLOSING --全部分支终态--> TERMINAL
```

取消只置 `CANCEL_PENDING`，不立即释放块；步边界统一迁移分支到 CANCELLED 并释放，避免与正在执行的 Engine 计算竞态。`done` 事件在每分支进入终态时立即发送，每分支恰好一次。

**连接**（网络层拥有）：

```text
READING --请求完整且合法--> QUEUED --核心受理--> STREAMING
STREAMING --done 发完--> DRAINING --写缓冲清空--> CLOSED
任意状态 --断开/EPIPE/协议错误--> CLOSED（同时向核心提交取消）
STREAMING --输出队列满--> STREAMING（核心暂停该 Request 生成，连接状态不变）
```

**物理块**（BlockManager 拥有，状态由引用计数与索引派生，不单独存状态字段）：

```text
FREE --allocate--> IN_USE(refcount=1)
IN_USE --retain--> SHARED(refcount>1)
SHARED --release--> IN_USE 或 CACHED（仅剩索引引用）
IN_USE --release 且已登记--> CACHED(refcount=1，仅索引)
IN_USE --release 且未登记--> FREE
CACHED --lookup 命中--> SHARED（索引引用+Sequence 引用）
CACHED --LRU 淘汰--> FREE
SHARED 尾块 --COW--> 原块 refcount-1，新块 IN_USE
```

**核心步**（Scheduler 驱动，一步是一个事务）：

```text
IDLE --有命令或运行 Sequence--> PREPARE（处理命令、准入、组批、扩块/COW）
PREPARE --扩块失败--> PREPARE（抢占受害者后重试；无可抢占者则相关 Sequence stall，其余照常）
PREPARE --批次就绪--> COMPUTE（Engine 写 KV、Sampler 采样；此阶段不迁移状态、不释放块）
COMPUTE --logits 正常--> COMMIT（写回历史、登记前缀、完成判定、释放、输出、写事件）
COMMIT --> IDLE
```

事务边界：PREPARE 失败必须回滚本步新增引用（准入 lookup 回滚、半分配禁止）；COMPUTE 一旦开始写 KV 就不可回滚，Engine 内部错误按不变量破坏处理（见第 9 节）；COMMIT 可能失败（前缀重复登记、日志写失败），处理规则见 3.7，输出队列满在 PREPARE 以暂停生成规避。


### 3.7 全前缀命中、分叉时点与长度口径（P0-A）

三个长度分开记，禁止混用：

- `history_len`：已确定 token 数 = prompt 长度 + 已采样生成 token 数。
- `kv_len`：KV 已写入的位置数。prefill 后 `kv_len = prompt_len`；decode 步输入上一步采样 token 并写入其位置，步后 `kv_len = history_len`。采样刚产生、尚未作为输入的 token 只进 history、不进 KV；EOS 与达到上限的最后一个 token 永不写 KV。
- `generated_count`：已采样 token 数，含 EOS 与最后一个上限 token。

前缀命中长度 `cached_len` 为命中的满块 token 总数。实际 prefill 起点 `prefill_start = min(cached_len, prompt_len - 1)`：即使 prompt 全部命中，也只读重算最后一个 prompt token 以产生首 logits：该位置的 K/V 已在共享缓存块中，Engine 不得写入，attention 读取已有 KV 完成计算。禁止覆写共享块。Engine 输入为 `prompt[prefill_start..]`，位置偏移为 `prefill_start`。

多分支时点：先建一个父 Sequence 完成准入与 prefill 计算，得到首 logits 后、采样前 fork 出其余分支；每分支用各自派生随机流从同一首 logits 采样。prompt 只算一次。fork 后各分支共享全部 prompt 块；prompt 尾块未满时，分支首次 decode 写入触发 COW；prompt 恰好块对齐时尾块已满，追加进新块、不触发 COW——COW 基准负载必须使用非块对齐 prompt，并在报告中明示。

恢复语义（P0-B）：被抢占时 `history_len = kv_len + 1`（多出的是已采样待输入 token；若抢占发生在 prefill 步则 history_len=prompt_len、kv_len 未满）。恢复步为 PREFILL：重算输入为 history 中前 `kv_len_at_preempt` 个 token（即已写过 KV 的部分），位置偏移按前缀命中规则；重算完成后进入 DECODE，下一步以待输入 token 为 decode 输入。恢复准入需求块数按 `ceil(kv_len_at_preempt / block_tokens)` 减前缀命中块数计算。重算 token 数 = 实际输入长度。fork 后分支计入 `max_running_sequences`：准入父 Sequence 时按 branches 预留运行名额，名额不足则整请求等待。多分支请求准入按一份 prompt 计费（fork 前只有一个父 Sequence），fork 本身不分配新块，只 retain。

PREPARE 确定性重试算法（P0-B）：扩块需求按 SequenceId 升序逐个满足；每满足失败一次，先淘汰纯缓存块，仍不足则抢占一个受害者（到达最晚、非本步扩块者、未受保护）后重试同一需求；受害者集合每抢占一个缩小一个，算法必然终止。若无受害者可选，该扩块者退出本批并 stall，其余 Sequence 照常组批。静态模式禁止抢占：静态准入按 prompt+max_new 全长预留块，运行中永不扩块失败。

取消可靠投递（P0-C）：取消不走普通命令队列。提交命令携带 `shared_ptr<CancelToken>`（内含原子标志），网络层连接与核心 Request 共同持有，任一方释放不影响另一方；终态后断开置位无副作用。请求尚在命令队列未被受理时断开：网络层置位后核心在受理时先查标志，已置位则不创建 Request、直接丢弃。核心步边界扫描运行中 Request 的标志。输出队列总容量 = 248 个 token 事件 + branches 个 done 预留槽位（branches<=8，总上限 256）；取消时先清该 Request 未发 token 事件，再入队 done(cancelled)，保证 done 必达。重复取消由网络层依据连接状态本地返回，不依赖核心返回值。

COMMIT 失败处理（P0-D）：PREPARE 阶段预留本步最大输出事件数（批次 Sequence 数 + 可能 done 数）与日志缓冲空间；日志环形缓冲容量固定 64MiB，单步事件数上限为批次 Sequence 数*8+64，预留不足时本步不执行、先落盘排空；前缀登记的重复键处理在 COMMIT 内按 2.3 执行并写事件，顺序固定为先登记后释放完成块。日志采用预分配环形缓冲加批量写；写失败时已提交状态不回滚，核心 fail-stop 并在 stderr 报告最后成功落盘的事件序号，报告必须标注日志不完整、该轮基准作废。

## 4. Engine 与 Sampler

- Engine 输入 `Batch`，输出每 Sequence 的 logits（vocab_size 维 float）。输入 token 位置由历史长度推导，位置编码不得依赖批次组成。
- 同一 Sequence 在连续/分页布局、共享/不共享、静态/迭代调度、抢占/未抢占下，贪心输出必须逐 token 一致；logits 差异容差为配置的 abs/rel 1e-5。
- Engine 不得修改批次外块，不得 retain/release，不得保存跨步指针。
- Sampler 是纯函数：输入 logits、SamplingParams、派生随机数，输出 token；不持有状态。温度采样随机流由 `hash(seed, sequence_id, generated_count)` 派生，多分支互不影响、与批次组成无关。

### 4.1 模型结构与权重布局（P0-E）

固定结构，换结构等于换规格版本：

- Pre-norm Transformer：每层 `x += Attn(RMSNorm(x))`，`x += MLP(RMSNorm(x))`；末尾 RMSNorm 后接 LM head。RMSNorm eps=1e-5，无 bias。
- 位置编码 RoPE，theta=10000，作用于 Q/K 的相邻维度对。
- Attention 缩放 `1/sqrt(head_dim)`，因果掩码；Q/K/V/O 投影无 bias。
- MLP 为 SwiGLU，中间维度 `ffn_dim = 2 * d_model`（配置固定，不单独可调）。
- 词表嵌入与 LM head 不共享权重。token 0 在 prompt 中是合法字节；只有生成采样到 0 时才解释为 EOS。
- 权重文件布局：头部（magic `MSRV`、版本 1、ModelConfig、张量总字节数、CRC32）后依次为 token_emb、每层（attn_norm、wq、wk、wv、wo、mlp_norm、w_gate、w_up、w_down）、final_norm、lm_head，全部 float32 行优先。任一长度或校验不符为 ConfigError。
- `BatchItem` 字段：`sequence_id, phase, input_tokens, position_offset, kv_len_before, block_table_snapshot`。prefill 的 position_offset=prefill_start；decode 的 position_offset=kv_len_before，输入恰为 1 个 token。
- `KvBlockView` 形状：`k`、`v` 各为 `[block_tokens][num_heads][head_dim]` 的 span；Engine 只能写本步输入位置对应的槽位，只能读 `kv_len` 范围内的位置。

## 5. 网络层（P0-7）

### 5.1 接口

```text
POST /generate
Content-Type: application/json
{"prompt_b64": "prompt 字节的 base64", "max_new_tokens": 128,
 "branches": 1, "temperature": 0}
-> 200 text/event-stream
event: token
data: {"branch":0,"token":123}
event: done
data: {"branch":0,"reason":"eos|max_tokens|cancelled"}
GET /health -> 200 {"status":"ok"}
```

- 畸形 JSON/字段越界返回 400；请求体超过 64KiB 返回 413；未知路径 404；方法不符 405。错误响应不创建 Request。
- 每连接同时只处理一个生成请求；不支持 keep-alive 复用生成连接，`done` 后关闭连接。health 连接可复用。

### 5.2 队列与背压

- 命令队列容量 1024，满时新提交返回 503，不创建 Request。输出队列按连接计，上限 256 个待发事件；达到上限时核心暂停为该 Request 生成新 token（该 Request 的 Sequence 本步不进批次），不阻塞其他请求，不丢弃已生成 token。
- 网络线程用 eventfd 唤醒核心、核心用 eventfd 唤醒网络线程；核心步循环在无命令且无运行 Sequence 时阻塞等待。
- 取消线性化点：取消命令被核心在步边界处理的那一刻。此前已写入输出队列的 token 可以发送，此后不得再生成或入队该 Request 的 token；`done(cancelled)` 只发送一次。
- 客户端断开（EPOLLRDHUP/写错误 EPIPE）等价于提交取消；连接关闭后其输出队列直接丢弃。部分写入必须保留未发字节续发，不得截断 SSE 事件。
- 慢客户端只影响自己的 Request；核心不得因单个连接的写阻塞而停步。

## 6. 事件日志（P0-10）

每条事件为一行 JSON，必填字段：

```json
{"seq": 123, "ts_ns": 456, "step": 7, "type": "block_alloc",
 "request_id": 1, "sequence_id": 2, "block_id": 9,
 "logical_block": 3, "refcount": 2, "history_len": 49}
```

- `seq` 全局单调递增，`ts_ns` 为单调时钟，`step` 为调度步号；不适用字段省略，不得填假值。
- 事件类型固定集合：`submit, admit, state, prefill, decode_step, token, finish, cancel, preempt, stall, block_alloc, block_release, prefix_hit, prefix_miss, prefix_register, prefix_evict, cow, batch`。
- `batch` 事件记录本步成员 SequenceId 列表与各自 phase；`token` 事件记录 token 值与分支号。
- 日志首行是 `config` 元数据：全部 ServeConfig、ModelConfig、布局、调度模式、种子。指标与可视化只能由日志+首行配置复算；复算不出的指标不得出现在报告中。
- 日志写入失败（磁盘满等）时核心停止接受新请求并报错退出，不静默丢事件继续跑基准。

## 7. 实验口径（P0-9）

四组消融的唯一差异：

| 配置 | 调度 | KV 布局 | 前缀共享 |
|---|---|---|---|
| A 基线 | static | contiguous | 关 |
| B | iteration | contiguous | 关 |
| C | iteration | paged | 关 |
| D | iteration | paged | 开 |

- 其余全部相同：模型权重、种子、块大小（分页组）、总 KV 字节预算、max_running_sequences、采样参数（贪心）、负载轨迹文件。
- 负载轨迹由负载发生器预生成为文件：每请求到达墙钟偏移（ms）、prompt token、目标生成长度；回放按墙钟投递，不按步投递，避免慢配置获得更低真实到达率。基准模式以 `max_new_tokens` 强制长度：采样到 EOS 时不结束、该 token 作为普通 token 进入下一步输入且不计入发送，报告中明示此语义差异。
- KV 预算等价：总 KV 字节 `B = num_blocks * block_tokens * num_layers * 2 * num_heads * head_dim * 4`。分页组块池即 num_blocks；连续组每 Sequence 预留 `(max_prompt+max_new)` 位置，最大并发槽位 = floor(B / 单 Sequence 预留字节)。两组 B 必须相等，换算写入报告。
- 每步输入 token 总数不超过 `max_batch_tokens`，四组相同；prefill 超预算时整请求延后（不做分块 prefill），延后次数计数。
- 浪费率在每步 COMMIT 后采样，按步时长加权平均；同时报告峰值浪费率。
- 指标定义：吞吐 = 总生成 token / 墙钟秒；TTFT = 首 token 事件 ts - submit ts；TPOT = 相邻 token 事件间隔；报告 p50/p99。KV 浪费率 = 1 - (实际历史 token 占用的块内位置 / 已分配块总位置)，由日志复算；最大并发 = 运行 Sequence 数峰值；另报抢占次数、重算 token、COW 次数、前缀命中率、调度步耗时占比（步内非 Engine 时间 / 步总时间）。
- 每组预热 1 轮、正式跑 5 轮取中位数；机器、编译选项、负载文件哈希写入报告。哪组没测出预期趋势就如实写并分析，不改口径重跑到好看为止。

## 8. 测试划分

- **边界类**：prompt 长度 1/上限、恰好写满一块、满块后首 token、块池恰好耗尽、最后空闲块用于 COW、branches 上限。
- **共享类**：相同完整前缀命中、同块不同前文不命中、半块不共享、顺序到达命中持久缓存、缓存淘汰后未命中、共享尾块分叉 COW、满块共享不 COW、重复登记临时块释放。
- **生命周期类**：完成/取消/重复取消/抢占恢复输出等价/客户端断开释放/慢客户端只停自己。
- **坏输入类**：零块大小、超容量 prompt、重复释放、未知 BlockId、畸形 JSON、超大请求体、权重截断。
- **等价类**：连续 vs 分页、共享 vs 不共享、静态 vs 迭代、抢占 vs 未抢占，贪心输出逐 token 一致。
- **压力类**：长尾输出、共享长前缀、多分支分叉、块池持续耗尽与恢复、命令队列打满。
- **日志类**：仅凭日志复算全部指标，与核心内部计数一致。

每条规格条款至少对应一个测试；没有测试覆盖的机制不得写进项目结论。

## 9. 故障应对矩阵

原则：能局部恢复的局部恢复并计数；状态可能已污染的 fail-stop，不带病继续。所有故障必须写事件或错误响应，禁止静默吞掉。

| 故障 | 检测点 | 应对 | 状态与资源 | 对客户端 |
|---|---|---|---|---|
| 配置/权重非法、截断、校验和不符 | 启动构造期 | 拒绝启动，退出码非零 | 不产生对象、不监听端口 | 无服务 |
| prompt 空/超限、branches 越界、prompt 块数超过块池 | 提交入口 | `InvalidArgument` 拒绝 | 不创建 Request、不分配块 | HTTP 400 |
| 畸形 JSON、超大请求体、未知路径 | 网络层读请求 | 拒绝并关闭或按 HTTP 语义响应 | 不进命令队列 | 400/413/404/405 |
| 命令队列满 | 网络层提交 | 拒绝新请求 | 不创建 Request | HTTP 503，可重试 |
| 准入块不足 | PREPARE 准入 | 留在 WAITING，回滚 lookup 引用 | 块计数不变，队首阻塞防饥饿 | 继续等待，无错误 |
| decode 扩块/COW 无块 | PREPARE 扩块 | 先淘汰纯缓存块，仍不足则抢占最晚到达者后重试 | 受害者回 WAITING 并保留历史；重算计数 | 受害者延迟增加，不报错 |
| 无可抢占者（只剩自己或全受保护） | PREPARE 扩块 | stall 本步，下步重试 | 不自抢占、不丢历史 | 延迟增加 |
| 重复取消、取消已终态请求 | 步边界处理命令 | 返回 `AlreadyFinished` | 不重复释放块 | done 只发一次 |
| 客户端断开/EPIPE | 网络层 epoll/写失败 | 等价提交取消，丢弃该连接输出队列 | 步边界释放全部块 | 连接关闭 |
| 慢客户端输出队列满 | PREPARE 组批前检查 | 暂停该 Request 生成 | 不丢 token、不阻塞其他请求 | 流变慢，恢复后继续 |
| 前缀哈希碰撞 | lookup 校验 token | 视为未命中 | 不引用错误块 | 无感知 |
| 重复登记同一前缀键 | register | 保留已有块，调用方释放临时块改用已有 | 引用计数守恒 | 无感知 |
| Engine 输出 NaN/Inf、维度断言失败 | COMPUTE 后校验 | fail-stop：停接受新请求，dump 配置/步号/批次成员，退出码非零 | KV 可能已部分写入，不尝试恢复 | 连接断开 |
| 引用计数/块守恒不变量破坏 | 每步 COMMIT 后断言（调试与基准模式均开） | fail-stop，同上并 dump 块表与计数 | 不带病继续跑出假数据 | 连接断开 |
| 事件日志写入失败 | 写事件时 | 停接受新请求并报错退出 | 不静默丢事件 | 连接断开 |
| 收到 SIGTERM/SIGINT | 信号处理置标志，核心步边界检查 | 停止接受新请求，取消 WAITING，当前步 COMMIT 后释放全部块并退出 | 无块泄漏，日志完整收尾 | 已连接客户端收到 cancelled 或断开 |

未覆盖并明确不做：进程崩溃后的请求恢复、权重热更新、跨机故障转移。v1 是单机实验系统，崩溃即重启，靠日志复盘，不做持久化恢复。
