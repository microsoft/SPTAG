# Rust 分布式 SPFresh：故障恢复设计评审

评审版本：[db4f408](https://github.com/microsoft/SPTAG/commit/db4f40812b2ec3d1f8e0025904b4ddd7c0ea65da) ·
[相对 Rust 主线的完整改动](https://github.com/microsoft/SPTAG/compare/a405288ce5ffbb9fbfd38d29746c4acc5d3793eb...db4f40812b2ec3d1f8e0025904b4ddd7c0ea65da) ·
[本轮容错修复](https://github.com/microsoft/SPTAG/compare/1347c998bf9b8b88656bbcf458231cccc8c9e9f5...db4f40812b2ec3d1f8e0025904b4ddd7c0ea65da) ·
[逐步故障矩阵](Distributed-Architecture.md) · [可编辑执行流图](figures/distributed-fault-tolerance.excalidraw)

**建议先审三个问题：旧 Owner 还能不能写，客户端超时后能不能安全重试，结构变更中途崩溃后能不能找回数据。**
这三个问题分别由倒排代际、请求收据和结构日志回答。它们有各自的提交点，TiKV RawKV 不会把它们合成一笔跨键事务。

**评审版本的构建记录：** `db4f408` 的 [GitHub Actions](https://github.com/microsoft/SPTAG/actions/runs/50969472482) 有 5 个 Release 构建任务失败。云端 Rust 1.100.1 将
`AtomicUsize::fetch_update` 标为弃用，`-D warnings` 将其视为错误。该轮云端容器测试未执行；第 6 节的本地数据来自使用 Rust 1.94.1 的 Linux `sdr`。
后续版本统一使用 [Rust 1.100.1](../rust-toolchain.toml)，[WAL 准入计数](../AnnService/Core/SPANN/Distributed/RemotePostingOps.rs#L733) 改用等价的 `try_update`。

## 1. 一条请求经过哪些节点

```mermaid
flowchart LR
    C[客户端] --> D[Dispatcher]
    D -->|选协调节点| W[Worker A]
    D -->|可切换| B[Worker B]
    W -->|本地 Head 选簇| H[候选 Head]
    H -->|查询：批量读任意簇| KV[(共享 TiKV RawKV)]
    H -->|写：A 拥有的簇| A[本地条带锁]
    H -->|写：B 拥有的簇| B
    A -->|代际 CAS| KV
    B -->|接收端 WAL 和代际 CAS| KV
    KV -->|按分片重放 HeadSync| W
    KV -->|按分片重放 HeadSync| B
    D -->|成员变更| R[权威 roster 和租约]
    R --> KV
```

每个 Worker 维护本地 Head 索引，倒排和版本表共享。查询可以在一个 Worker 上完成，不要求向所有节点广播。
写入的协调节点按一致性哈希把目标 Head 分给各自的 Owner。**同一向量写入多个 Head 是检索副本；TiKV 的三个 Raft 副本是存储副本。** 两者的成功条件和故障实验不同。

| 要审的状态 | 权威记录与提交点 | 不能据此推断的事 |
| --- | --- | --- |
| 谁可以接受新写 | `membership/v1/roster` 的 `active`、epoch、槽位及有效租约 | 心跳正常不等于拥有某个 Head |
| 某个倒排最终是什么 | `membership/v2/posting/<layer>/<key>` 的整条记录 CAS | 原始冷倒排不再代表当前内容 |
| 一批插入是否已确认 | `insert/request/<id>` 从 Pending 变为含 VID 列表的 Committed | Pending 不等于未写入；收据也不承诺此后不会被删除 |
| 一个 VID 是否可见 | 水位范围、`v:<layer>:<vid>` 与倒排内版本 | 分配过 VID 不等于已有可检索的副本 |
| Split / Merge 应该撤销还是完成 | `wal/split/v2/<layer>/<src>` 的决定 CAS | 子倒排存在不等于已经发布到拓扑 |
| 节点追到哪个版本 | `hs/v/<shard>` 是已发布上界；本地 Head 和配对的 cut 是重放起点 | `hs/c/<node>/<shard>` 是历史确认，不能证明当前磁盘已应用 |

## 2. G / E：如何阻止已经通过检查的旧写

最小反例：A 已经读到倒排 `X`，在发送最终 CAS 前被暂停。控制面把所有权交给 B，B 尚未改写 `X`。此时按旧**内容**做 CAS 仍能成功，本地超时检查也已经执行完了。

```mermaid
sequenceDiagram
    participant A as 旧 Owner A
    participant K as TiKV
    participant D as 控制面
    participant B as 新 Owner B
    A->>K: 读取 X 和代际 g0
    A->>K: 登记 pending/E/ticket，值为目标键
    A->>K: 复查 active、epoch，并检查本地 grant
    Note over A: 暂停在最终 CAS 之前
    D->>K: CAS roster 到 E+1，active=false
    D->>K: 等旧槽位退租或静默期满，扫描 E 的票据
    D->>K: CAS 轮换 g0 到 g1，保留 X
    D->>B: 经 TiKV 发起本轮就绪挑战
    B->>K: 核对身份和恢复状态，写回挑战值
    D->>K: 收齐回复后 CAS 激活 E+1
    A->>K: 恢复后提交 CAS，期望 X 和 g0
    K-->>A: 代际不匹配，KeyConflict
```

**检查次序是关键。** 先取得旧代际，再登记票据，最后重读 roster。若登记晚于撤权扫描，后续复查会看到 staged 或新 epoch；
若复查发生在 staged 之前，票据已存在，控制面可以使旧比较值失效。若旧写先赢得 CAS，轮换会保留已提交内容。
原本不存在的键也要写入 `COLD` 标记，否则迟到的“仅当不存在才创建”仍能成功。结果不明的写保留票据，供移交处理。

| 断点 | 持久状态与恢复动作 |
| --- | --- |
| 只改 vnodes，地址不变 | Head 归属仍可能改变。所有旧槽位都参与退租或等待，不按地址跳过 |
| 续租 CAS 成功但回包丢失 | 回读本次续租的随机标识；相同端点和序号不足以证明是同一个进程 |
| 目标离线或无法读取恢复状态 | 新 roster 保持 `active=false`，可能暂停写服务。修复目标后以原 `expected_epoch`、相同槽位和 vnodes 重试 |
| 激活成功，随后健康探测失败 | 管理接口仍可能返回 `503`。先读 `/v1/status`，再核对各目标 `/healthz` 的 `worker_index` 与 `grant_epoch`；不能凭 `503` 判定回滚 |
| 存活 Worker 重绑 | 重绑期间健康检查失败；切换本地路由、租约、回调及恢复任务。旧回调需核对绑定与 epoch |

**适用条件：** 需要一致的控制命名空间、线性化单键 CAS、完整前缀扫描及统一升级的读写端。daemon 使用 `wait_for_ready_epoch`；
嵌入式 `wait_and_activate_epoch` 由调用方负责目标就绪。初始 bootstrap 直接创建 active 的第一代。
挑战检查的是槽位、版本元数据、拓扑追平、结构记录和 WAL 可访问性，不能证明待恢复工作已全部清空，也不能阻止目标在回复后宕机。

代码：[读写代际与轮换](../AnnService/Core/SPANN/Distributed/FencedPosting.rs#L31) →
[撤权和激活](../AnnService/Core/SPANN/Distributed/MembershipLease.rs#L382) →
[目标准备](../AnnService/DistributedCluster/ClusterDaemon.rs#L806) →
[激活后检查](../AnnService/DistributedCluster/ClusterDaemon.rs#L1527) →
[热重绑](../AnnService/Core/SPANN/Distributed/WorkerNode.rs#L1189)。

## 3. I / S：客户端丢了回包，应该重试什么

以 `request_id=R`、向量 `[a,b]` 为例。协调节点先绑定整批身份，再为各项绑定 VID。假设 A 已经写入 `a`，B 在写 `b` 时失败：

```mermaid
flowchart TD
    R["请求 R：a、b"] --> ID{"整批收据"}
    ID -->|身份不同| Conflict["409 conflict"]
    ID -->|已提交| Return["返回原 VID 列表"]
    ID -->|新建或恢复 Pending| V["按项绑定或复用 VID"]
    V --> L["本地 Owner 持锁追加"]
    V --> W{"远端准入、epoch 和 WAL 写入确认"}
    W -->|失败| U["本次不确认成功，保留原请求身份"]
    W -->|成功| Apply["远端持锁去重并 Apply"]
    Apply -->|部分失败| P["保留 WAL，等待重放"]
    P --> U
    Apply -->|全部成功并清理 WAL| Ack["远端确认"]
    L --> Barrier{"全部交付及重路由完成"}
    Ack --> Barrier
    Barrier -->|否| U
    Barrier -->|是| Commit["CAS 收据为 Committed，保存 VID 列表"]
    Commit --> Return
```

`R` 绑定数量、维度、元素类型和按顺序编码的客户端 `f32` 值摘要。重试 `[a]`、`[a,b,c]` 或改变内容都会冲突。
同一身份在 Pending 时可继续交付，已提交时直接返回原 VID 列表。`item_keys` 仅绑定单项，与 `request_id` 互斥。
无键插入由 Dispatcher 尝试一次；丢回包后直接重发可能重复插入。清理收据前必须结束重试窗口并排空对应命名空间的在途请求。

**恢复有两个入口。** 接收端按 `wal/rappend-grant/<epoch>/<receiver>/<batch>` 扫描未完成批次；换主后，新 Owner 按当前 Head 归属接管，
用 CAS 从混合批次中移除自己已完成的项。启动后还会周期重试。协调端 `InsertDelivery` 是内存状态，协调进程崩溃且请求尚未到达接收端时，需要客户端重试。
这是可重试交付，允许部分写入先可见；不承诺整批原子可见或每个物理追加只执行一次。

| 客户端看到的结果 | 含义与动作 |
| --- | --- |
| `200 committed` | 插入交付完成。有 `request_id` 时，整批收据已提交 |
| `409 idempotency_conflict` | 身份与原请求不符。不要用同一 ID 提交修改后的批次 |
| `409 lease_fenced` | 刷新路由；检查 `outcome`，区分准入前拒绝与途中失去授权 |
| `502 protocol_error`、`503`、`504` 或断连 | 回包无效或不可得。`unknown` 不能当作未提交；保留原 ID 和整批重试。`rejected` 表示本次在执行前被拒绝 |
| Delete 返回 `404 vector_not_found` | 越界、从未物化的动态预留空洞或已删除。删除经 CAS 写入墓碑，并发删除仅一个成功；墓碑写失败是 `503 storage_error`，前次回包丢失时重复删除的 `404` 不能确定是哪一次完成删除 |

**查询与维护共用的可见性规则。** 当使用分布式版本表且该层开启检查时，先排除删除和版本不匹配的倒排记录，再按 VID 去重。
例如 VID 17 有距离 0 的旧副本和距离 4 的当前副本，正确结果是距离 4。冷库基线 `[0, vi:0)` 读到缺键使用层默认版本，动态区间 `vid >= vi:0` 必须先经 CAS 物化版本键才视为存在；
I/O 错、非法版本字节或批读长度不符都应中止。Split / Merge 在压缩前还要核对持久水位。分布式 Reassign 保持现有版本并增加副本，
避免目标写失败使旧副本一起失效。代价是可能保留额外副本。单机本地版本表沿用原有查询语义。

代码：[整批身份](../AnnService/Core/SPANN/Distributed/InsertIdentity.rs#L40) →
[远端交付](../AnnService/Core/SPANN/Distributed/InsertDelivery.rs#L40) →
[接收端 WAL](../AnnService/Core/SPANN/Distributed/RemotePostingOps.rs#L717) →
[接管旧批次](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L1770)；
[版本读取](../AnnService/Core/Common/TiKVVersionMap.rs#L134)、
[候选过滤](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L5465)、
[添加副本](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L2883)、
[网关重试](../AnnService/DistributedCluster/ClusterDaemon.rs#L1707)。

## 4. P / M / H：结构变更在哪一步不可撤销

`StructuralJournal` 按源 Head 而非 Worker 编号存储。新 Owner 可以按当前归属接管旧任务。最危险的时序是 `decide` 超时：
如果恢复线程看到 `Begin` 就直接删除子簇，迟到的提交仍可能把已撤销的任务标为成功。现在两种决定竞争**同一条 Begin 的精确 CAS**。

```mermaid
stateDiagram-v2
    [*] --> Begin: 记录源和目标镜像
    Begin --> RollingBack: 恢复者先赢得 CAS
    Begin --> BothDone: 准备完成且提交者赢得 CAS
    RollingBack --> RollingBack: I/O 失败或镜像冲突，保留日志
    BothDone --> BothDone: 发布或清理失败，继续向前完成
    RollingBack --> Cleared: 撤销完成
    BothDone --> Cleared: 发布并清理完成
    Cleared --> Begin: 更大的 job_id
```

| 操作 | 决定前 | `BothDone` 之后 |
| --- | --- | --- |
| Split，源退休 | 源保持完整；准备非源子倒排，远端准备不提前发布 Head | 先发布并在本地应用子 Head，再发布旧 Head 的 Delete，按期望值删除源 |
| Split，保留源 | 延后缩小源。例：源为 `AB+`，目标为 `A+` 和 `B` | 先发布 `B`。恢复时若源已变成 `AB+C`，保留追加尾部，CAS 改为 `A+C` |
| Merge | 先把并集写入 Survivor，保留 Loser。若此时回滚，允许 Survivor 留有冗余副本 | 核对并集和 Loser 镜像；先发布并应用 Delete，再条件删除 Loser |

终态 `SJC1(job_id)` 保留每个源的任务编号下界。清理旧任务时，若同一源已进入新任务，精确 CAS 会失败。
遇到无法匹配的镜像，恢复优先保留数据和日志；持续冲突时仍需人工判断，不能假设一定会自动收敛。

**锁和发布解决不同问题。** 远端授予桶租约前先 `try_write` 本地条带；本地写在拿到条带后复查远端租约。
Lock / Unlock 校验 `grant_epoch`，令牌包含持久化的进程代数和序号，`while_granted` 在执行期间固定租约。
结构决定只规定恢复方向；读者看到拓扑还要经过以下步骤：

1. `HeadID % hs/partitions` 选择稳定分片。`hs/p/<shard>` 选定提案，并发发布者先帮助完成已有提案。
2. 准备日志、获胜事件索引、收据和 HSS2 快照。CAS 推进 `hs/v/<shard>` 才发布；调用者核对自己的事件，不能把帮助别人提交当成自己成功。
3. Peer 从本地封存代际的 cut 连续重放。没有配对代际就从 0 开始；日志有缺口时安装快照，无持久目录时投影到内存。TCP 广播只加快追平。

发布按分片排序，**多个分片上的 Add / Delete 对不同 Worker 不保证同时可见**。评审时应区分“数据仍在存储中”“本地已应用拓扑”和“任意节点立即可查”。

代码：[结构状态机](../AnnService/Core/SPANN/Distributed/StructuralJournal.rs#L294)、
[恢复加锁](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L1239)、
[远端租约](../AnnService/Core/SPANN/Distributed/RemoteLeaseTable.rs#L142)、
[Split](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L3354)、
[Merge](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs#L4493)、
[发布提案](../AnnService/Core/SPANN/Distributed/HeadSyncLog.rs#L177)、
[连续重放](../AnnService/Core/SPANN/Distributed/HeadSyncLog.rs#L654)、
[冷启动 SPB1](../AnnService/Core/SPANN/DistributedBase.rs#L280)。

## 5. 九个原始反例：看什么才算修复

独立复现实验从修复前 **0/9** 变为修复后 **9/9**。下表链接到仓库内覆盖相应行为的测试，独立实验不是额外的九个 CI 任务。

| 场景 | 修复前的可观察结果 | 修复后应检查的状态 | 仓库回归入口 |
| --- | --- | --- | --- |
| G2：暂停最终 CAS | 新主读到 `late` | 旧 CAS 返回 `KeyConflict`，原值不变 | [冻结点与读回](../Test/src/DistributedTest.rs#L375) |
| E3：只改 vnodes | 新旧 Owner 都能写 | 新授权有效，旧授权失效 | [同端点移交](../Test/src/DistributedTest.rs#L375) |
| H1：并发发布 | A 返回成功，日志却是 B 的事件 | 获胜事件、版本和收据一致 | [两个发布者](../Test/src/DistributedTest.rs#L1578) |
| P1：Split 读版本失败 | 返回成功，2 条记录变 1 条 | `DiskIOFail`，源倒排逐字节不变 | [版本故障](../Test/src/DistributedTest.rs#L1610) |
| P/M：旧任务清理 | 新日志被删 | 旧清理失败，新任务仍可读 | [过期清理](../AnnService/Core/SPANN/Distributed/StructuralJournal.rs#L488) |
| S2：版本表单独故障 | 查询成功但结果为空，或返回旧副本 | I/O 错向上传递；较近旧副本不能遮住当前副本 | [普通与迭代查询](../Test/src/DistributedTest.rs#L1610) |
| Delete：写墓碑失败 | 返回 404，向量仍存活 | 返回 503；解除故障后原 VID 仍可查 | [C3](../Tools/ci/run_distributed_container_ci.py#L316) |
| H3：冷盘复用远端游标 | 已退休 Head 重现 | 无本地 cut 时重新应用 Delete | [冷重启](../Test/src/DistributedTest.rs#L1610) |
| I6：WAL 写入失败 | 应用了一部分，日志为空 | Apply 调用数为 0；另验部分成功后仍保留 WAL | [接收端单测](../AnnService/Core/SPANN/Distributed/RemotePostingOps.rs#L1024) |

## 6. 证据、复现与尚未验证的边界

| 验证层 | `db4f408` 的结果 | 实际覆盖 |
| --- | --- | --- |
| `sdr` Release | 库内 12、分布式协议 17、故障恢复 9、TiKV I/O 10、SPFresh 12 通过 | 普通故障恢复套件明确忽略真实 TiKV 用例，由单独任务执行 |
| [Docker C1–C5](../Tools/ci/run_distributed_container_ci.py) | 5 阶段通过 | 真实 Dispatcher 和 Worker 进程，模拟 PD/TiKV。含丢 ACK 后跨 Worker 重试、暂停、强杀、空盘扩容、离线目标与重复删除 |
| [真实 TiKV](../Tools/ci/run_real_tikv_ci.sh) | 显式执行 1 个用例并通过 | 1 PD、3 Store；两个 Worker 各写 40 条。对比 Head 集合，分别从当前倒排读回并[逐条比对 80 条载荷](../Test/src/DistributedFaultRecoveryTest.rs#L2708) |
| [GitHub Actions](https://github.com/microsoft/SPTAG/actions/runs/50969472482) | 文档、ASAN、SIFT 证据通过；baseline、3 个 feature matrix 和容器构建失败 | 构建失败的任务没有执行后续用例；合并审查任务跳过 |

C5 在空盘 Worker 上关闭 failover，逐条查验跟踪 VID 是否进入 Top-5。该轮 `0.400 s` 是 `docker stop` **完成后**到重配置成功的时间，不含停机排空，也不是故障切换的延迟上界。

在 Linux、rustup、nightly（含 `rust-src`）和 Docker Compose 可用的环境中，从仓库根目录运行：

```bash
bash Tools/ci/run_local_ci.sh --suite quick
bash Tools/ci/run_local_ci.sh --suite distributed
bash Tools/ci/run_local_ci.sh --suite distributed-containers
bash Tools/ci/run_local_ci.sh --suite distributed-tikv
bash Tools/ci/run_local_ci.sh --suite asan
```

[评审版本的 SIFT10M 同机报告](https://github.com/microsoft/SPTAG/blob/db4f40812b2ec3d1f8e0025904b4ddd7c0ea65da/ci-evidence/sift10m-fileio/ab-summary.md) 对比 `a405288` 与 `db4f408`，测的是**单机 FILEIO 回归**。下表为基线 → 候选，召回指标是 Recall@5。工具链升级后的数据见[当前报告](../ci-evidence/sift10m-fileio/ab-summary.md)。

| 层数 | Recall@5 | 平均延迟 ms | P95 ms | QPS | 插入 vec/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 95.83% → 95.83% | 5.548 → 5.533 | 6.644 → 6.701 | 5,720 → 5,717 | 6,082 → 6,049 |
| 2 | 95.19% → 95.19% | 10.316 → 10.335 | 11.807 → 11.816 | 3,062 → 3,057 | 1,664 → 1,650 |

### 建议评审时明确的取舍

- **一致性：** 倒排代际栅栏覆盖经租约包装的倒排写。版本墓碑、请求收据、结构日志与 HeadSync 分别更新。需要整批不可分割、跨节点立即读到最新拓扑的业务不能直接依赖当前协议。
- **可用性：** 目标离线时保留 staged，优先阻止新旧授权重叠。若需要自动撤销失败的重配置，必须另行定义恢复协议。真实 Raft Leader 切换、丢失多数派及跨主机网络分区仍需独立实验。
- **升级和回退：** 读写端需一起切换到代际覆盖层。旧读端绕过覆盖层会读到过期冷数据；旧锁报文缺少 epoch。已有新写后，直接回退旧二进制不能恢复当前逻辑视图。
- **成本：** 覆盖层保存完整倒排，冷读可能多一次请求，写入新增票据和授权检查。结构事件收据和任务终态也占用空间。还需实测分布式吞吐、尾延迟、存储增长和积压 WAL 接管耗时。
