# Rust 分布式 SPFresh：容错协议、千机扩展与 213M 多机验证评审

对应分支：`users/zhangt/distributed-fault-tolerance`（PR #487） ·
[逐步故障矩阵与英文架构说明](Distributed-Architecture.md) ·
[可编辑执行流图](figures/distributed-fault-tolerance.excalidraw) ·
[单机 SIFT10M 同机回归证据](../ci-evidence/sift10m-fileio/ab-summary.md)

**建议优先审四个核心问题：旧 Owner 还能不能写、客户端超时后能不能安全重试、结构变更中途崩溃会不会丢数据、以及规模扩到百亿向量/千台机器时控制面和数据面会不会产生单点瓶颈。**
前三个问题分别由**倒排代际栅栏**、**幂等请求收据**和**结构化日志**回答（TiKV RawKV 不提供跨键事务，各协议通过单键线性化 CAS 与确定性重放收敛）；第四个问题通过**16 分片 8B 纪元围栏**、**3-RTT 合批写入**、**`BatchCommands` 多路复用**、**无状态多活网关 + 二进制协议**以及**选主自动自愈 Watchdog** 闭环。

---

## 1. 请求路径与权威状态表

```mermaid
flowchart LR
    C[客户端 JSON / 二进制 SPBS·SPBI] --> G1[主 Dispatcher + Watchdog]
    C --> G2[无状态副网关 --stateless-gateway]
    G1 -->|二进制转发 / 按纪元零延迟同步| W[Worker A]
    G2 -->|二进制转发 / 按纪元零延迟同步| B[Worker B]
    W -->|本地内存 Head 选簇| H[候选 Head]
    H -->|查询：BatchCommands 并发流式读| KV[(共享 TiKV RawKV)]
    H -->|写：A 拥有的簇 LocalAppendCoalescer| A[本地条带锁 + 3-RTT 代际 CAS]
    H -->|写：B 拥有的簇 InsertDelivery 流水线| B
    A --> KV
    B -->|接收端 BatchAppendWAL + 代际 CAS| KV
    KV -->|按分片重放 HeadSync + 本地封存代际| W
    KV -->|按分片重放 HeadSync + 本地封存代际| B
    G1 <-->|membership/v2/controller_lease 选主| KV
    G2 <-->|主控宕机自动接管选主| KV
```

每个 Worker 在内存中维护全量 `HeadIndex`（如 2.13 亿 `256D Int8` 的 5% Head 仅占 ~3–4 GB），倒排与版本表共享在 TiKV RawKV 中。任意单台 Worker 均可独立完成一次完整查询（无需跨机 Scatter-Gather 扇出）；写入协调节点按一致性哈希将目标 Head 分发给对应 Owner。**同一向量写入多个 Head 是检索副本；TiKV 的 Raft 副本是存储副本。**

| 要审的状态 | 权威记录与提交点 | 不能据此推断的事 |
| --- | --- | --- |
| 谁可以接受新写 | `membership/v1/roster`、`s/00..0f/membership/v2/ef`（16 分片 8B 纪元围栏）及槽位租约 | TCP 心跳正常不等于拥有某个 Head 的合法写授权 |
| 某个倒排最终是什么 | 统一分片键 `s/<hex>/p/<layer>/<head>`（或覆盖层 `membership/v2/posting/<layer>/<key>`）的代际 CAS | 启用覆盖层后，原始未封装冷键不再代表最新内容 |
| 无状态副网关的路由表 | `membership/v2/http_endpoints/<epoch>`（在新纪元激活**之前**先行写入） | 不依赖旧纪元残留端点或后台轮询延迟 |
| 谁负责自动摘除与重入环 | `membership/v2/controller_lease`（单调序号 CAS 选主，免时钟偏斜）+ `desired_topology` | 多网关并存时只有唯一获胜 Leader 允许发起自动扩缩容 |
| 一批插入是否已确认 | `insert/request/<id>` 从 `Pending` CAS 为含完整 VID 列表的 `Committed`（跨 JSON/二进制共享 SHA-256 摘要） | `Pending` 不等于未写入；超时后必须带原 `request_id` 与原批次重试 |
| 一个 VID 是否可见 | 水位 `vi:0`/`vc:0`/`vm:0`、`s/<hex>/v:<layer>:<vid:010>` 与倒排内 `ver` 字节严格相等 | 仅预留了 VID 号段不等于已有可检索副本 |
| Split / Merge 撤销还是完成 | `wal/split/v2/<layer>/<src>`（`SJ01`）从 `Begin` 到 `RollingBack` 或 `BothDone` 的单次竞争 CAS | 子倒排已写盘不等于已发布到全局 Head 拓扑 |
| 节点追到哪个拓扑版本 | `hs/v/<shard>` 是已提交上界；本地封存 `HeadGeneration` 配对的 `cut` 是重放起点 | `hs/c/<node>/<shard>` 只是历史确认，无本地配对 `cut` 必须从 0 重放 |

---

## 2. G / E：千机规模下的防脑裂代际栅栏与自动故障自愈

最小反例：旧 Owner A 已读出倒排 `X` 与代际 `g0`，在发出最终 CAS 前遭遇容器冻结（`docker pause` / VM stun）。控制面将分片移交给 B，而 B 尚未修改 `X`。若仅校验旧内容，A 恢复后仍会覆盖成功。

```mermaid
sequenceDiagram
    participant A as 旧 Owner A
    participant K as TiKV RawKV
    participant L as Watchdog Leader
    participant B as 存活/新 Owner B
    A->>K: 批量读 X 与代际 g0
    A->>K: 登记单张聚合票据 pending/E/nonce + 读 8B 分片围栏 s/<sh>/ef
    Note over A: 在最终 CAS 前被暂停 (docker pause)
    L->>K: CAS roster -> E+1 (active=false) 并更新 16 分片 ef(staged)
    L->>K: 预写入 http_endpoints/E+1（副网关零延迟对齐）
    L->>K: 等旧槽位退租或静默期满，扫描 E 的残留票据并轮换 g0 -> g1（保留 X）
    L->>B: 发起就绪挑战，核对身份、水位、拓扑与日志可访问性
    L->>K: 收齐挑战后更新 ef(active=true) 并 CAS 激活 roster(E+1)
    Note over A: 恢复运行并发送迟到 CAS(期望 X + g0)
    K-->>A: 代际不匹配 KeyConflict -> 409 lease_fenced
```

### 面向 1,000 台机器的关键优化与不变式

1. **消除 35–70 KB `roster` 单键读热点**：激活纪元时同步推进 16 个哈希分片上的 8 字节单调围栏键 `s/00..0f/membership/v2/ef`。前台每次写入、续租和探活仅读取本地对应的 **8 字节分片键**，稳态写入压缩至 **3 RTT**（批量读倒排 $\rightarrow$ 写单张聚合票据 + 读 8B 围栏 $\rightarrow$ 并发 CAS 提交），已提交票据由常驻续租线程后台异步批量清理。
2. **存活节点切换 0ms 无闪断（`ensure_worker_epoch_ready`）**：纪元从 `E` 切到 `E+1` 的 ~15ms 内，若请求先于后台 `rebind_worker` 到达存活 Worker，入口自动等待正在执行的重绑收敛后再服务，消除瞬时 `409 lease_fenced (grant_epoch: 0)` 抖动；而已被摘除的僵尸节点（`rebinding == false`）仍 0ms 立即拒绝。
3. **主备选主自动摘除与空盘自动重入环（`--auto-failover-grace-ms`）**：多台 Dispatcher（含 `--stateless-gateway`）通过 `membership/v2/controller_lease` 选出唯一活跃 Watchdog。Worker 失联超过宽限期后自动缩容摘除（至少保留 1 个健康节点）；主控宕机后副网关在 `TTL + guard_band` 内自动接管选主（含中断 staging 纪元恢复）；故障 Worker 重启（支持 `--open-base-dir` 空盘从 `SPB1` 拉起）先绑定端口返回未授权状态，连续健康探测达标后自动扩容重入环。

代码：[代际读写与轮换](../AnnService/Core/SPANN/Distributed/FencedPosting.rs) ·
[16 分片纪元围栏与激活](../AnnService/Core/SPANN/Distributed/MembershipLease.rs) ·
[网关、选主 Watchdog 与重绑等待](../AnnService/DistributedCluster/ClusterDaemon.rs) ·
[Worker 热重绑](../AnnService/Core/SPANN/Distributed/WorkerNode.rs)。

---

## 3. I / S：幂等写入、高吞吐批处理与流式导库

1. **跨协议统一幂等收据**：无论客户端走 JSON `POST /v1/insert` 还是零拷贝二进制 `POST /v1/bin/insert`（`SPBI`/`SPBO`），相同 `request_id` 与浮点载荷生成完全一致的 SHA-256 请求摘要。`VmReservationCoalescer` 在多节点下按连续号段批量预留 `vm:0`，`TikvVersionMap::ensure_insert_versions` 对动态新 VID 直接走免预读 1-RTT `CAS(not_exist=true)` 物化版本键。
2. **本地 Group Commit 与跨节点无阻塞流水线**：同节点多线程追加经 `LocalAppendCoalescer` 合并为单次去重 CAS；跨节点追加通过无线程创建的 `send_multi_batch_remote_append` 并发流水线发送，且 [Connection.rs](../AnnService/Socket/Connection.rs) `reader_loop` 将阻塞请求异步卸载到有界线程池（保持响应包、`RemoteLockRequest` 与带围栏分裂子簇写入直通无队头阻塞）。
3. **并发分裂下的精确缺失副本批量重路由**：当写入或 `PeerBatch` 遇到刚分裂退役的簇时，先立即执行 `HeadSyncLog::catch_up()` 同步最新子簇，再按每个 `vid` **实际缺失的副本数**做多轮批量 `multi_merge_dedup` + `InsertDelivery` 补齐，彻底消除逐条 `4×4` 重路由风暴。
4. **`distributed import-fileio` 原生 RawKV 预切分与多副本 Leader 均衡导库**：直接调用 TiKV gRPC `SplitRegion(is_raw_kv = true)` 在未编码字节边界预切分 `2..=256` 个分片 Region（规避 PD HTTP `0xFF` 事务编码错位），自动冻结 PD 后台热迁移，并同时支持单副本 `transfer-region` 与多副本（如 `max-replicas=3`）`transfer-leader` 将数据 Region 及 Raft Leader 均匀均衡到所有 `Up` Store；原生支持 `ShareDB=true/false` 多层（`layers = 1..8`）`FILEIO` 倒排流式导入、各层默认版本语义（`layer 0: 0x00 -> 0xff`，`layer > 0: 0xfe`）与 `[MetaData]` 保留，多机分片并发灌库并一键发布 `SPB1` 底座。

代码：[整批幂等收据](../AnnService/Core/SPANN/Distributed/InsertIdentity.rs) ·
[远端并发交付](../AnnService/Core/SPANN/Distributed/InsertDelivery.rs) ·
[接收端 WAL 与 RPC](../AnnService/Core/SPANN/Distributed/RemotePostingOps.rs) ·
[异步帧连接](../AnnService/Socket/Connection.rs) ·
[流式导入器](../AnnService/DistributedCluster/ImportFileIo.rs) ·
[TiKV `BatchCommands` 与 `SplitRegion`](../AnnService/Core/SPANN/ExtraTiKVController.rs)。

---

## 4. P / M / H：结构变更日志与拓扑重放

- **`StructuralJournal`（`SJ01`）单点竞争决定**：按源 `head_id` 分片存储。回滚者与提交者竞争同一条 `Begin` 记录的精确 CAS（`RollingBack` vs `BothDone`），终态 `SJC1(job_id)` 防止滞后清理误删新任务日志。
- **混合精度无损兼容（`Int8` Head + `RaBitQ 2-bit` Posting）**：在跨节点 Split / Merge / `HeadSync` 快照重放与 `HeadGeneration` 封存重载全链路保持原生未量化 `Int8` `HeadIndex`（`quantizer == None`）与 NUMA 副本同步更新。
- **分片 `HeadSyncLog` 与本地封存代际**：固定分区数 `hs/partitions`，通过 `hs/p/<shard>` 提案协助与 `hs/v/<shard>` 单调 CAS 提交事件与 64 桶 CRC `HSS2` 快照；对端仅信任本地配对封存 `HeadGeneration` 的 `cut` 连续重放，无配对 `cut` 时从 0 重放。

代码：[结构日志状态机](../AnnService/Core/SPANN/Distributed/StructuralJournal.rs) ·
[远端桶租约](../AnnService/Core/SPANN/Distributed/RemoteLeaseTable.rs) ·
[动态层 Split/Merge/重路由](../AnnService/Core/SPANN/ExtraDynamicSearcher.rs) ·
[分片拓扑日志](../AnnService/Core/SPANN/Distributed/HeadSyncLog.rs) ·
[空盘底座 `SPB1`](../AnnService/Core/SPANN/DistributedBase.rs)。

---

## 5. 九个原始故障反例回归入口

独立复现实验从修复前 **0/9** 变为修复后 **9/9**，均已固化为仓库内确定性回归测试：

| 场景 | 修复前的可观察结果 | 修复后应检查的状态 | 仓库回归入口 |
| --- | --- | --- | --- |
| G2：暂停最终 CAS | 新主读到旧主迟到写入 `late` | 迟到 CAS 返回 `KeyConflict`，原值不变 | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| E3：只改 vnodes | 新旧 Owner 同时可写 | 新授权生效，旧授权被代际栅栏拦截 | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| H1：并发发布拓扑 | A 返回成功，日志却是 B 的事件 | 获胜提案、版本号与收据严格一致 | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| P1：Split 读版本失败 | 返回成功但静默丢记录 | 返回 `DiskIOFail`，源倒排逐字节不变 | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| P/M：旧任务清理竞态 | 滞后清理删掉新一轮结构日志 | `SJC1(job_id)` CAS 拦截旧清理，新任务完好 | [StructuralJournal.rs](../AnnService/Core/SPANN/Distributed/StructuralJournal.rs) |
| S2：版本表故障或旧副本遮蔽 | 查询静默返回空或被较近旧副本遮住 | I/O 错向上传递；先过滤过期版本再去重 | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| Delete：写墓碑失败 | 误返 `404` 而向量仍存活 | 返回 `503 storage_error`；恢复后原 VID 仍可查 | [run_distributed_container_ci.py](../Tools/ci/run_distributed_container_ci.py) |
| H3：冷盘误信远端游标 | 重启后已退休 Head 复活 | 无本地配对 `cut` 时从头重放 Delete | [DistributedTest.rs](../Test/src/DistributedTest.rs) |
| I6：接收端 WAL 写入失败 | 未记日志却部分写入内存/存储 | WAL 失败零 Apply；部分失败保留 WAL 待接管重放 | [RemotePostingOps.rs](../AnnService/Core/SPANN/Distributed/RemotePostingOps.rs) |

---

## 6. 实测验证汇总（CI 门禁 + 213M 双物理机 + SIFT10M 同机回归）

### 6.1 自动化测试与容器/真实 TiKV 门禁

```bash
bash Tools/ci/run_local_ci.sh --suite quick
bash Tools/ci/run_local_ci.sh --suite distributed
bash Tools/ci/run_local_ci.sh --suite distributed-containers
bash Tools/ci/run_local_ci.sh --suite distributed-tikv
bash Tools/ci/run_local_ci.sh --suite sift10m-distributed --sift-data-dir /path/to/sift10m --scratch-dir /path/to/scratch --perf-mode hard
bash Tools/ci/run_local_ci.sh --suite asan
```

- **全特性分布式测试套件（63 项全绿）**：库内单测 `12` 项、`DistributedTest` `23` 项、`DistributedFaultRecoveryTest` `13` 项（完整覆盖单层与 **2 层多层 `layers=2` SPFresh**、`Float`/`UInt8`/`Int8`/`Int16` 四种精度、`L2`/`Cosine`/`InnerProduct` 三种距离、`Int8+RaBitQ2` 混合精度、`MetadataSet + search_index_with_filter` 过滤检索、`SpannResultIterator` 无过滤/带过滤流式迭代、`reset_index_by_id` 删除、`HeadGeneration` 退役簇紧缩重映射、`import-fileio` + 双网关选主自动自愈 + `SPB1` 空盘扩容）、`TiKVIOTest` `13` 项、`MultiIndexExperiment` `2` 项全部纳入 `--suite distributed` 与云端 CI。
- **Docker 多容器故障注入（`C1–C5`）与真实 3-Store TiKV（`distributed-tikv`）**：覆盖过载 `429`、存储故障 `503`、幂等冲突 `409`、真实 `docker pause` 僵尸隔离、`SIGKILL`、空盘 `SPB1` 扩容、`SIGTERM` 0 等待退租，以及 `pingcap/tikv:v8.5.5` 1-PD + 3-Store 原生 `SplitRegion(is_raw_kv=true)` 16 分区预切分与 80 条载荷双视图读回校验。
- **SIFT10M（1,000 万向量）3 副本 TiKV 在线扩缩容与水平扩展门禁（`sift10m-distributed-scaling`）**：在 1-PD + 3-Store `pingcap/tikv:v8.5.5`（`max-replicas=3`，64 个预切分 Region Raft Leader 精确均衡为 `22 / 21 / 21`，`max_store_leader_skew = 1`）上完成 `9.9M import-fileio` + `100K` 在线写入（精确收敛至 `10,000,000` 向量，`head_divergence = 0`），每个 Worker 独立绑定 4 物理核下同库态 10K 查询扩展性实测：**`1W = 793.1 QPS` $\rightarrow$ `2W = 1,665.7 QPS (2.10x)` $\rightarrow$ `4W = 2,534.7 QPS (3.26x)`**，`Recall@5 = 0.95806`（单节点最低 `0.95590`），3 副本 Raft 共识下动态写入吞吐扩展 `1.185x`（2W）~ `1.325x`（4W）。

### 6.2 213M（`256D Int8` Head + `RaBitQ 2-bit` Posting）双物理机实测

在 `spectrum-1`（`10.190.129.20`）+ `spectrum-2`（`10.190.129.14`）双物理机（64 个预切分 RawKV 数据 Region 精确 `32 / 32` 均衡固定于双 Store，双机测试仅限单副本 `max-replicas=1`）上的实测结果：

| 测试项 | 配置 | 实测表现 |
| --- | --- | --- |
| **分布式查询吞吐** | 2 Workers + 双活无状态网关 + `/v1/bin/search` (`c=64`) | **`1,415.7 QPS`**（较单网关 JSON `+11.4%`；Vamana Head 同召回下 `c=32` `P99` 降低 `28%`，`c=64` 达 `1,401 QPS`、`P95/P99 = 65.6ms/75.6ms`，Head 体积小 `20%`） |
| **分布式幂等写入吞吐** | 2 Workers + 双活无状态网关 + `/v1/bin/insert` (`c=16`, batch=64) | **`2,813.5 vec/s`**（`P50 = 305.6ms`，较 JSON 网关 `+51.9%`；`c=48` 达 `2,439.7 vec/s`） |
| **多机流式 `import-fileio`** | 双机 2 分片并发导入 + `--pre-split-regions 64` + PD Store 均衡固定 | 精确生成 `64` 个数据 Region 并按 `32 / 32` 固定到两台 TiKV Store，灌库全程零热迁移风暴 |
| **跨机选主自动摘除与空盘自愈** | `kill -9` 强杀主控 `Dispatcher 1` 与 `Worker 1`（`--auto-failover-grace-ms 2000`） | 副网关自动接管 `ControllerLease`，`2.73s` 自动摘除故障节点且切换瞬间 **0ms 写入零 `409`**；`Worker 1` 空盘重启后自动扩容重入环并查回宕机期新增向量 |

### 6.3 单机 `FILEIO` SIFT10M 同机回归证据

见 [ci-evidence/sift10m-fileio/ab-summary.md](../ci-evidence/sift10m-fileio/ab-summary.md)（同台 `Xeon Gold 6530` 128 逻辑核，Rust 1.100.1，`base_tree=35adbfe0a178...` vs `pr_tree=05a4f567685b...`）：

| Profile | Recall@5 | Mean / P95 (ms) | Final QPS | Insert (vec/s) | 11-Phase 去噪中位比 (MeanLat / P95 / QPS) |
| --- | --- | --- | --- | --- | --- |
| `sift10m-fileio-layer1-matched` | `0.9583 → 0.9583` (`+0.0001`) | `5.549 / 6.701 → 5.561 / 6.733` | `5711.9 → 5704.2` (`0.999x`) | `5932.2 → 5954.1` (`1.004x`) | `0.999x / 1.003x / 0.999x` |
| `sift10m-fileio-layer2` | `0.9520 → 0.9519` (`-0.0001`) | `10.339 / 11.718 → 10.294 / 11.808` | `3066.9 → 3034.8` (`0.990x`) | `1659.4 → 1644.6` (`0.991x`) | `1.000x / 1.004x / 0.999x` |

### 6.4 当前架构边界与后续演进说明

- **一致性与事务边界**：TiKV RawKV 提供单键线性化 CAS，不提供跨键原子事务；失败批次允许部分向量先可见，客户端须凭原 `request_id` 与相同载荷幂等重试；跨分片 `HeadSync` 异步收敛。
- **升级约束**：读写节点须统一升级到代际栅栏与分片键格式；线上有新写入后不可直接回退到绕过代际头的旧二进制。
- **后续独立演进项（不阻塞当前 PR）**：① 在 $\ge 3$ 台物理机环境下开启 TiKV `max-replicas=3` 做存储 Raft 切主 + Worker 故障联合混沌压测；② 若未来单库规模扩至 50 亿~100 亿+ 向量（单份内存 Head 超出单机内存），再引入子空间分片 Head + Scatter-Gather 路由；③ 跨安全域部署时补充 mTLS 与管理接口鉴权。
