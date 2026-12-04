# CI/CD 准入规范、如何添加测试与 AI 自动合入指南

[Documentation index](README.md) | [Contributing guide](../CONTRIBUTING.md) |
[Benchmark methodology](Benchmarking.md) | [Evaluation reports](../evaluation/README.md)

本仓库采用**“云端正确性门禁 + 提交者本地同机 PR 前后 SIFT10M 性能对比证据 + AI 去噪审核自动 Merge”**的混合自动化验证体系，确保高频提交的代码无需人工逐行盯守即可严格验证**功能正确性、内存安全与真实大规模 SIFT 检索质量/性能**。

---

## 一、整体规则怎么运行？（两层门禁 + AI 自动合入）

每次推送代码或发起 Pull Request 时，[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 会自动执行以下流水线：

| 阶段 | CI 任务名称 | 运行位置 | 具体检查内容 |
| --- | --- | --- | --- |
| **第一层：正确性门禁** | `documentation` | GitHub 云端 | Markdown 链接/标题检查、Shell 语法检查、历史评测报告离线哈希校验、CI 框架单测 |
| **第一层：正确性门禁** | `linux-baseline` | GitHub 云端 | Release 编译、C++/Python SDK 与 CLI 跨进程持久化验证、`exact_truth` 校验、**自动发现的全部 C++ 单测**与 **SPANN `FILEIO` 动态加减层套件** |
| **第一层：正确性门禁** | `linux-asan` | GitHub 云端 | 开启 AddressSanitizer (`-DUSE_ASAN=ON`) 运行并发容器与动态加减层负载，拦截越界与 UAF |
| **第一层：正确性门禁** | `linux-feature-matrix` | GitHub 云端 | 并行编译测试 `TIKV=ON`（`TiKVIOTest` + `DynamicLayerTest`）与 `RABITQ=ON`（`RaBitQQuantizerTest`） |
| **第二层：性能证据门禁** | `sift10m-perf-evidence-gate` | 提交者本地实跑 $\rightarrow$ 云端秒级核验 | 当 PR 修改了引擎代码时，强制核验随 PR 提交的 `ci-evidence/sift10m-fileio/`（**同一台机器运行 PR 前 Base vs PR 后 Candidate** 的 `SIFT10M Layer-1` 与 `Layer-2` 完整结果）：核对 Base/PR 双向源码树哈希、BigANN 10M 数据与真值 SHA256、22 轮查询分位数、10 批插入吞吐及 `check_count` 1,000 万向量双射 |
| **最终裁决与自动合入** | `ai-merge-gate` | GitHub 云端 (`github-copilot-cli`) | 读取前 5 项结果及 11 阶段 / 10 批次配对序列，按 [`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md) **剔除单批次偶发随机毛刺，判断是否有真实退化（Recall、Search Latency、QPS、Insert 吞吐任一有真实下降即 `REJECT`）**；全部通过时自动更新 PR 评论并无人值守合入 |

---

## 二、日常提 PR 怎么遵从这套规则？

> AI 编程助手（Copilot / Claude Code / Codex 等）会自动读取根目录 [`AGENTS.md`](../AGENTS.md) 与 [`.github/copilot-instructions.md`](../.github/copilot-instructions.md) 并按以下流程执行；人工开发同样只需照此三步操作。

### 情况 A：只改了文档、测试或脚本（未触及引擎核心目录）

未修改 `AnnService/`、`CMakeLists.txt`、`GPUSupport/`、`Wrappers/` 时，**不需要跑 SIFT10M**。本地跑一遍快速检查即可直接提交 PR：

```bash
./Tools/ci/run_local_ci.sh --suite quick
# 若本机系统环境不一致，可加 --docker 在标准 Ubuntu 24.04 容器内运行：
./Tools/ci/run_local_ci.sh --docker --suite quick
```

### 情况 B：修改了核心引擎代码（`AnnService/`、`CMakeLists.txt`、`GPUSupport/`、`Wrappers/`）

**第 1 步：完成所有代码修改并通过本地快速单测与 ASAN**

```bash
./Tools/ci/run_local_ci.sh --suite quick
./Tools/ci/run_local_ci.sh --suite asan
```

**第 2 步：在本地大空间磁盘上运行“PR 前 vs PR 后”SIFT10M 双层对比并录制证据**

在**不再修改任何引擎代码**后，指定一个剩余空间 `>= 140 GiB` 的工作盘（例如 `/raid/<你的用户名>/sift10m-ci`），执行一条命令：

```bash
./Tools/ci/run_local_ci.sh --suite record-sift10m --scratch-dir /raid/$USER/sift10m-ci
```

这条命令会自动在本地完成全部工作：
1. 若本地还没有 SIFT10M 数据，自动通过 [`Tools/ci/prepare_sift_data.py`](../Tools/ci/prepare_sift_data.py) 按 HTTP `Range` 拉取 `sift-first-10m.u8bin`（~1.22 GiB）与 `query.10k.u8bin` 并校验官方 SHA256，首次自动生成并缓存 10M 精确真值；
2. 自动检出目标分支基线 commit（`PR 前` Base）并编译 `base/SPTAGTest`，同时编译当前工作区（`PR 后` Candidate）的 `SPTAGTest` 与 `check_count`；
3. 在同一台机器上依次运行两个标准配置（与 [`evaluation/2026-11-09-sift10m-fileio-layer1-matched`](../evaluation/2026-11-09-sift10m-fileio-layer1-matched/README.md) 和 [`evaluation/2026-11-09-sift10m-fileio-layer2`](../evaluation/2026-11-09-sift10m-fileio-layer2/README.md) 100% 一致）的 **PR 前** 与 **PR 后**，每跑完一轮用 `check_count` 校验重载后精确 `[0, 10,000,000)` 向量与 10 万条插入 metadata 双射，随即自动删除几十 GB 的临时索引；
4. 将压缩后的双端证据包写入 `ci-evidence/sift10m-fileio/`（仅约几百 KB），并同时绑定 `base_source_tree_sha256` 与当前源码树 `source_tree_sha256`。

> **注意**：录制完成后**切勿再修改 `AnnService/` 等引擎文件**（哪怕多加一个空格都会改变 `source_tree_sha256`，导致云端秒级校验失败，必须重新录制）。

**第 3 步：连同代码与 `ci-evidence/sift10m-fileio/` 一起提交推送**

```bash
git add ci-evidence/sift10m-fileio
git commit -m "feat: your change with SIFT10M evidence"
git push
```

如果希望 PR 先只让 AI 出审核报告、**暂不自动合入**，将 PR 设为 **Draft** 或打上 `hold` / `do-not-merge` / `wip` 标签即可。

---

## 三、别人想加入自己的测试怎么加？（零改框架代码）

### 1. 新增 C++ 单元测试

直接新建 `Test/src/MyFeatureTest.cpp`（或在已有测试文件里新增 `BOOST_AUTO_TEST_CASE`）：

```cpp
#include "inc/Test.h"

BOOST_AUTO_TEST_SUITE(MyFeatureTest)

BOOST_AUTO_TEST_CASE(BasicBehavior)
{
    BOOST_CHECK_EQUAL(1 + 1, 2);
}

BOOST_AUTO_TEST_SUITE_END()
```

* **不需要改 `CMakeLists.txt`**（自动扫描 `Test/src/*.cpp`）。
* **不需要改 `.github/workflows/ci.yml`**（[`Tools/ci/discover_tests.py`](../Tools/ci/discover_tests.py) 会自动发现所有未列入 [`Tools/ci/test-exclusions.json`](../Tools/ci/test-exclusions.json) 的启用单测并在每次 CI 执行）。
* 本地单独验证：`./Tools/ci/run_local_ci.sh --suite unit`。

### 2. 新增 Python 单元测试

直接在 `Test/python/` 下新建 `test_<你的模块>.py`（继承 `unittest.TestCase`），本地与云端 `unittest discover` 会自动执行。

### 3. 新增性能压测或自定义专项测试（只需往 `Tools/ci/profiles/` 放一个 JSON）

不需要修改任何 Python 框架代码或 GitHub Workflow，直接在 `Tools/ci/profiles/` 目录下新增 `<测试名>.json` 支持两种模式：

#### 模式 A：新增一组 SPANN / SPFresh 参数压测（`"kind": "spfresh"`）

参考 [`Tools/ci/profiles/sift1m-fileio-layer1.json`](../Tools/ci/profiles/sift1m-fileio-layer1.json)，可自由指定层数、数据类型、距离函数、`ini_overrides` 及达标规则，例如新建 `Tools/ci/profiles/sift1m-merge24-check4096.json`：

```json
{
  "kind": "spfresh",
  "description": "SIFT 1M with MergeThreshold=24 and MaxCheck=4096",
  "suites": ["pr-standard-suite"],
  "layers": 2,
  "value_type": "UInt8",
  "dimension": 128,
  "dist_calc_method": "L2",
  "base_vectors": 990000,
  "insert_vectors": 10000,
  "batch_num": 10,
  "num_queries": 2000,
  "top_k": 5,
  "build_threads": 32,
  "search_threads": 16,
  "insert_threads": 8,
  "append_threads": 16,
  "max_check": 4096,
  "min_free_gib": 35,
  "min_recall": 0.945,
  "baseline_report": null,
  "ini_overrides": {
    "BuildSSDIndex": {
      "MergeThreshold": 24
    }
  },
  "rules": [
    { "metric": "final_p95_ms", "op": "<=", "value": 15.0, "severity": "block" }
  ]
}
```

#### 模式 B：接入任意自定义脚本或二进制（`"kind": "custom-command"`）

如果你写了自己的压测脚本或 C++ 程序，只要让它把结果指标写成一个 JSON 文件输出到 `{metrics_json}` 占位符路径，新建 `Tools/ci/profiles/my-custom-bench.json`：

```json
{
  "kind": "custom-command",
  "description": "Custom recall and peak RSS memory benchmark",
  "suites": ["pr-standard-suite"],
  "command": [
    "python3",
    "Examples/python/my_bench.py",
    "--binary", "{binary}",
    "--output", "{metrics_json}"
  ],
  "rules": [
    { "metric": "recall_at_10", "op": ">=", "value": 0.96, "severity": "block" },
    { "metric": "search_p95_ms", "op": "<=", "value": 8.0,  "severity": "block" },
    { "metric": "peak_rss_gib",  "op": "<=", "value": 4.0,  "severity": "block" }
  ]
}
```

本地一键运行你新增的 Profile：
```bash
./Tools/ci/run_local_ci.sh --suite sift --profile my-custom-bench
```

---

## 四、如何定制指标与 AI 自动 Merge 评判标准？

无人值守审核与自动合入完全由两个版本化文件控制：

1. **自然语言 AI 审核指令：[`.github/ci-merge-instructions.md`](../.github/ci-merge-instructions.md)**
   * 控制 AI 审核官如何结合 11 个查询阶段序列（`round2_series`）和 10 个插入批次序列（`insert_series`）过滤偶发毛刺、识别真实退化。
   * 默认原则：**去除单点随机抖动后，Recall@5、Search Latency（Mean / P50 / P95 / P99）、QPS 或插入吞吐任一出现真实下降即判定 `REJECT` 拒绝合入**。团队可直接用中文修改此文件中的评判细则。
2. **硬性数值底线与合入配置：[`Tools/ci/gate-policy.json`](../Tools/ci/gate-policy.json)**
   * 配置 `automerge`（`enabled`、`merge_method`、`min_ai_confidence`、`hold_labels`、`required_jobs`）及各指标的硬拦截底线（`>=`、`<=`、`==`）。
   * 注意：PR 运行时，`ai-merge-gate` 优先读取**目标基线分支**上的规则文件，防止未合入 PR 通过自行降低门槛绕过检查。

### 仓库权限与大模型配置说明

* **默认零密钥运行**：`ai-merge-gate` 使用 GitHub Actions 内置 `GITHUB_TOKEN` + `permissions: copilot-requests: write` 调用官方 `@github/copilot`（纯文本无工具沙箱模式）。若组织策略要求绑定个人/专用配额，可在仓库 Secrets 配置 `COPILOT_GITHUB_TOKEN`。
* **切换自定义 OpenAI / Azure AI Foundry 接口（可选）**：设置仓库 Variables `AI_MERGE_API_URL`、`AI_MERGE_MODEL` 与 Secret `AI_MERGE_API_KEY`。
* **开启全自动合入所需的 GitHub 仓库开关**：
  1. `Settings -> General` 勾选 **`Allow auto-merge`**；
  2. `Settings -> Actions -> General -> Workflow permissions` 选 **`Read and write permissions`**（或配置 `AUTOMERGE_TOKEN` Secret）；
  3. `Settings -> Rules -> Rulesets` 将以下检查设为必检项（Required status checks）：
     - `documentation`
     - `linux-baseline`
     - `linux-asan`
     - `linux-feature-matrix (tikv-mock, -DTIKV=ON -DRABITQ=OFF, TiKVIOTest:DynamicLayerTest)`
     - `linux-feature-matrix (rabitq, -DTIKV=OFF -DRABITQ=ON, RaBitQQuantizerTest)`
     - `sift10m-perf-evidence-gate`
     - `ai-merge-gate`

---

## 五、可选：将固定物理机注册为常驻自托管压测 Runner

除“提交者本地录制证据”外，仓库同时保留了自托管压测工作流 [`.github/workflows/sift-benchmark.yml`](../.github/workflows/sift-benchmark.yml)（在 PR 打上 `run-sift-perf` / `run-sift-10m` 标签或手动触发时自动跑同机 PR 前 vs PR 后对比）。如需在新服务器上部署：

```bash
./Tools/ci/setup_self_hosted_runner.sh ~/actions-runner --install-runner --download-sift 11m
cd ~/actions-runner
./config.sh --url https://github.com/microsoft/SPTAG --token <TOKEN> --labels sptag-perf
sudo ./svc.sh install && sudo ./svc.sh start
```
