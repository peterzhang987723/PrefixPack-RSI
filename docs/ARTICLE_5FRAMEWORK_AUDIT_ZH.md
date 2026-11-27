# 零 GPU 深挖五大 LLM / RL 框架：我们在 vLLM、SGLang、verl、AReaL 与 OpenEvolve 中发现了什么？

> **摘要**：没有 H100 集群，能不能在大模型推理引擎（vLLM V1、SGLang）与 RL 训练系统（verl、AReaL、OpenEvolve）上做出有硬核技术含量的贡献？
> 本文记录了我们仅用本地 CPU，基于轻量级 AST 静态审计、状态机不变量 Fuzzing（共 20,000 步随机操作）、真实上游模块 Bit-Exact 对拍，以及覆盖 `3,185,513` token 的 24 个锁定多轮/GRPO 工作负载基准测试，向全球五大开源框架提交 **4 个上游 PR + 1 个架构 RFC** 的全过程与完整量化数据。

---

## 一、 核心结论速览：五大框架审计全景图

| 框架 | 锁定上游 Commit | 纯 CPU 审计 / Fuzz 结果 | 真实上游链接 |
| :--- | :---: | :--- | :--- |
| **vLLM V1 (`BlockPool`)** | `0ee12948` | `8,000` 步随机队列/缓存不变量 Fuzz，`0` 失败 | Honest negative（`FreeKVCacheBlockQueue` 指针与缓存计数干净） |
| **SGLang (`RadixCache`)** | `c17042d2` | `12,000` 步 × 6 配置随机 Fuzz，`0` 失败 | Honest negative（`lock_ref` / LRU / LFU / SLRU 树不变量干净） |
| **verl (`seqlen_balancing`)** | `f4fb2b63` | 定位并修复全零 mask 崩溃、非连续 UID 被拆、非整除切片 + 3 个回归测试 | [verl PR #8885](https://github.com/verl-project/verl/pull/8885) |
| **verl (`math_reward`)** | `f4fb2b63` | 定位并修复 `\fbox`、`\\boxed ` 混用与多 `\\text{` 单位 `AssertionError` 崩溃（4/4 单测通过） | [verl PR #8886](https://github.com/verl-project/verl/pull/8886) |
| **OpenEvolve** | `0d4a5807` | 修复 `bool`/`NaN`/`Inf` 指标污染（`1,175` 单测通过） | [openevolve PR #625](https://github.com/algorithmicsuperintelligence/openevolve/pull/625) |
| **OpenEvolve** | `0d4a5807` | 新增 `max_code_length` 饥饿诊断与内嵌反引号代码块截断修复（`1,168` 单测通过） | [openevolve PR #626](https://github.com/algorithmicsuperintelligence/openevolve/pull/626) |
| **AReaL (`tree_attn`)** | `d0e216f` | 提出零依赖 `PrefixPack-RSI` 替代 `_greedy_build_tries`（`1.8462×` vs AReaL，`2.0850×` vs verl） | [AReaL Issue #2014](https://github.com/areal-project/AReaL/issues/2014) |

![5-Framework Zero-GPU Cross-Framework Benchmark](figures/fig4_4framework_prefix_bench.svg)

---

## 二、 为什么零 GPU 反而适合审计推理 KV Cache 与 RL 调度器？

分布式 RLHF / Agentic RL（如 GRPO、多轮 SWE-Agent、$\tau^2$-bench 工具调用）里最痛、最隐蔽的一批 Bug，并不藏在 CUDA Kernel 里，而是藏在**纯 CPU 执行的控制面（Control Plane）**中：
1. **Serving 侧前缀缓存与调度**：`vLLM V1` 的 `FreeKVCacheBlockQueue` / `BlockPool`，以及 `SGLang` 的 `RadixCache` 都是纯 Python 数据结构维护的状态机；在多轮分支和高压 KV 驱逐下，请求到达顺序（FCFS）与前缀感知调度（LPM / DFS-Weight）的命中率差异巨大。
2. **RL 训练侧打包与负载均衡**：`verl` 的 `seqlen_balancing.py` 决定每个 DP rank 分到多少样本；`AReaL` 的 `_greedy_build_tries` 决定多少共享前缀能合并成树；`verl` 的 `math_reward.py` 直接给 RL rollout 打分。这些逻辑一旦出现边界崩溃或次优拆分，GPU 再快也会直接卡死、爆显存或掉收敛。
3. **进化搜索引擎控制面**：在 `OpenEvolve` 驱动算法自进化时，如果评估函数返回布尔值或 `NaN`，或者默认 `max_code_length=10000` 把 98% 的生成代码静默丢弃，整个进化就会在“看似正常”中空转。

---

## 三、 诚实的阴性结果：为什么我们没给 vLLM 和 SGLang 硬凑 PR？

技术审计最忌讳“为了凑 PR 数量而制造噪音”。我们对固定版本下的两个头部推理引擎做了深入的状态机 Fuzzing（均在纯 CPU 环境下隔离 stub `torch` 运行真实源码）：
- **`vLLM V1` (`0ee12948`)**：针对 `FreeKVCacheBlockQueue` 双向链表（包括 `_cached_head` 哨兵、`touch`、`unpin_blocks`、`deprioritize_blocks`、`evict_blocks`、`reset_prefix_cache`）跑了 `8,000` 步随机操作，`enable_caching` 开关全覆盖，**`0` 例不变量破坏**。
- **`SGLang` (`c17042d2`)**：针对 `RadixCache` 在 `page_size in {1, 4}`、`is_eagle in {False, True}` 以及 4 种驱逐策略（`lru` / `lfu` / `priority` / `slru`）下的 `6` 组配置，共跑了 `12,000` 步随机 `insert` / `match_prefix` / `evict` / `unlock`，实时校验树节点 `lock_ref`、父子指针、`child_key` 对齐、与 `evictable_leaves` 集合一致性，**同样 `0` 例失败**。

因此我们选择如实记录为 **Honest Negative Results**，并转而将这两个真实引擎挂载到下面的 **Track A 横向 Benchmark** 中做公平对比。

---

## 四、 已确认的 6 处边界 Bug 与 4 个上游 PR 详解

### 1. `verl` PR #8885：`seqlen_balancing.py` 中的三处隐蔽边界问题
- **问题 1（全零 `attention_mask` 直接崩溃）**：在 `rearrange_micro_batches` 中，当一个 batch 的有效 token 总数为 `0` 时，`min(num_groups, ceildiv(0, max_token_len))` 计算得到 `0`，直接导致后续分区索引 `IndexError`。我们在 PR [#8885](https://github.com/verl-project/verl/pull/8885) 中将其兜底为 `max(1, ...)`。
- **问题 2（交错 UID 在 `get_group_balanced_partitions` 被悄悄拆散）**：旧实现用顺序扫描检测 `uid != current_uid`，默认同 UID 样本一定紧挨着排列。只要异步 rollout 队列把同一个 prompt group 的样本交错排在一起，同 UID 就会被拆进多个 group，甚至触发偶数检查异常或破坏组内优势计算一致性。PR 修复为基于字典 `uid_to_indices` 聚合（保持首次出现顺序），并把组工作量计算向量化为单次 `calculate_workload` 调用。
- **问题 3（非整除样本数导致 `log_seqlen_unbalance` 统计失真）**：将固定步长 `len(seqlen_list) // k_partition` 替换为 `divmod` 均匀分块，并保护 `k_partition == 0` 边界。

### 2. `verl` PR #8886：`math_reward.py` 的三大评测脆弱点
- **`\fbox` 与混用 `\boxed ` 的提取遮蔽**：当模型在草稿步骤先写了 `\boxed 3`，最后总结写了 `\boxed{42}` 或 `\fbox{42}` 时，`last_boxed_only_string` 会被前面的空格写法误截断；修复后统一比较 `max(rfind("\\boxed"), rfind("\\fbox"))` 并支持 `remove_boxed` 的三种格式。
- **多 `\text{ ` 单位触发 `AssertionError`**：当模型输出包含多个单位块（例如 `5 \text{ apples } + 3 \text{ oranges }`）时，`remove_right_units` 原代码的 `assert len(splits) == 2` 会直接在 Reward 打分阶段抛出异常中断训练，现改为安全返回原串。
- **空片段越界防护**：在 `fix_fracs` 与 `fix_sqrt` 中补充空段边界保护（`4 passed in 0.03s`）。

### 3. `OpenEvolve` PR #625 & PR #626：保护自动进化搜索引擎自身
- **PR [#625](https://github.com/algorithmicsuperintelligence/openevolve/pull/625)**：已合入（rebase 至最新 `main`，`1,175` 项非慢速/非集成单测全通过）防线，阻止评估器返回 `bool`（在 Python 中是 `int` 子类！）、`NaN` 或 `Inf` 时悄悄混入适应度排序、Prompt 展示和 trace 统计。
- **PR [#626](https://github.com/algorithmicsuperintelligence/openevolve/pull/626)**：针对我们在进化 PrefixPack-RSI 时真实踩过的坑（默认 `max_code_length=10000` 导致 79/80 候选代码在评估前被静默丢弃），增加了初始化超长种子警告与全轮次截断饥饿汇总警告（`length_rejected_iterations`）；同时修复了 `parse_full_rewrite` 在模型输出的代码docstring里嵌套 ``` 例子时提前截断代码提取的正则缺陷（`1,168` 项单测全通过）。

---

## 五、 五框架横评 Track A + Track B 全量基准数据

我们在完全锁定的 `24` 个多轮对话、GRPO 分组、异步交错、长尾 SWE-Agent 和紧容量装箱工作负载（`seed=999001`，总计 `3,185,513` 个 prompt token，精确序列前缀树仅 `1,243,638` 个唯一 token，理论最高前缀复用率天花板 **`60.96%`**）上跑完了两大轨道基准：

### Track A：推理/Rollout 阶段不同 KV Cache 预算下的前缀命中率（%）

> 真实源码 Bit-Exact 对拍已通过：分别与 `sglang.RadixCache`（`12` 组测试）及 `vllm.v1.core.block_pool.BlockPool`（`6` 组有界 KV 驱逐测试）做到 token 级完全一致。

| 调度与缓存策略 | KV = 25% | KV = 50% | KV = 75% | KV = 100% | KV=25% 冗余计算 Tokens | KV=25% 驱逐次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vLLM V1 BlockPool (B=16, FCFS)` | `52.19%` | `59.52%` | `60.05%` | `60.12%` | `1,522,969` | `73,932` |
| `SGLang RadixCache (P=16, FCFS)` | `50.98%` | `59.33%` | `59.98%` | `60.12%` | `1,561,577` | `4,077` |
| `SGLang RadixCache (P=1, FCFS)` | `51.51%` | `60.15%` | `60.81%` | `60.96%` | `1,544,549` | `4,098` |
| `SGLang RadixCache (P=1, LPM)` | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`1,243,638`** | **`3,501`** |
| `SGLang RadixCache (P=1, DFS-Weight)` | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`1,243,638`** | **`3,410`** |

**关键工程发现（KV = 25% 高压场景按负载拆解）**：
- 在充裕 KV（100%）下，所有策略差距不到 1%；但在 **KV 只有最小树总容量 `25%`** 的高压场景下，`FCFS` 会因为异步请求交错不断把刚建立的共享前缀驱逐出显存，命中率跌到 **`50.98% ~ 52.19%`**。
- 仅仅把等待队列从 `FCFS` 切换到前缀感知的 **`LPM` / `DFS-Weight`**，整体命中率瞬间拉满到理论上限 **`60.96%`**：
  - `tight_capacity_bin_trap`：`41.48%`（vLLM FCFS）→ **`57.75%`**（**+16.27 个百分点**）
  - `interleaved_async_rollouts`：`58.64%` → **`70.14%`**（**+11.50 个百分点**）
  - `heavy_tail_swe_agent`：`30.40%` → **`39.92%`**（**+9.52 个百分点**）
  - `tau2_multi_turn_branching`：`64.22%` → **`70.60%`**（**+6.38 个百分点**）
  - `grpo_group_rollout`：`51.14%` → **`56.32%`**（**+5.18 个百分点**）

### Track B：RL 训练侧序列打包与多卡负载均衡（24 个锁定工作负载）

| 方法 | 相对 verl GPU 加速 | 相对 AReaL GPU 加速 | 前缀 Token 节省率 | 唯一 Token 比 | 多卡 Rank 均衡度 | 中位 CPU 调度耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `verl Official (karmarkar_karp)` | `1.0000×` | `0.8855×` | `5.42%` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL Official (_greedy_build_tries)` | `1.1293×` | `1.0000×` | `21.74%` | `0.7826` | `0.9071` | `49.65 ms` |
| `Human Baseline (Subtree+BestFit+LPT)` | `1.8399×` | `1.6292×` | `50.71%` | `0.4929` | `0.8961` | `3.76 ms` |
| **`PrefixPack-RSI Stage-2 (bff870e3)`** | **`2.0850×`** | **`1.8462×`** | **`50.62%`** | **`0.4938`** | **`0.9892`** | **`6.47 ms`** |

这也是我们向 AReaL 提交 [Issue #2014 RFC](https://github.com/areal-project/AReaL/issues/2014) 并开源即插即用模块 [PrefixPack-RSI](https://github.com/peterzhang987723/PrefixPack-RSI) 的核心依据：既砍掉一半冗余前缀 token 计算，又把多卡负载均衡度从人类手写的 `0.8961` 推高到 `0.9892`，同时 CPU 开销从 AReaL 原版的 `49.65 ms` 降到 `6.47 ms`。

---

## 六、 本地可复现与开源地址

所有脚本、基准报告和 SVG/PNG 高清矢量图均已在 GitHub 开源，纯 Python 标准库零 GPU 可完整复现：
- 主仓库：[peterzhang987723/PrefixPack-RSI](https://github.com/peterzhang987723/PrefixPack-RSI)
- 运行指令：
  ```bash
  pytest -s test_benchmark.py areal_pr_module/test_prefix_pack_scheduler.py cross_framework_bench/test_cross_framework_bench.py
  python3 cross_framework_bench/run_4framework_bench.py
  ```
