# 零 API 费用跑通多代代码自我进化：`PrefixPack-RSI` 在多轮 Agent RL 调度中跑出 `1.846×`（vs `AReaL`）/ `2.085×`（vs `verl`）

> **先用「批改 8 份数学作业」30 秒听懂我们在干嘛（说人话版）**：
> 假设一道数学题题干有 **1000 字**，AI 试做 8 遍交上来 8 份作业，每份都是 `[1000字同一道题] + [200字不同解法]`，要丢给 4 张很贵的显卡算。
> - 字节的 `verl` 只管每张卡分 2 份，结果每份作业都把 1000 字题目重算一遍，**8 份共算 9600 字，白算了 7000 字废话**；
> - 蚂蚁的 `AReaL` 虽然会建树合并重复前缀，但拿到乱序批次就先到先塞，还开启着 `pad_to_maximum=True` 强制按满树补齐，既没合并干净，又在多卡间分得忙闲不均（快卡干等慢卡 + 补空假树）。
> - 我们用零额外 API 费用的 `Gemini Flash + Pro` 驱动 OpenEvolve 多代进化，自己长出了「先按开头分类聚树 + 哪张卡重就劈树匀活」的新调度器：在官方 `AReaL` (`d0e216f7`) 单卡接口上**实打实少打包 `28.5%` 棵微批次树（直接少跑近三成 `pad_to_maximum` 满桶）、少算 `38.0%` 重复前缀 token、CPU 排班快 `11.44×`**；在 24 组锁死 Held-Out（含 OOD 16 卡）上按注意力代价模型折算提速 **`1.8462×`（vs `AReaL`）/ `2.0850×`（vs `verl`）**，并在从未见过的 `R=16` 上全面反超直接问一次 `Zero-Shot Gemini Pro`。

---

## 一、为什么 `AReaL` 和 `verl` 在 Agent RL 上丢掉了一半性能？

做大模型 RL 后训练（尤其是 GRPO、多轮分支工具调用、SWE-Agent 异步采样）时，同一个 batch 里的 $N$ 条轨迹往往共享大量相同前缀（system prompt、多轮对话前缀、环境上下文）。Tree Attention 把多条序列压缩进一棵前缀树（上限为每棵树最多 `M` 个去重 trie token）就能大幅省算力；在 `AReaL` 源码（`areal/models/tree_attn/tree.py:343-386`）中，`pad_to_maximum=True` 还会把每一棵树都补齐到 `M` 来跑 Flash/BlockMask 计算，并在多卡树数量不等时补齐 `dummy_trie`——因此**每多拆出一棵冗余树，就直接等于真多跑一个满预算微批次**。与此同时，数据并行（DP）跨 $R$ 张卡每一步都要同步，**真正卡住整步耗时的是最慢的那张卡（straggler rank makespan）**：

$$T_{\text{GPU}} = \max_{r \in \{0,\dots,R-1\}} \sum_{t:\, r_t = r} C_{\text{tree}}(U_t), \qquad C_{\text{tree}}(U_t) = U_t + 0.6 \frac{U_t^2}{M} + 0.08 M$$

这里藏着一个**耦合矛盾**，现有两大主流开源 RL 框架各踩了一半坑：
1. **`verl` 官方 `karmarkar_karp`（前缀盲平衡）**：只看单条序列长度做多路数划分平衡。结果就是同前缀的 rollout 被生生拆散，去重率极差（24 组 Held-Out 平均 `Unique Token Ratio = 0.9458`），GPU 几乎全在重复算前缀，综合加速比仅 `0.8855×`。
2. **`AReaL` 官方 `_greedy_build_tries`（到达顺序 First-Fit + 轮询发卡）**：按随机到达顺序把序列往现有字典树里硬塞，塞满就新开一棵，然后 `idx % num_ranks` 轮询发卡。在异步交错/分支 batch 下，亲兄弟序列经常错开进不同树（`Unique Token Ratio = 0.7826`），加上不同树大小差异巨大，`Rank Balance` 掉到 **`0.9071`**，Python 字典树构造成本还要花 **`49.65 ms`**。

---

## 二、怎么零 API 成本榨干异构算力？两阶段架构 + 两个亲手踩出来的真实坑

我们没有花一分钱买外部 API，而是直接利用 Antigravity 原生并行工作流，把 **`Gemini Flash`**（高通量探索/Diff 手术）和 **`Gemini Pro`**（跨岛架构重组）接入 OpenEvolve 原生的文件系统队列 `llm.manual_mode = True`，并在 4 个独立进化岛（`Island 0=AReaL`, `Island 1=verl`, `Island 2=Lex+FFD+LPT`, `Island 3=Subtree+BestFit+LPT`）上跑进化。

实战中我们还抓住并修掉了两个极易让实验失效的工程暗坑（**所有发现均有日志和单测实证**）：
1. **暗坑一：OpenEvolve 默认 `max_code_length = 10000` 静默砍掉 99% 高质量候选**  
   第一轮跑完 80 次 Flash+Pro 调用后，检查日志 `openevolve_20261127_093929.log` 才发现：**79 / 80** 份生成的算法因为代码长度在 `12,867..43,613` 字符之间，评测前就被 `Config.max_code_length = 10000` 直接拒收了！好在队列文件全量落盘，我们离线全部捞回测试（80 份全部可编译、75 份 34 组全过），挑出 Train Pareto 前 4 名（`#65`, `#52`, `#74`, `#67`），把上限改到 `100000` 并切入 **`Diff 模式（SEARCH/REPLACE）`** 跑通了真正的多代累计进化（Stage-2）。
2. **暗坑二：Python `bool <: int` 引发的幽灵指标污染 & 零泄漏铁律**  
   在前置审计中顺手给上游 `codelion/openevolve` 修掉了 `isinstance(True, int) == True` 与 `NaN/Inf` 静默污染进化分数的问题（9 个文件 + 10 项测试已打包 ready-to-PR）；同时在 `PrefixPack-RSI` 全程严格执行 **“只准按 10 组 Train 分数选模型，24 组 Held-Out（含 OOD `R=16`）完全锁死审计”** 的零泄漏纪律。

---

## 三、全量实测成绩单（同进程 1 次预热 + 3 次计时取中位数）

完整数据见 [FINAL_BENCHMARK_REPORT.md](file:///Users/peter/Documents/智能引擎/rsi-research/prefix_pack_rsi/results/FINAL_BENCHMARK_REPORT.md)：

### 1. 主榜（10 组 Train + 24 组 Held-Out）
| 方法 | Train Score | Held-Out Score | **Held-Out 加速 (vs AReaL)** | **Held-Out 加速 (vs verl)** | 最差组加速 | Unique Token Ratio | Rank Balance | CPU 中位耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `verl` 官方 (`karmarkar_karp`) | `0.7661` | `0.8157` | `0.8855×` | `1.0000×` | `0.6529×` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL` 官方 (`_greedy_build_tries`) | `0.9843` | `0.9615` | `1.0000×` | `1.1293×` | `1.0000×` | `0.7826` | `0.9071` | `49.65 ms` |
| 人工基线 (`Lex+FFD+LPT`) | `1.3514` | `1.4418` | `1.5844×` | `1.7892×` | `1.1091×` | `0.5058` | `0.8996` | `0.90 ms` |
| 人工最强基线 (`Subtree+BestFit+LPT`) | `1.3657` | `1.4731` | `1.6292×` | `1.8399×` | `1.1091×` | `0.4929` | `0.8961` | `3.76 ms` |
| `Zero-Shot Gemini Pro` (3 次最佳) | `1.4787` | `1.6427` | `1.8425×` | `2.0807×` | `1.1767×` | `0.4946` | `0.9876` | `6.03 ms` |
| `PrefixPack-RSI` 第一阶段 (`#65`, Gen 1) | `1.4987` | `1.6419` | `1.8414×` | `2.0795×` | `1.1764×` | `0.4939` | `0.9869` | `5.65 ms` |
| **`PrefixPack-RSI` Stage-2 (`bff870e3`, Diff)** | `1.4948` | **`1.6453`** | **`1.8462×`** | **`2.0850×`** | `1.1765×` | **`0.4938`** | **`0.9892`** | **`6.47 ms`** |

一个非常硬核的实验对照结果就在表里：**单靠 80 次第 1 代采样（`#65`），Held-Out 其实还略微输给 `Zero-Shot Gemini Pro`（`1.8414×` vs `1.8425×`）；而一旦打开多代 Diff 进化（Stage-2 `bff870e3`），模型在没有见过 Held-Out 的前提下，反超了所有基线和 Zero-Shot Pro。**

### 2. OOD 跨卡规模泛化（训练仅见过 `R=4, 8`，未见过 `R=16`）
| 卡数 (`num_ranks`) | 工作负载数 | 人工基线 (`Subtree`) | `Zero-Shot Pro` | `Stage-2 (bff870e3)` |
| :---: | :---: | :---: | :---: | :---: |
| `R=4` | 6 | `1.4941×` (bal `0.9705`) | `1.5833×` (bal `0.9997`) | **`1.5874×`** (bal **`1.0000`** 满分平衡) |
| `R=8` | 9 | `1.6563×` (bal `0.9249`) | `1.8416×` (bal `0.9972`) | **`1.8428×`** (bal `0.9956`) |
| **`OOD R=16`** | 9 | `1.6977×` (bal `0.8178`) | `2.0394×` (bal `0.9700`) | **`2.0456×`** (bal **`0.9756`**) |

卡数拉到训练集中从未出现过的 16 卡时，人工 LPT 启发式的负载平衡跌到 `0.8178`，而 `bff870e3` 依旧稳在 **`0.9756`**、加速 **`2.0456×`**。其中在 `tau2_multi_turn_branching`（多轮分支工具调用）上从 Zero-Shot Pro 的 `1.9614×` 推高到 **`1.9896×`**；在 `interleaved_async_rollouts` 达到 **`2.1052×`**。

![榜单与速度延迟帕累托前沿](figures/fig1_leaderboard_pareto.svg)
![分场景表现与 OOD 跨卡扩展性](figures/fig2_regime_and_ood_scaling.svg)
![OpenEvolve 10k 截断悬崖与 Stage-2 多代进化轨迹](figures/fig3_max_length_cliff_and_evolution.svg)

### 3. 单卡无侵入替换实测（`num_ranks=1` 直接替换 AReaL `_greedy_build_tries`）
即便先不做多卡联合调度，**仅在 `AReaL` `tree.py` 里单卡 1:1 替换贪心 First-Fit**（[single_rank_areal_parity.json](file:///Users/peter/Documents/智能引擎/rsi-research/prefix_pack_rsi/results/single_rank_areal_parity.json)）：
- AReaL 原生记录的 `tree_token_ratio`：从 **`0.7826` 砍到 `0.4855`（`-38.0%`）**；
- 平均每批打包树数量：从 **`44.42` 降到 `31.75`（`-28.5%`）**，显著减少无效核启动与跨卡 dummy 树对齐；
- Python CPU 打包延迟：从 **`44.26 ms` 压到 `3.87 ms`（快 `11.44×`）**，单卡 `C_tree` 理论加速 **`1.711×`**。

---

## 四、AI 到底进化出了什么“神仙操作”？（`#65 -> e3edde79 -> bff870e3` 血统拆解）

对照 [champion_lineage.json](file:///Users/peter/Documents/智能引擎/rsi-research/prefix_pack_rsi/results/stage2_rsi/champion_lineage.json)，整个三代进化链路清清楚楚，不是瞎调参，而是**先推导解析理论阈、再重构多卡组合优化器**：
1. **`Gen 0`（`#65` 底座）**：字典序 + 完全重复序列零成本合并 + 倍增二分 LCP + $O(1)$ Sparse-Table RMQ + 多路初始化（自底向上 LCP 栈分治 + 连续前缀 DP）+ 局部合并/切分/单序列迁移 + straggler 劈树。
2. **`Gen 1`（`e3edde79`, 5 个 diff 块）**：
   - 直接推导出成本函数下每个前缀深度 $d$ 的**理论最优残差负载** $e_{\text{opt}}(d) = \sqrt{\frac{0.08M + d + \frac{0.6}{M}d^2}{0.6/M}}$，直接跳到最优桶数 $b_{\text{start}}$ 开始搜（超过 8 个桶自动切最小堆 WFD）；
   - 推导并硬编码两个解析阈值：`split_u_thresh = (0.08 / 0.3) * M^2`（树大小超过约 $0.516M$ 才值得劈开抵消 $0.08M$ 启动开销）和 `zero_lcp_limit = (0.08 / 1.2) * M^2`（无公共前缀的两棵小树仅当 $u_i u_j$ 足够小时合并才划算）。
3. **`Gen 2`（`bff870e3`, 4 个 diff 块）**：
   - 预计算连通分量 ID `comp` 与相邻最大 LCP 上界 `max_adj`，在大量无效的序列迁移探测前用 `min_dx = len(x) - max_adj[x]` 做 $O(1)$ 剪枝；
   - 给连续 DP 加上单调左指针 `l_min = best_l`，给 `split_pass` 加上“抽离中间无共享后缀整段（`best_ext`）”；
   - **升级跨卡调度器（专门吃掉 `R=8, 16` 尾延迟）**：引入双指针排序搜索的 **2-for-2 成对交换**、跨 3 张卡的 **2 跳接力迁移（`r_max -> r1 -> r_min`）**，并在残余不平衡 $>0.15\%$ 时触发 **Multifit 二分目标负载装箱 + 配对扰动 LPT 重启**；
   - 把 `straggler_optimize` 收敛阈值收严到 `0.2%`，并允许把最忙卡的序列挪往前 3 闲的 rank 而非死盯 `r_min`。

---

## 五、直接拿来用 + 一键复现

我们已经把冠军算法封装成零第三方依赖、纯 Python 标准库的即插即用模块，并提供了与 `AReaL` `tree.py` 接口对齐的适配器：
- 调度模块：[prefix_pack_scheduler.py](file:///Users/peter/Documents/智能引擎/rsi-research/prefix_pack_rsi/areal_pr_module/prefix_pack_scheduler.py)（提供 `pack_prefix_trees` 与 `pack_sequences_for_areal_tree_attn`）
- 回归与契约测试：[test_prefix_pack_scheduler.py](file:///Users/peter/Documents/智能引擎/rsi-research/prefix_pack_rsi/areal_pr_module/test_prefix_pack_scheduler.py)

```bash
# 运行全部基准校验 + AReaL PR 模块契约/压测/性能回归测试
/Users/peter/Documents/智能引擎/rsi-research/openevolve/.venv/bin/pytest -s \
  rsi-research/prefix_pack_rsi/test_benchmark.py \
  rsi-research/prefix_pack_rsi/areal_pr_module/test_prefix_pack_scheduler.py
```

**坦诚边界说明**：本轮验证中“每棵树去重节点数与分卡约束”是 100% 形式化精确校验（`34/34 + 28/28` 全部通过），而单卡 GPU 步耗时采用的是物理建模代价公式 $C_{\text{tree}}(U_t) = U_t + 0.6 U_t^2/M + 0.08 M$；下一步最值得补的一刀，就是把 `prefix_pack_scheduler.py` 直接挂进 8×/16× H100 跑真实 Tree Attention Kernel + NCCL 端到端实测。
