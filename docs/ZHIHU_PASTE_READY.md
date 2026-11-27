# 零 API 费用跑通多代代码自我进化：AI 自己改写的大模型 RL 调度器，实测少打包 28.5% 微批次树、排班快 11.4 倍

> **先用「批改 8 份 1000 字数学作业」30 秒听懂我们在干嘛（说人话版）**  
> 假设一道数学题题干有 **1000 字**，模型试做 8 遍交上来 8 份作业，每份都是 `[1000字同一道题] + [200字不同解法]`，要丢给 4 张昂贵的显卡去算：
> - 字节 **verl** 只管每张卡分 2 份，结果每份作业都把 1000 字题目重算一遍，**8 份共算 9600 字，白算了 7000 字废话**；
> - 蚂蚁 **AReaL** 虽然会建树合并重复前缀，但拿到乱序批次就先到先塞，且 `pad_to_maximum=True` 会把每棵树强行补齐到满容量 `M`，导致同一道题散在多棵树里，还出现快卡干等慢卡的木桶短板。
> - 我们没花一分钱买外部 API，用免费的 **Gemini Flash + Pro** 驱动 OpenEvolve 跑了多代进化，最终 AI 长出的调度器直接替换 `AReaL` 单卡接口就能**实打实少打包 28.5% 棵树（44.42 → 31.75）、少算 38.0% 重复前缀 token（0.7826 → 0.4855）、CPU 排班快 11.44×（44.26 ms → 3.87 ms）**；在 24 组锁死 Held-Out（含 OOD 16 卡）上按解析代价模型折算提速 **`1.8462×`（vs `AReaL`）/ `2.0850×`（vs `verl`）**，并全面反超直接调用 **Zero-Shot Gemini Pro**。

---

## 一、为什么主流开源 RL 框架在 Agent 场景下白烧了近一半算力？

在 GRPO、多轮工具调用（$\tau^2$-style branching）与 SWE-Agent 异步采样中，一个 batch 里的轨迹天然共享长前缀。Tree Attention 通过压缩前缀树避免重复算前缀，但在蚂蚁 `AReaL`（commit `d0e216f7`，`areal/models/tree_attn/tree.py:343-386`）中，默认开启 `pad_to_maximum=True` 并用 `dummy_trie` 对齐各卡树数——**每多裂出一棵冗余树，就是实打实多跑一个满预算微批次**。

$$T_{\text{GPU}} = \max_{r \in \{0,\dots,R-1\}} \sum_{t:\, r_t = r} C_{\text{tree}}(U_t), \qquad C_{\text{tree}}(U_t) = U_t + 0.6 \frac{U_t^2}{M} + 0.08 M$$

- **`verl` (`karmarkar_karp`)**：只按单条长度均分跨卡工作量，把同前缀序列拆散，`Unique Token Ratio = 0.9458`。
- **`AReaL` (`_greedy_build_tries`)**：按乱序到达顺序 First-Fit 塞树再轮询发卡，留存 `0.7826` 有效 token、`Rank Balance = 0.9071`，Python 字典树嵌套循环还要吃掉 `49.65 ms` CPU。

---

## 二、全量实测成绩单（严格零泄漏：仅按 10 组训练集选型，24 组锁死盲测）

| 方法 | Held-Out vs AReaL | Held-Out vs verl | Unique Token Ratio | Rank Balance | CPU 中位耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `verl` 官方 (`karmarkar_karp`) | `0.8855×` | `1.0000×` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL` 官方 (`_greedy_build_tries`) | `1.0000×` | `1.1293×` | `0.7826` | `0.9071` | `49.65 ms` |
| 人工最强基线 (`Subtree+BestFit+LPT`) | `1.6292×` | `1.8399×` | `0.4929` | `0.8961` | `3.76 ms` |
| `Zero-Shot Gemini Pro` (3 次最佳) | `1.8425×` | `2.0807×` | `0.4946` | `0.9876` | `6.03 ms` |
| Stage-1 单代收割冠军 (`#65`) | `1.8414×` | `2.0795×` | `0.4939` | `0.9869` | `5.65 ms` |
| **Stage-2 多代 Diff 冠军 (`bff870e3`)** | **`1.8462×`** | **`2.0850×`** | **`0.4938`** | **`0.9892`** | **`6.47 ms`** |

*(知乎编辑器此处拖入图片：`docs/figures/fig1_leaderboard_pareto.png`)*

更关键的是 **OOD 跨卡规模泛化**（训练只见过 `R=4, 8`，测试扩展到未见过的 `R=16`）：人工强基线在 16 卡下 Rank Balance 崩到 `0.8178`，而 Stage-2 冠军稳在 **`0.9756`**、加速 **`2.0456×`**（`R=4` 上更是 **`1.0000`** 满分均衡）；在 `interleaved_async_rollouts` 场景高达 **`2.1052×`**，全部 **`34/34` 工作负载 + `28/28` 边界/模糊测试** 零违规通过。

*(知乎编辑器此处拖入图片：`docs/figures/fig2_regime_and_ood_scaling.png`)*

---

## 三、真实踩出来的两个开源基础设施暗坑

1. **OpenEvolve 默认 `max_code_length = 10,000` 悬崖**：第一轮跑了 80 次 Flash+Pro 调用，日志显示 **79 / 80 份**优秀算法因长度在 `12,867..43,613` 字符之间在评测前被静默丢弃；离线全量抢救（75 份 34 组全过）并放宽上限至 `100,000`、切入 `SEARCH/REPLACE` Diff 模式后，多代进化反超 Zero-Shot Pro。
2. **上游 `codelion/openevolve` 的 `bool <: int` 指标污染**：Python 中 `isinstance(True, int)` 为真，布尔值和 `NaN/Inf` 会静默混入进化适应度排序。已修完 9 个核心文件 + 10 项单测（112 项回归全过），分支就绪可提 PR。

*(知乎编辑器此处拖入图片：`docs/figures/fig3_max_length_cliff_and_evolution.png`)*

---

## 四、AI 三代到底进化出了什么？

- **`Gen 0`（`#65`）**：字典序归类 + 全等序列零成本去重 + 倍增二分 LCP + $O(1)$ Sparse-Table RMQ + 多初始器 + straggler 劈树。
- **`Gen 1`（`e3edde79`）**：自己推导出解析最优桶残差 `e_opt` 与二次注意力劈树阈值 $U^2 > \frac{0.08}{0.3}M^2$（及无共享前缀小树合并阈值 $u_i u_j < \frac{0.08}{1.2}M^2$）。
- **`Gen 2`（`bff870e3`）**：预计算不相交前缀分量与相邻最大 LCP 上界剪枝；为跨卡调度器进化出 **2-for-2 双指针交换**、**3 卡 2 跳接力链（`r_max -> r1 -> r_min`）** 与 Multifit 二分目标重启，专门吃掉 8/16 卡尾延迟。

---

## 五、坦诚边界与开源地址

**坦诚边界**：每批少打包 `28.5%` 棵树（`44.42 -> 31.75`）、少算 `38.0%` `tree_token_ratio`、`11.44×` CPU 提速、`0.9892` 均衡度以及 `62/62` 契约校验全部是在精确前缀树上实锤测出；`1.8462×` / `2.0850×` 集群步加速来自物理代价模型 $C_{\text{tree}}(U_t)$，欢迎接入真实 8×/16× H100 Triton Tree Attention + NCCL 跑端到端实测。

- 开源仓库（纯 Python 标准库即插即用模块 + 完整测试）：`https://github.com/peterzhang987723/PrefixPack-RSI`
