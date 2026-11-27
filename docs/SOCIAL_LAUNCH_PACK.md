# PrefixPack-RSI Social Launch Pack (X / Twitter + 知乎 / 公众号 / 掘金)

---

## Part A — English X / Twitter Technical Thread (6 Posts)

### Post 1/6 (Hook + Attach `fig1_leaderboard_pareto.svg` / `.png`)
Why do distributed LLM RL frameworks (`verl`, `AReaL`) leave ~2× step throughput on the table on multi-turn & GRPO rollouts?

We hooked zero-API-cost `Gemini Flash + Pro` agents into multi-island `OpenEvolve` Diff Mode (`PrefixPack-RSI`) to evolve a pure-Python stdlib scheduler from scratch.

On 24 locked held-out RL workloads against pinned official baselines (`d0e216f7` & `8612d029`):
- **1.8462×** GPU step speedup vs **AReaL** (**2.0850×** vs **verl**)
- **0.9892** DP rank balance (unique token ratio **0.9458 → 0.4938**)
- **6.47 ms** median CPU packing (`7.67×` faster than AReaL's `49.65 ms`)
- Beats **Zero-Shot Gemini Pro** (`1.8425×`) with zero held-out leakage.

Here's what actually broke — and what AI discovered across generations 🧵👇

---

### Post 2/6 (Problem Intuition)
In Tree-Attention RL (GRPO, multi-turn tool use, async rollouts), existing frameworks solve only half the problem:

- **`verl` (`karmarkar_karp`)**: Balances raw sequence lengths across ranks — completely blind to shared prefixes (`0.9458` unique token ratio = redundant prefix compute).
- **`AReaL` (`_greedy_build_tries`)**: Packs tries by arrival order First-Fit, then round-robins across ranks (`0.7826` unique ratio, `0.9071` rank balance, `49.65 ms` Python dict trie overhead).

Global step time is gated by the slowest rank: `max_r sum C_tree(U_t)`.

---

### Post 3/6 (Single-Rank Drop-In Surprise — Attach `fig2_regime_and_ood_scaling.svg` / `.png`)
Even as a **1-to-1 single-rank drop-in** (`num_ranks=1`) inside AReaL's `tree.py`, swapping greedy First-Fit for our evolved scheduler cuts:
- Exact `tree_token_ratio`: **`0.7826 → 0.4855`** (`-38%`)
- Packed trees per batch: **`44.42 → 31.75`** (`-28.5%`)
- CPU packing latency: **`44.26 ms → 3.87 ms`** (`11.4×` faster)

And when we train ONLY on `R ∈ {4, 8}` ranks and evaluate **OOD `R=16`**, human LPT heuristics collapse to `0.8178` rank balance — while our Stage-2 champion holds **`0.9756`** balance (**`2.0456×`** speedup vs AReaL)!

---

### Post 4/6 (Two Real Systems Bugs Caught Along the Way — Attach `fig3_max_length_cliff_and_evolution.svg` / `.png`)
Real evolutionary systems research is mostly debugging silent failures:
1️⃣ **OpenEvolve `max_code_length = 10000` cliff**: In Round 1, `79 / 80` valid Gemini-generated algorithms were `12.8k–43.6k` chars — and were silently dropped *before evaluation*! Recovering the queue and raising `max_code_length = 100000` + switching to `SEARCH/REPLACE` Diff mode unlocked true multi-gen gains (`1.8414× → 1.8462×`, surpassing Zero-Shot Pro).
2️⃣ **Upstream `bool <: int` bug in `openevolve`**: Python's `isinstance(True, int) == True` + `NaN/Inf` metrics silently corrupted evolutionary fitness scores (PR patch + tests ready for `codelion/openevolve`!).

---

### Post 5/6 (What Multi-Gen Diff RSI Actually Discovered)
From `Gen 0 (#65) → Gen 1 (e3edde79) → Gen 2 (bff870e3)`, the evolutionary search derived closed-form analytical math + multi-rank combinatorial moves:
- Analytical optimal bin excess $e_{\text{opt}}(d)$ & quadratic split/merge cutoffs ($U^2 > \frac{0.08}{0.3}M^2$)
- $O(1)$ Sparse-Table RMQ + disjoint-component upper-bound pruning
- 2-for-2 balanced swaps + **3-rank 2-hop relay chains (`r_max → r1 → r_min`)** + Multifit binary-search restarts + straggler-triggered tree splitting!

---

### Post 6/6 (Honest Caveats & Code Links)
Important caveat upfront: trie node counts (`U_t <= M`), DP partition contracts, and `tree_token_ratio` (`-38%`) are exact across **62/62** workloads & fuzz tests, while GPU step speedup (`1.8462×`) uses an analytical FLOP + launch model — next step is end-to-end 8×/16× GPU NCCL + Triton Tree Attention wall-clock benchmarking.

Zero-dependency pure stdlib PR module for AReaL, English paper draft, and reproducible scripts are all open-sourced here 👇
*(Insert GitHub repo link + AReaL RFC link + OpenEvolve PR link)*

---

## Part B — 知乎 / 微信公众号 / 掘金 开篇引流短贴

**推荐标题（A/B 测试 3 选 1）：**
1. 《零 API 费用跑通多代代码自我进化：PrefixPack-RSI 在 Agent RL 调度中跑出 1.85× AReaL / 2.09× verl》
2. 《别再手写 RL Sequence Packing 了：我用免费 Gemini + OpenEvolve 多代进化打穿了 AReaL 和 verl 的前缀调度》
3. 《比单次调用 Gemini Pro 更强！踩完 OpenEvolve 两个真坑后，AI 多代进化把多卡 RL 调度推到了 1.846×》

**知乎想法 / 朋友圈短推荐文案：**
> 做 GRPO / 多轮 Tool-Use Agent RL 时，`verl` 的长度负载均衡拆散了共享前缀（去重率 `0.946`），`AReaL` 的到达序贪心树打包又引发多卡尾延迟不均（balance `0.907`）且 CPU 打包吃掉近 `50 ms`。
>
> 我们一分钱 API 没花，用并行 `Gemini Flash + Pro` 接入 `OpenEvolve` 跑了两阶段多代 Diff 自我进化（全程严格只看 10 组训练集选型、24 组锁死测试集审计）：
> - 在 **24 组 Held-Out（含 OOD 16 卡）** 上相对 **`AReaL`** 加速 **`1.8462×`**、相对 **`verl`** 加速 **`2.0850×`**，CPU 打包压到 **`6.47 ms`**；
> - 仅做 **单卡无侵入替换（`num_ranks=1`）** 就能把 AReaL 的 `tree_token_ratio` 从 **`0.7826` 砍到 `0.4855`（`-38%`）**、CPU 提速 **`11.44×`**；
> - 反超直接调用 Zero-Shot Gemini Pro（`1.8425×`），并在未见过的 `R=16` 上稳住 `0.9756` 负载均衡；
> - 顺手还帮上游 `openevolve` 和实验框架挖出了 `max_code_length=10000` 静默拒收与 `bool <: int` 指标污染两个真 Bug。
>
> 完整长文、即插即用纯标准库 PR 代码和全部 34+28 组测试脚本都在仓库里，欢迎 Star / 交流！
