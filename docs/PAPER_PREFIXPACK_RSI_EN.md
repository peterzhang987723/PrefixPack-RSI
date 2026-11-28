# PrefixPack-RSI: Evolving Joint Prefix-Tree Packing and Multi-Rank Schedulers for Distributed LLM Reinforcement Learning

**Author:** Shoufa Zhang (`peterzhang987723`)  
**Repository:** https://github.com/peterzhang987723/PrefixPack-RSI  
**Date:** November 2026

---

## Abstract

Post-training and Reinforcement Learning (RL) for Large Reasoning and Agentic Models increasingly executes tree-structured rollouts—multi-turn tool-use trajectories ($\tau^2$-style branching), Group Relative Policy Optimization (GRPO) cohorts, asynchronous interleaved rollouts, and heavy-tailed agent episodes—that share extensive token prefixes. Yet production RL frameworks treat prefix-tree compression and distributed data-parallel (DP) rank scheduling as disconnected heuristics. Length-balanced packings (e.g., `verl`'s Karmarkar–Karp scheduler) ignore shared prefixes, inflating effective attention tokens (`0.9458` unique token ratio), while arrival-order prefix-trie packings paired with round-robin rank assignment (e.g., `AReaL`'s `_greedy_build_tries`) suffer severe rank stragglers (`0.9071` balance) and poor trie grouping (`0.7826` unique ratio).

We present **PrefixPack-RSI**, a recursive self-improvement (RSI) pipeline that bridges **OpenEvolve** (`manual_mode`) to zero-external-API-cost heterogeneous `Gemini Flash` and `Gemini Pro` agents via multi-island MAP-Elites and surgical diff-based evolution. Evaluated under a strict zero-held-out-leakage protocol against pinned upstream baselines (**AReaL** commit `d0e216f7` and **verl** commit `8612d029`) across 10 training and 24 locked held-out RL workloads plus 28 boundary/fuzz stress cases (`62/62` valid), our Stage-2 evolved scheduler (`bff870e3`, 55,487 bytes pure Python stdlib) achieves:
- **`1.8462×`** held-out geometric GPU step speedup over official **AReaL** (up to **`2.1052×`** on interleaved async rollouts and **`1.9896×`** on multi-turn branching),
- **`2.0850×`** held-out geometric GPU step speedup over official **verl**,
- **`0.9892`** mean DP rank balance (reducing unique token ratio from `0.9458`/`0.7826` down to **`0.4938`**) at **`6.47 ms`** median CPU scheduling latency (`7.67×` faster than AReaL's `49.65 ms`),
- Out-of-distribution rank scaling from $R \in \{4, 8\}$ training to unseen **$R = 16$** achieving **`2.0456×`** speedup over AReaL (`0.9756` rank balance vs. `0.8178` for a strong human baseline), outperforming our best of three **Zero-Shot Gemini Pro** baselines (`1.8425×` vs. AReaL, `1.6427` vs. `1.6453` held-out score).

---

## 1. Introduction

In modern RL post-training (GRPO, multi-turn tool-use, SWE-agent trajectories), a single rollout batch of $N$ sequences routinely contains deep tree-structured prefix sharing. Tree Attention avoids redundant computation over shared prefix tokens by packing multiple sequences into compressed prefix tries up to a per-tree token budget $M$ (`max_tokens_per_tree`). However, distributed RL training synchronizes gradients across $R$ data-parallel GPU ranks every step: step latency is gated by the slowest rank (straggler makespan), not average rank work.

Production open-source systems miss a large fraction of available throughput because they solve only half of the coupled problem:
1. **Prefix-blind DP load balancing (`verl`, `verl/utils/seqlen_balancing.py`):** Applies Karmarkar–Karp multi-way partitioning to raw sequence lengths. Because sequences sharing identical prefixes are scattered across different ranks or non-trie microbatches, almost every prefix token is recomputed (`0.9458` unique token ratio on our 24 held-out workloads).
2. **Arrival-order greedy trie construction (`AReaL`, `areal/models/tree_attn/tree.py`):** Scans sequences in shuffled arrival order using First-Fit against trie node capacity $M$, then assigns trees round-robin (`idx % num_ranks`). When async/shuffled rollouts arrive interleaved, sibling branches land in different trees (`0.7826` unique token ratio) and heterogeneous tree sizes create severe DP imbalance (`0.9071` rank balance), while Python dictionary trie construction incurs `49.65 ms` median CPU overhead.

Can evolutionary code search—guided by a formal partition/trie verifier and a physics-grounded cost model—automatically discover joint trie-construction, quadratic-cost splitting, and multi-rank scheduling algorithms that surpass both human-engineered heuristics and zero-shot frontier reasoning models?

We answer in the affirmative through **PrefixPack-RSI**, making four concrete contributions:
1. **Formal Zero-Reward-Hacking Benchmark:** An exact $O(\sum |s| \log n)$ compressed prefix-trie equivalence verifier (`exact_trie_token_count`, cross-checked with zero discrepancy against a reference dictionary trie across 100 random batches) coupled with a physics-grounded Transformer tree cost model and 34 deterministic RL workloads across 5 regimes (`10` train, `24` locked held-out, including OOD $R=16$).
2. **Zero-Cost Heterogeneous Multi-Island RSI + Empirical Systems Fixes:** We bridge OpenEvolve's filesystem `manual_mode` queue to concurrent `Gemini Flash` (breadth/diff mutations) and `Gemini Pro` (architectural crossovers) agents, diagnosing and resolving two real infrastructure failure modes: OpenEvolve's silent `max_code_length=10000` truncation (`79/80` candidates dropped in Round 1 until raised to `100000`) and Python `bool <: int` metric corruption in upstream `openevolve`.
3. **Closed-Form Physics + Multi-Rank Algorithmic Discoveries:** Across Round-1 exploration and Stage-2 diff-mode evolution (`Gen 0 -> Gen 1 -> Gen 2`), RSI independently derived analytical split/merge quadratic cost thresholds ($U^2 > \frac{0.08}{0.3}M^2$, $u_i u_j < \frac{0.08}{1.2}M^2$), monotonic contiguous DP, $O(1)$ disjoint-component pruning, and a multi-rank scheduler combining 2-for-2 pair swaps, 3-rank 2-hop relays, multifit binary-search restarts, and straggler-triggered tree splitting.
4. **Drop-In Upstream Artifact:** A zero-dependency pure Python stdlib module (`areal_pr_module/prefix_pack_scheduler.py`) ready for integration into `AReaL` and `verl`, verified across all `34/34` benchmark workloads and `28/28` adversarial/edge cases.

---

## 2. Problem Formulation & Cost Model

Given $N$ token sequences $S = \{s_0, \dots, s_{N-1}\}$ (`1 <= len(s_i) <= M`), maximum per-tree unique trie node capacity $M$, and $R$ data-parallel ranks, a valid packer returns a non-empty list of tuples $\{(r_t, I_t)\}_{t=1}^T$ satisfying:
1. $\bigsqcup_{t=1}^T I_t = \{0, \dots, N-1\}$ (exact partition: every sequence index appears once),
2. $r_t \in \{0, \dots, R-1\}$ and $I_t \neq \emptyset$,
3. $U(I_t) \le M$, where $U(I_t)$ is the exact number of nodes in the compressed prefix trie built over $\{s_i : i \in I_t\}$.

**Exact Lexicographical Trie Theorem.** If sequences in $I_t$ are sorted lexicographically as $s_{\pi(1)} \le \dots \le s_{\pi(k)}$, the exact trie node count equals:
$$U(I_t) = |s_{\pi(1)}| + \sum_{j=2}^{k} \left(|s_{\pi(j)}| - \operatorname{LCP}(s_{\pi(j-1)}, s_{\pi(j)})\right)$$
which reduces any trie node count query to range-minimum queries over adjacent LCP values.

**Transformer Tree Cost & Distributed Step Makespan.** Processing a packed tree of $U_t$ unique tokens on a GPU rank combines linear projection/FFN work, quadratic self-attention cost over active tree tokens normalized by the capacity budget $M$, and a fixed per-tree kernel/microbatch launch overhead:
$$C_{\text{tree}}(U_t) = U_t + 0.6 \frac{U_t^2}{M} + 0.08 M$$
For data-parallel step synchronization across $R$ ranks, the step GPU makespan and rank balance are:
$$T_{\text{GPU}} = \max_{r \in \{0,\dots,R-1\}} \sum_{t:\, r_t = r} C_{\text{tree}}(U_t), \qquad \text{Balance} = \frac{\frac{1}{R}\sum_{r} \sum_{t: r_t=r} C_{\text{tree}}(U_t)}{T_{\text{GPU}}}$$

**Composite Score (Train-Only Selection Objective).** For workload $w$, let $S_w = T_{\text{GPU},w}^{\text{AReaL}} / T_{\text{GPU},w}$ be the speedup over pinned official `AReaL`, modulated by a smooth CPU latency factor $f_{\text{cpu}}(t_w) = (1 + \max(0, t_w - 15\,\text{ms}) / 150\,\text{ms})^{-1}$ via $w_{\text{score}} = S_w (0.85 + 0.15 f_{\text{cpu}})$. Suite score combines $70\%$ geometric mean and $30\%$ worst-case workload score:
$$\text{CombinedScore} = 0.7 \left(\prod_{w} w_{\text{score}}\right)^{1/|W|} + 0.3 \min_{w} w_{\text{score}}$$

---

## 3. Methodology: Two-Stage Zero-Cost OpenEvolve RSI

### 3.1 Strict Zero-Leakage Protocol
All prompt feedback, MAP-Elites island selection, Round-1 harvesting, and Stage-2 lineage ranking access **only the 10 training workloads** (`R in {4, 8}`). The **24 held-out workloads** (including all 9 unseen `R=16` workloads and larger batch sizes up to $M=4096$) remain strictly locked during evolution and selection; even the Zero-Shot Gemini Pro baseline (`Best of 3`) is selected strictly by `train["combined_score"]`.

### 3.2 Pinned Upstream Baselines & Human Seed Engineering
We pin two official open-source implementations directly from GitHub:
- **AReaL Official:** `areal-project/AReaL` commit `d0e216f7a8bc3f794de45ea290325843443cae7e` (`areal/models/tree_attn/tree.py`, `_greedy_build_tries`) + round-robin DP rank assignment.
- **verl Official:** `verl-project/verl` commit `8612d0292c38dbe7b104a8c783594f5c57119fa7` (`verl/utils/seqlen_balancing.py`, `karmarkar_karp` length-balanced DP partitioning).

We also construct two human-designed hybrid baselines (`Lex+FFD+LPT` and `Subtree+BestFit+LPT`) to populate 4 diverse OpenEvolve islands (`Island 0`: AReaL, `Island 1`: verl, `Island 2`: Lex+FFD+LPT, `Island 3`: Subtree+BestFit+LPT).

### 3.3 Stage 1 (80-Call Full-Rewrite Search) vs. Stage 2 (Multi-Gen Diff Evolution)
- **Stage 1 & `max_code_length` Discovery:** We ran 80 asynchronous Flash+Pro full-rewrite calls (70 `Flash`, 10 `Pro`) via OpenEvolve `manual_mode`. Auditing OpenEvolve's logs revealed that 79/80 generated candidates exceeded OpenEvolve's default `max_code_length = 10000` (`12,867..43,613` chars) and were silently discarded pre-evaluation. Because `manual_mode` preserves every `.answer.json` artifact, offline recovery evaluated all 80 candidates cleanly: `80/80` parsed, `79/80` passed train validation, and `75/80` passed all `34/34` train + held-out workloads. Queue candidate `#65` (`33,110` chars) led Train (`1.4987`) and formed Stage 2's Pareto root alongside `#52` (highest rank balance `0.9985`), `#74` (`1.4942`, `1.91 ms` CPU), and `#67` (`1.4894`, fastest top-tier CPU `1.19 ms`).
- **Stage 2 (True Multi-Generation Diff Evolution):** Raising `max_code_length = 100000` and enabling `diff_based_evolution = True` across 4 migrating islands unlocked cumulative `SEARCH/REPLACE` refinement (`Gen 0 -> Gen 1 -> Gen 2` champion `bff870e3`, `55,487` chars, captured across 24 iterations and MAP-Elites migration through generation 6 before runtime termination).

---

## 4. Experimental Setup

- **Training Suite (10 workloads):** Two workloads each across 5 regimes (`tau2_multi_turn_branching`, `grpo_group_rollout`, `interleaved_async_rollouts`, `heavy_tail_swe_agent`, `tight_capacity_bin_trap`) with $R \in \{4, 8\}$ and $M \in \{1024, 1536, 2048\}$.
- **Locked Held-Out Suite (24 workloads):** Unseen seeds, deeper prefix trees, larger capacities $M \in \{1024, 1536, 2048, 3072, 4096\}$, and out-of-distribution $R = 16$ (`9` workloads at `R=16`, `9` at `R=8`, `6` at `R=4`).
- **Apples-to-Apples Timing Methodology:** All 7 competitors execute sequentially in a single Python 3.12 process (Apple M1 arm64) with 1 unmeasured warmup pass followed by 3 timed passes; we report per-workload median CPU latency and exact deterministic GPU makespans/speedups (`results/FINAL_BENCHMARK_REPORT.md`).

---

## 5. Quantitative Results

### 5.1 Main Leaderboard (10 Train + 24 Locked Held-Out)

| Method | Chars | Train Score | Held-Out Score | Held-Out vs AReaL | Held-Out vs verl | Min Held-Out vs AReaL | Unique Token Ratio | Rank Balance | Median CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `verl` Official (`karmarkar_karp`) | `2,805` | `0.7661` | `0.8157` | **`0.8855×`** | **`1.0000×`** | `0.6529×` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL` Official (`_greedy_build_tries`) | `1,294` | `0.9843` | `0.9615` | **`1.0000×`** | **`1.1293×`** | `1.0000×` | `0.7826` | `0.9071` | `49.65 ms` |
| Human Baseline (`Lex+FFD+LPT`) | `1,567` | `1.3514` | `1.4418` | **`1.5844×`** | **`1.7892×`** | `1.1091×` | `0.5058` | `0.8996` | `0.90 ms` |
| Human Baseline (`Subtree+BestFit+LPT`) | `2,634` | `1.3657` | `1.4731` | **`1.6292×`** | **`1.8399×`** | `1.1091×` | `0.4929` | `0.8961` | `3.76 ms` |
| Zero-Shot Gemini Pro (Best of 3) | `45,014` | `1.4787` | `1.6427` | **`1.8425×`** | **`2.0807×`** | `1.1767×` | `0.4946` | `0.9876` | `6.03 ms` |
| PrefixPack-RSI Round-1 (`#65`, Gen 1) | `33,110` | `1.4987` | `1.6419` | **`1.8414×`** | **`2.0795×`** | `1.1764×` | `0.4939` | `0.9869` | `5.65 ms` |
| **PrefixPack-RSI Stage-2 (`bff870e3`, Diff)** | `55,487` | `1.4948` | **`1.6453`** | **`1.8462×`** | **`2.0850×`** | `1.1765×` | **`0.4938`** | **`0.9892`** | `6.47 ms` |

Notice how **Round-1 `#65` alone slightly lagged Zero-Shot Gemini Pro on Held-Out (`1.8414×` vs. `1.8425×`)**, whereas **Stage-2 Diff evolution (`bff870e3`) surpassed Zero-Shot Pro simultaneously on Held-Out Score (`1.6453` vs. `1.6427`), GPU speedup vs. AReaL (`1.8462×` vs. `1.8425×`), GPU speedup vs. verl (`2.0850×` vs. `2.0807×`), unique token compression (`0.4938` vs. `0.4946`), and rank balance (`0.9892` vs. `0.9876`)** while running `7.67×` faster on CPU than official `AReaL` (`6.47 ms` vs. `49.65 ms`).

### 5.2 Per-Regime Breakdown (24 Held-Out Workloads)

| Workload Regime (#) | Human (`Subtree+BestFit`) | Zero-Shot Pro | Stage-2 (`bff870e3`) |
| :--- | :---: | :---: | :---: |
| `grpo_group_rollout` (5) | `1.6034×` (bal `0.9153`) | `1.7892×` (bal `0.9955`) | `1.7826×` (bal `0.9916`) |
| `heavy_tail_swe_agent` (5) | `1.4551×` (bal `0.9015`) | `1.6306×` (bal `0.9924`) | `1.6197×` (bal `0.9845`) |
| `interleaved_async_rollouts` (5) | `1.7940×` (bal `0.8783`) | `2.0918×` (bal `0.9817`) | **`2.1052×`** (bal `0.9880`) |
| `tau2_multi_turn_branching` (5) | `1.7061×` (bal `0.8647`) | `1.9614×` (bal `0.9738`) | **`1.9896×`** (bal **`0.9876`**) |
| `tight_capacity_bin_trap` (4) | `1.6018×` (bal `0.9270`) | `1.7571×` (bal `0.9964`) | `1.7558×` (bal `0.9957`) |

The largest Stage-2 improvements concentrate on complex hierarchical branching (`tau2_multi_turn_branching`: `+0.0282×` over Zero-Shot Pro, lifting balance from `0.9738` to `0.9876`) and asynchronous interleaved trajectories (`2.1052×`).

### 5.3 Out-of-Distribution Rank Scaling ($R = 4 \to 8 \to \text{OOD } 16$)

| Rank Count | # Workloads | Human (`Subtree+BestFit`) | Zero-Shot Pro | Round-1 (`#65`) | **Stage-2 (`bff870e3`)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `R=4` | 6 | `1.4941×` (bal `0.9705`) | `1.5833×` (bal `0.9997`) | `1.5868×` (bal `0.9997`) | **`1.5874×`** (bal **`1.0000`**) |
| `R=8` | 9 | `1.6563×` (bal `0.9249`) | `1.8416×` (bal `0.9972`) | `1.8399×` (bal `0.9940`) | **`1.8428×`** (bal `0.9956`) |
| `OOD R=16` | 9 | `1.6977×` (bal `0.8178`) | `2.0394×` (bal `0.9700`) | `2.0350×` (bal `0.9712`) | **`2.0456×`** (bal **`0.9756`**) |

Whereas the static human LPT scheduler collapses to `0.8178` rank balance at unseen $R=16$, Stage-2 `bff870e3` maintains **`0.9756`** balance and scales to **`2.0456×`** speedup (`+0.0106×` over Round-1 `#65` and `+0.0062×` over Zero-Shot Pro). On all 6 held-out `R=4` workloads, `bff870e3` reaches **`1.0000`** rank balance.

![Leaderboard & Speed-Latency Pareto](figures/fig1_leaderboard_pareto.svg)
![Per-Regime Breakdown & OOD Rank Scaling](figures/fig2_regime_and_ood_scaling.svg)
![OpenEvolve max_code_length Cliff & Stage-2 Trajectory](figures/fig3_max_length_cliff_and_evolution.svg)

### 5.4 Single-Rank `AReaL` Drop-In Parity (`num_ranks = 1`)
Even without cross-rank DP pre-scattering (`num_ranks = 1`, replacing only `_greedy_build_tries` inside `areal/models/tree_attn/tree.py`), `pack_sequences_for_areal_tree_attn` cuts AReaL's exact logged `tree_token_ratio` (`tree.py:396`) across all 24 held-out batches from **`0.7826` down to `0.4855`** (`-38.0%`), reduces average packed tree count from **`44.42` down to `31.75`** (`-28.5%`), speeds up Python CPU packing from **`44.26 ms` to `3.87 ms`** (**`11.44×`** faster), and yields **`1.711×`** single-rank `C_tree` geometric speedup (`results/single_rank_areal_parity.json`).

### 5.5 Boundary, Edge-Case & Adversarial Fuzz Verification
`bff870e3` passed **`34/34`** train+heldout workloads and **`28/28`** adversarial/boundary stress tests (`N=1`, identical sequences, fully disjoint sequences, exact capacity `len(s)==M`, single-rank `R=1`, many-rank `R=32`, single huge sequence + 150 tiny sequences, and 20 random fuzz batches) with zero contract violations.

### 5.6 Real NVIDIA L4 Hardware Validation (`AReaL` Official Triton `tree_attention`)
To eliminate surrogate-only evaluation risk, we evaluated our scheduler end-to-end against pinned `areal/models/tree_attn/triton_kernel.py` (`d0e216f7`) on a live **NVIDIA L4 GPU (`22.0 GB` VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`)** executing Forward+Backward passes through a Qwen3/Llama3-8B `bfloat16` decoder block (`H=32, H_KV=8, D=128, hidden=4096, inter=12288`) across all `24` locked held-out RL workloads (`results/AREAL_L4_GPU_REPORT.md`):
- **Numerical Equivalence (`bf16`, `128` sequences):** `max_abs_diff = 0.000977`, `mean_abs_diff = 0.000236` (`PASS`).
- **Single-Rank Drop-In (`pad_to_maximum=True`) vs. Official AReaL:** **`1.3771×`** geometric mean CUDA Fwd+Bwd wall-clock speedup (up to `2.078×` on `heldout_async_0_r4`: `1554.292 ms -> 747.986 ms`).
- **Single-Rank Dynamic 512-Token Buckets (`pad_to_maximum=False`) vs. Official AReaL:** **`1.4993×`** geometric mean speedup (**`24/24` held-out workloads won**; **`2.4518×`** faster than length-packed dense SDPA without prefix compression).
- **Multi-Rank DP Makespan (`R in {4, 8, 16}`):** **`1.262×`** faster real-kernel step makespan (peak `1.9653×` on `heldout_async_0_r4`, `1.6352×` on `heldout_async_4_r16`, `1.5157×` on `heldout_tau2_multi_turn_branching_2_r16`).
- **Hardware Bucketing Finding & Kernel Optimization:** Under `pad_to_maximum=True`, balanced splits on `heavy_tail_2/3/4` add padded tail work (`0.7928×–0.9862×`), whereas 512-token dynamic bucketing recovers **`1.26×–1.31×`** speedup across every heavy-tail batch. Additionally, replacing `triton_kernel.py:compute_packed_mask`'s scalar `torch.tensor(1)` loop with bit-exact vectorized `np.uint64 -> np.int64` DP speeds CPU bitmask precomputation by **`7.1×`**. Both findings—together with `openevolve#625` merged into `main`—have been reported upstream (`areal-project/AReaL#2014`).

---

## 6. Anatomy of the Evolved Algorithm (`#65 -> e3edde79 -> bff870e3`)

Inspecting `results/stage2_rsi/champion_lineage.json` reveals concrete algorithmic breakthroughs across generations rather than superficial constant tuning:
1. **Gen 0 (`#65`) Architecture:** Lexicographical sorting with exact duplicate deduplication (`0` merge cost), exponential/binary-slice LCP, $O(1)$ Sparse-Table RMQ, multi-start initializers (LCP-stack bottom-up WFD/FFD + contiguous prefix DP), local refine passes (merge/split/sequence-move), and straggler splitting.
2. **Gen 1 (`e3edde79`, iter 2, 5 diffs):** Derived the exact marginal excess optimum $e_{\text{opt}}(d) = \sqrt{\frac{0.08M + d + \frac{0.6}{M}d^2}{0.6/M}}$ to warm-start WFD bin-count search (with min-heap acceleration for $>8$ bins); derived exact analytical quadratic split threshold `split_u_thresh = (0.08 / 0.3) * M^2` ($U \gtrsim 0.516M$) and zero-LCP merge profitability threshold `zero_lcp_limit = (0.08 / 1.2) * M^2`; enabled parallel greedy pair merges and solo item extraction.
3. **Gen 2 (`bff870e3`, iter 18, 4 diffs):**
   - **Precomputed disjoint component IDs (`comp`) and neighbor LCP upper bounds (`max_adj`)** for $O(1)$ pruning of infeasible/unprofitable `delta_add` queries (`min_dx = len(x) - max_adj[x]`).
   - **Monotonic lower-pointer optimization (`l_min = best_l`)** in `build_contiguous_dp()` plus **middle-component extraction (`best_ext`)** in `split_pass()`.
   - **High-$R$ Multi-Rank Scheduler Upgrades (`schedule_ranks`):** Added sorted two-pointer **2-for-2 swaps** targeting half the rank load gap, **3-rank 2-hop relay chains (`r_max -> r1 -> r_min`)**, and **Multifit binary-search makespan packing + pair-swapped LPT restarts** when residual imbalance exceeds `0.15%`.
   - **Multi-Target Straggler Optimization (`straggler_optimize`):** Tightened termination to `0.2%` gap (`0.002 * l_max`) and allowed moving sequences from `r_max` to the top-3 lightest ranks rather than only `r_min`.

---

## 7. Limitations & Future Work

- **Single-GPU L4 vs. Multi-Node Cluster Execution:** Single-GPU CUDA Forward+Backward equivalence and wall-clock speedups against AReaL's official `triton_kernel.py` are now empirically verified across all `24/24` held-out workloads on `NVIDIA L4 (22.0 GB)`. Physical multi-node 8×/16× H100/H800 NCCL `all_reduce` end-to-end distributed runs remain future cluster-level validation.
- **CPU Optimization Opportunity:** Round-1 `#67` runs in `1.19–1.79 ms` mean CPU latency (`1.8348×` vs. AReaL), whereas `bff870e3` takes `6.47 ms` median CPU time (`7.67×` faster than AReaL's `49.65 ms` and well below our `15 ms` latency threshold). Extracting a lightweight Cython/C++ or fast-path variant of `bff870e3` is straightforward for millisecond-critical online rollout pipelines.

---

## 8. Reproducibility

```bash
# 1. Verify pinned benchmarks, Stage-2 PR module, edge cases, and report assertions
pytest -s test_benchmark.py areal_pr_module/test_prefix_pack_scheduler.py

# 2. Re-run the full 34-workload + 28-stress apples-to-apples audit
python3 final_benchmark_audit.py
```
