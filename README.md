# PrefixPack-RSI: Evolving Joint Prefix-Tree Packing & Multi-Rank Schedulers for Distributed LLM RL

> **Pure Python stdlib scheduler** evolved via zero-API-cost heterogeneous `Gemini Flash + Pro` multi-island Recursive Self-Improvement (**OpenEvolve Diff Mode**), benchmarked against pinned upstream **AReaL** (`d0e216f7`) and **verl** (`8612d029`) with **strict zero held-out leakage**.

---

## Headline Results (10 Train + 24 Locked Held-Out RL Workloads)

Evaluated in a single-process **1-warmup + 3-repeat median CPU** audit with **100% exact prefix-trie & DP partition verification** (`34/34` workloads + `28/28` boundary/fuzz tests passing):

| Method | Code Chars | Held-Out vs `AReaL` | Held-Out vs `verl` | `tree_token_ratio` | Rank Balance | Median CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `verl` Official (`karmarkar_karp`) | `2,805` | `0.8855×` | `1.0000×` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL` Official (`_greedy_build_tries`) | `1,294` | `1.0000×` | `1.1293×` | `0.7826` | `0.9071` | `49.65 ms` |
| Human Baseline (`Lex+FFD+LPT`) | `1,567` | `1.5844×` | `1.7892×` | `0.5058` | `0.8996` | `0.90 ms` |
| Human Baseline (`Subtree+BestFit+LPT`) | `2,634` | `1.6292×` | `1.8399×` | `0.4929` | `0.8961` | `3.76 ms` |
| Zero-Shot `Gemini Pro` (Best of 3, Train-Selected) | `45,014` | `1.8425×` | `2.0807×` | `0.4946` | `0.9876` | `6.03 ms` |
| `PrefixPack-RSI` Round-1 (`#65`, Gen 1 Harvest) | `33,110` | `1.8414×` | `2.0795×` | `0.4939` | `0.9869` | `5.65 ms` |
| **`PrefixPack-RSI` Stage-2 (`bff870e3`, Multi-Gen Diff)** | `55,487` | **`1.8462×`** | **`2.0850×`** | **`0.4938`** | **`0.9892`** | **`6.47 ms`** |

**Single-Rank Drop-In Parity (`num_ranks=1` in `AReaL` `tree.py`)**:
- Cuts AReaL's exact logged `tree_token_ratio` from **`0.7826` → `0.4855`** (`-38.0%`)
- Reduces average packed tries from **`44.42` → `31.75`** (`-28.5%`)
- Speeds up Python CPU packing from **`44.26 ms` → `3.87 ms`** (**`11.44×` faster**)

**Out-of-Distribution Scaling (`R in {4, 8}` Train → Unseen `R=16` Held-Out)**:
- At unseen `R=16` (9 workloads), `Subtree+BestFit+LPT` drops to **`0.8178`** rank balance while `bff870e3` maintains **`0.9756`** balance and scales to **`2.0456×`** speedup vs `AReaL` (beating Zero-Shot Pro `2.0394×` and Round-1 `#65` `2.0350×`).

### Real NVIDIA L4 GPU Validation (`AReaL` Official Triton `tree_attention` @ `d0e216f7`)
Verified end-to-end on real **`NVIDIA L4` (`22.0 GB` VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`)** across all `24` held-out RL workloads (`Qwen3/Llama3-8B` `bf16` decoder Forward+Backward, full report in [`results/AREAL_L4_GPU_REPORT.md`](results/AREAL_L4_GPU_REPORT.md)):
- **Numerical Equivalence (`bf16`, 128 sequences)**: `max_abs_diff = 0.000977`, `mean_abs_diff = 0.000236` (`PASS`).
- **Single-Rank (`pad_to_maximum=True`) vs Official AReaL**: **`1.3771×`** faster real CUDA Fwd+Bwd wall-clock (up to `2.078×` on `heldout_async_0_r4`).
- **Single-Rank (Dynamic 512-Aligned) vs Official AReaL**: **`1.4993×`** faster real CUDA Fwd+Bwd (**`24/24` workloads won**).
- **Multi-Rank DP Makespan (`R in {4, 8, 16}`) vs Official AReaL**: **`1.262×`** faster real-kernel step makespan (peak `1.9653×`).
- **Dynamic PrefixPack Triton vs No-Prefix Dense SDPA**: **`2.4518×`** faster CUDA wall-clock.
- **Bonus Upstream Kernel Optimization**: Bit-exact vectorized `uint64 -> int64` bitmask precomputation is **`7.1×` faster** than upstream scalar loops in `triton_kernel.py:compute_packed_mask`.

![Leaderboard & Pareto](docs/figures/fig1_leaderboard_pareto.svg)
![Regime & OOD Scaling](docs/figures/fig2_regime_and_ood_scaling.svg)
![Max Code Length Cliff & Evolution Trajectory](docs/figures/fig3_max_length_cliff_and_evolution.svg)

---

## Quickstart (Zero External Dependencies)

```python
from areal_pr_module import pack_prefix_trees, pack_sequences_for_areal_tree_attn

# Distributed multi-rank DP + prefix-trie co-scheduling:
# Returns list of (rank_id, seq_indices) tuples with exact U_t <= max_tokens_per_tree
assignments = pack_prefix_trees(sequences, max_tokens_per_tree=2048, num_ranks=8)

# Or drop-in adapter grouped per rank (compatible with AReaL tree_attn/tree.py):
per_rank_trees = pack_sequences_for_areal_tree_attn(
    sequences, max_tokens_per_tree=2048, num_ranks=1
)
```

Ready-to-submit upstream patch notes for `areal-project/AReaL` live in [`areal_pr_module/AREAL_PR_DRAFT.md`](areal_pr_module/AREAL_PR_DRAFT.md).

---

## 5-Framework Zero-GPU Audit & Cross-Framework Benchmark

Using pure-CPU property-based fuzzing, standalone AST analysis, and exact token-level replay across `24` locked multi-turn & GRPO workloads (`seed=999001`, `3,185,513` prompt tokens, `1,243,638` unique prefix-trie tokens), we audited **5 major RL & LLM serving codebases** without requiring a GPU cluster.

![5-Framework Zero-GPU Cross-Framework Benchmark](docs/figures/fig4_4framework_prefix_bench.svg)

### Upstream Contributions & Honest Fuzzing Scorecard

| Framework | Pinned Upstream SHA | Zero-GPU Verification Result | Live Upstream Link |
| :--- | :---: | :--- | :--- |
| **vLLM V1 (`BlockPool`)** | `0ee12948` | `8,000` randomized fuzz steps (`0` invariant failures) | Honest negative (clean `FreeKVCacheBlockQueue` & `BlockPool`) |
| **SGLang (`RadixCache`)** | `c17042d2` | `12,000` randomized fuzz steps × 6 configs (`0` failures) | Honest negative (`lock_ref` / LRU / LFU / SLRU clean) |
| **verl (`seqlen_balancing`)** | `f4fb2b63` | Fixed non-contiguous UIDs, zero-mask `IndexError`, `divmod` chunking (+3 tests) | [verl PR #8885](https://github.com/verl-project/verl/pull/8885) |
| **verl (`math_reward`)** | `f4fb2b63` | Fixed `\fbox`, mixed `\boxed` spacing, multi-`\text{` unit crashes (`4 passed`) | [verl PR #8886](https://github.com/verl-project/verl/pull/8886) |
| **OpenEvolve** | `0d4a5807` | Boolean/non-finite metric integrity guards (`1,175` unit tests passing) | [openevolve PR #625](https://github.com/algorithmicsuperintelligence/openevolve/pull/625) |
| **OpenEvolve** | `0d4a5807` | `max_code_length` starvation diagnostics & inner-fence parsing (`1,168` tests passing) | [openevolve PR #626](https://github.com/algorithmicsuperintelligence/openevolve/pull/626) |
| **AReaL (`tree_attn`)** | `d0e216f` | Drop-in PrefixPack-RSI RFC & parity suite (`1.8462x` vs AReaL, `2.0850x` vs verl) | [AReaL Issue #2014](https://github.com/areal-project/AReaL/issues/2014) |

### Track A: Serving KV Prefix Hit Rate under Memory Pressure (`24` Workloads, Bit-Exact Upstream Parity)

> Parity verified bit-exact against pinned upstream `sglang.RadixCache` (`12` runs) and `vllm.v1.core.block_pool.BlockPool` (`6` bounded-KV runs). Exact prefix-trie ceiling: `60.96%`.

| Policy | KV = 25% | KV = 50% | KV = 75% | KV = 100% | Redundant Tokens @ 25% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `vLLM V1 BlockPool (B=16, FCFS)` | `52.19%` | `59.52%` | `60.05%` | `60.12%` | `1,522,969` |
| `SGLang RadixCache (P=16, FCFS)` | `50.98%` | `59.33%` | `59.98%` | `60.12%` | `1,561,577` |
| `SGLang RadixCache (P=1, FCFS)` | `51.51%` | `60.15%` | `60.81%` | `60.96%` | `1,544,549` |
| `SGLang RadixCache (P=1, LPM)` | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`1,243,638`** |
| `SGLang RadixCache (P=1, DFS-Weight)` | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`60.96%`** | **`1,243,638`** |

Full report: [`results/CROSS_FRAMEWORK_BENCHMARK_REPORT.md`](results/CROSS_FRAMEWORK_BENCHMARK_REPORT.md) and [`docs/ARTICLE_5FRAMEWORK_AUDIT_ZH.md`](docs/ARTICLE_5FRAMEWORK_AUDIT_ZH.md).

---

## Repository Structure

- [`benchmark.py`](benchmark.py) — Exact lexicographical LCP compressed-trie verifier (`exact_trie_token_count`), physics-grounded Transformer tree cost model $C_{\text{tree}}(U_t) = U_t + 0.6 U_t^2/M + 0.08 M$, 10 train + 24 held-out workloads.
- [`seeds/`](seeds/) — Pinned upstream baselines (`seed_0_areal_greedy.py`, `seed_1_verl_kk.py`) and human baselines (`seed_2_lex_ffd_lpt.py`, `seed_3_subtree_lpt.py`).
- [`run_rsi_evolution.py`](run_rsi_evolution.py) — OpenEvolve `manual_mode` 4-island runner (updated with `max_code_length=100000`, `--diff-mode`, `--seeds-dir`, `--results-dir`).
- [`harvest_queue_candidates.py`](harvest_queue_candidates.py) — Offline zero-leakage harvester evaluating all 80 Stage-1 Gemini queue solutions.
- [`reconstruct_stage2_artifacts.py`](reconstruct_stage2_artifacts.py) — Exact diff lineage reconstructor (`#65 -> e3edde79 -> bff870e3`).
- [`final_benchmark_audit.py`](final_benchmark_audit.py) — Reproducible 1-warmup + 3-repeat median audit + OOD + 28-case stress suite.
- [`areal_pr_module/`](areal_pr_module/) — Standalone stdlib PR module + pytest suite + AReaL PR draft.
- [`cross_framework_bench/`](cross_framework_bench/) — Zero-GPU 5-framework serving & RL prefix benchmark + upstream parity suite (`vLLM V1`, `SGLang`, `verl`, `AReaL`, `PrefixPack-RSI`).
- [`docs/`](docs/) — English arXiv draft ([`PAPER_PREFIXPACK_RSI_EN.md`](docs/PAPER_PREFIXPACK_RSI_EN.md)), Chinese technical blog ([`BLOG_PREFIXPACK_RSI_ZH.md`](docs/BLOG_PREFIXPACK_RSI_ZH.md)), 5-framework audit deep dive ([`ARTICLE_5FRAMEWORK_AUDIT_ZH.md`](docs/ARTICLE_5FRAMEWORK_AUDIT_ZH.md)), social launch packs, and SVG figure generators.

---

## Reproducing All Results & Verification

```bash
# Run full benchmark contract, single-rank AReaL parity, cross-framework tests, and edge/fuzz stress
pytest -s \
  test_benchmark.py areal_pr_module/test_prefix_pack_scheduler.py cross_framework_bench/test_cross_framework_bench.py

# Re-run full 34-workload + 28-stress apples-to-apples comparison
python3 final_benchmark_audit.py

# Re-run 5-framework Track A + Track B benchmark (optionally pass --sglang-repo and --vllm-repo for upstream parity)
python3 cross_framework_bench/run_4framework_bench.py

# Regenerate SVG figures directly from verified JSON/CSV outputs
python3 docs/generate_figures.py && python3 docs/generate_fig4_cross_framework.py
```

### Scope & Honest Limitations
Exact prefix-trie unique token counts (`U_t <= M`), exact partition coverage, and `tree_token_ratio` reductions are verified without approximation (`62/62` workloads/stress tests passing). Forward+backward CUDA execution speedups (`1.3771×` padded, `1.4993×` dynamic 512-aligned across `24/24` held-out workloads, `1.262×` multi-rank DP makespan, and `2.4518×` vs no-prefix dense SDPA; `bf16` numerical equivalence `max_abs_diff = 0.000977`) are verified directly on real **NVIDIA L4 (`22.0 GB`)** hardware against AReaL's pinned `triton_kernel.py` (`@ d0e216f7`). Multi-node physical 8×/16× GPU NCCL `all_reduce` end-to-end training runs remain future cluster validation.
