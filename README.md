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

## Repository Structure

- [`benchmark.py`](benchmark.py) — Exact lexicographical LCP compressed-trie verifier (`exact_trie_token_count`), physics-grounded Transformer tree cost model $C_{\text{tree}}(U_t) = U_t + 0.6 U_t^2/M + 0.08 M$, 10 train + 24 held-out workloads.
- [`seeds/`](seeds/) — Pinned upstream baselines (`seed_0_areal_greedy.py`, `seed_1_verl_kk.py`) and human baselines (`seed_2_lex_ffd_lpt.py`, `seed_3_subtree_lpt.py`).
- [`run_rsi_evolution.py`](run_rsi_evolution.py) — OpenEvolve `manual_mode` 4-island runner (updated with `max_code_length=100000`, `--diff-mode`, `--seeds-dir`, `--results-dir`).
- [`harvest_queue_candidates.py`](harvest_queue_candidates.py) — Offline zero-leakage harvester evaluating all 80 Stage-1 Gemini queue solutions.
- [`reconstruct_stage2_artifacts.py`](reconstruct_stage2_artifacts.py) — Exact diff lineage reconstructor (`#65 -> e3edde79 -> bff870e3`).
- [`final_benchmark_audit.py`](final_benchmark_audit.py) — Reproducible 1-warmup + 3-repeat median audit + OOD + 28-case stress suite.
- [`areal_pr_module/`](areal_pr_module/) — Standalone stdlib PR module + pytest suite + AReaL PR draft.
- [`docs/`](docs/) — English arXiv draft ([`PAPER_PREFIXPACK_RSI_EN.md`](docs/PAPER_PREFIXPACK_RSI_EN.md)), Chinese technical blog ([`BLOG_PREFIXPACK_RSI_ZH.md`](docs/BLOG_PREFIXPACK_RSI_ZH.md)), social launch pack ([`SOCIAL_LAUNCH_PACK.md`](docs/SOCIAL_LAUNCH_PACK.md)), and SVG figure generator ([`generate_figures.py`](docs/generate_figures.py)).

---

## Reproducing All Results & Verification

```bash
# Run full benchmark contract, single-rank AReaL parity, edge/fuzz stress, and leaderboard assertions
/Users/peter/Documents/智能引擎/rsi-research/openevolve/.venv/bin/pytest -s \
  test_benchmark.py areal_pr_module/test_prefix_pack_scheduler.py

# Re-run full 34-workload + 28-stress apples-to-apples comparison
/Users/peter/Documents/智能引擎/rsi-research/openevolve/.venv/bin/python final_benchmark_audit.py

# Regenerate SVG figures directly from verified JSON/CSV outputs
/Users/peter/Documents/智能引擎/rsi-research/openevolve/.venv/bin/python docs/generate_figures.py
```

### Scope & Honest Limitations
Exact prefix-trie unique token counts (`U_t <= M`), exact partition coverage, and `tree_token_ratio` reductions are verified without approximation (`62/62` workloads/stress tests passing). Step GPU makespan speedup (`1.8462×` vs AReaL / `2.0850×` vs verl) uses an analytical Transformer FLOP + microbatch launch proxy; live end-to-end 8×/16× GPU NCCL + Triton Tree Attention hardware profiling is the immediate next validation milestone.
