# PrefixPack-RSI: 24-Workload Held-Out Generalization Leaderboard

> **Selection Integrity**: Zero held-out leakage. Both `Zero-Shot Gemini Pro` and the `Harvested 80-Call Flash+Pro Champion` are selected exclusively by `Train Combined Score` across 10 training workloads, then audited on 24 locked held-out workloads.

## 1. Main Leaderboard (Apples-to-Apples Same-Process Benchmark)

| Method | Code Chars | Train Score | Held-Out Score | Held-Out GPU Speedup vs AReaL | Min Held-Out Speedup | Unique Token Ratio | Rank Balance | Mean CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AReaL Official (_greedy_build_tries) | `1294` | `0.9730` | `0.9409` | **`1.000×`** | `1.000×` | `0.783` | `0.907` | `81.56 ms` |
| verl Official (karmarkar_karp) | `2805` | `0.7661` | `0.8119` | **`0.885×`** | `0.653×` | `0.946` | `0.944` | `21.24 ms` |
| Human Baseline (Lex+FFD+LPT) | `1567` | `1.3514` | `1.4418` | **`1.584×`** | `1.109×` | `0.506` | `0.900` | `3.10 ms` |
| Human Baseline (Subtree+BestFit+LPT) | `2634` | `1.3657` | `1.4717` | **`1.629×`** | `1.109×` | `0.493` | `0.896` | `8.46 ms` |
| Zero-Shot Gemini Pro (Best of 3, Train-Selected) | `45014` | `1.4787` | `1.6422` | **`1.842×`** | `1.177×` | `0.494` | `0.987` | `7.74 ms` |
| Live-Accepted 1-Gen (<10k chars) | `8174` | `1.4513` | `1.5958` | **`1.815×`** | `1.084×` | `0.506` | `0.988` | `3.82 ms` |
| Harvested 80-Call Flash+Pro Champion (#65, Train-Selected) | `33109` | `1.4940` | `1.6259` | **`1.841×`** | `1.176×` | `0.494` | `0.987` | `27.85 ms` |

## 2. Per-Regime Held-Out Geometric GPU Speedup Breakdown (vs AReaL `1.000×`)

| Regime (# Workloads) | Human Baseline | Zero-Shot Gemini Pro | Live-Accepted 1-Gen | Harvested 80-Call Flash+Pro Champion |
| :--- | :---: | :---: | :---: | :---: |
| `tau2_multi_turn_branching` (5) | `1.706×` (bal `0.865`) | `1.961×` (bal `0.974`) | `1.942×` (bal `0.978`) | `1.976×` (bal `0.981`) |
| `grpo_group_rollout` (5) | `1.603×` (bal `0.915`) | `1.789×` (bal `0.996`) | `1.751×` (bal `0.987`) | `1.775×` (bal `0.988`) |
| `interleaved_async_rollouts` (5) | `1.794×` (bal `0.878`) | `2.092×` (bal `0.982`) | `2.060×` (bal `0.990`) | `2.105×` (bal `0.989`) |
| `heavy_tail_swe_agent` (5) | `1.455×` (bal `0.901`) | `1.627×` (bal `0.989`) | `1.622×` (bal `0.986`) | `1.618×` (bal `0.983`) |
| `tight_capacity_bin_trap` (4) | `1.602×` (bal `0.927`) | `1.757×` (bal `0.996`) | `1.715×` (bal `0.998`) | `1.756×` (bal `0.995`) |

## 3. 80-Call Queue Harvest & Root-Cause Audit

- **Total queue answers archived**: `80`
- **Parsed Python modules**: `80`
- **Valid on Train (10 workloads)**: `79`
- **Valid on Both Train + Held-Out (34 workloads)**: `75`
- **Errors / Invalid / Timeouts**: compile=0, train_invalid=1, heldout_invalid=4, timeouts=0
- **Code length range**: `8174..43613` chars (`79` candidates > 10,000 chars)
- **Root cause of live OpenEvolve filtering**: Default `Config.max_code_length = 10000` rejected 79/80 generated candidates before evaluation in `task-469` (zero timeouts). All 80 outputs were preserved in `manual_tasks_queue/`, recovered cleanly offline, and `run_rsi_evolution.py` is now fixed with `cfg.max_code_length = 100000`.

## 4. Top-10 Harvested Candidates (Ranked by Train Score Only)

| Rank | Queue Call # | Chars | Train Score | Held-Out Score | Held-Out Speedup | Min Speedup | Rank Balance | Unique Ratio | CPU (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | #65 | `33109` | `1.4987` | `1.6415` | **`1.841×`** | `1.176×` | `0.987` | `0.494` | `6.74` |
| 2 | #74 | `25869` | `1.4933` | `1.6367` | **`1.834×`** | `1.177×` | `0.985` | `0.494` | `5.13` |
| 3 | #78 | `23027` | `1.4921` | `1.6402` | **`1.841×`** | `1.177×` | `0.985` | `0.494` | `5.08` |
| 4 | #76 | `21847` | `1.4909` | `1.6342` | **`1.837×`** | `1.162×` | `0.986` | `0.493` | `6.29` |
| 5 | #52 | `43613` | `1.4900` | `1.6408` | **`1.850×`** | `1.153×` | `0.994` | `0.495` | `6.57` |
| 6 | #67 | `22542` | `1.4894` | `1.6371` | **`1.835×`** | `1.176×` | `0.986` | `0.494` | `1.79` |
| 7 | #28 | `35429` | `1.4889` | `1.6391` | **`1.837×`** | `1.177×` | `0.986` | `0.493` | `4.36` |
| 8 | #20 | `21869` | `1.4842` | `1.6180` | **`1.825×`** | `1.136×` | `0.978` | `0.494` | `11.98` |
| 9 | #3 | `14838` | `1.4839` | `1.6345` | **`1.832×`** | `1.175×` | `0.985` | `0.492` | `3.05` |
| 10 | #29 | `20085` | `1.4831` | `1.6197` | **`1.827×`** | `1.136×` | `0.981` | `0.494` | `4.91` |
