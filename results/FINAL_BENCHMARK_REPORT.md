# PrefixPack-RSI Definitive Benchmark Report (34 RL Workloads + 28 Stress Tests)

> **Protocol**: Zero held-out leakage (Train-only model selection), same-process execution, `1` warmup + `3` timed repeats (median CPU per workload), exact trie & partition verification (`verify_and_measure_packing`).

## 1. Main Leaderboard (10 Train + 24 Locked Held-Out)

| Method | Chars | Train Score | Held-Out Score | Held-Out vs AReaL | Held-Out vs verl | Min Held-Out vs AReaL | Unique Token Ratio | Rank Balance | Median CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| verl Official (karmarkar_karp) | `2805` | `0.7661` | `0.8157` | **`0.8855×`** | **`1.0000×`** | `0.6529×` | `0.9458` | `0.9438` | `2.71 ms` |
| AReaL Official (_greedy_build_tries) | `1294` | `0.9843` | `0.9615` | **`1.0000×`** | **`1.1293×`** | `1.0000×` | `0.7826` | `0.9071` | `49.65 ms` |
| Human Baseline (Lex+FFD+LPT) | `1567` | `1.3514` | `1.4418` | **`1.5844×`** | **`1.7892×`** | `1.1091×` | `0.5058` | `0.8996` | `0.90 ms` |
| Human Baseline (Subtree+BestFit+LPT) | `2634` | `1.3657` | `1.4731` | **`1.6292×`** | **`1.8399×`** | `1.1091×` | `0.4929` | `0.8961` | `3.76 ms` |
| Zero-Shot Gemini Pro (Best of 3, Train-Selected) | `45014` | `1.4787` | `1.6427` | **`1.8425×`** | **`2.0807×`** | `1.1767×` | `0.4946` | `0.9876` | `6.03 ms` |
| PrefixPack-RSI Round-1 (80-Call Gen-1 Harvest, #65) | `33110` | `1.4987` | `1.6419` | **`1.8414×`** | **`2.0795×`** | `1.1764×` | `0.4939` | `0.9869` | `5.65 ms` |
| PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3) | `55487` | `1.4948` | `1.6453` | **`1.8462×`** | **`2.0850×`** | `1.1765×` | `0.4938` | `0.9892` | `6.47 ms` |

## 2. Per-Regime Held-Out GPU Speedup vs AReaL (24 Workloads)

| Regime (#) | Human Baseline | Zero-Shot Gemini Pro | PrefixPack-RSI Round-1 | PrefixPack-RSI Stage-2 |
| :--- | :---: | :---: | :---: | :---: |
| `grpo_group_rollout` (5) | `1.6034×` (bal `0.9153`) | `1.7892×` (bal `0.9955`) | `1.7747×` (bal `0.9884`) | `1.7826×` (bal `0.9916`) |
| `heavy_tail_swe_agent` (5) | `1.4551×` (bal `0.9015`) | `1.6306×` (bal `0.9924`) | `1.6176×` (bal `0.9825`) | `1.6197×` (bal `0.9845`) |
| `interleaved_async_rollouts` (5) | `1.7940×` (bal `0.8783`) | `2.0918×` (bal `0.9817`) | `2.1050×` (bal `0.9886`) | `2.1052×` (bal `0.9880`) |
| `tau2_multi_turn_branching` (5) | `1.7061×` (bal `0.8647`) | `1.9614×` (bal `0.9738`) | `1.9763×` (bal `0.9812`) | `1.9896×` (bal `0.9876`) |
| `tight_capacity_bin_trap` (4) | `1.6018×` (bal `0.9270`) | `1.7571×` (bal `0.9964`) | `1.7558×` (bal `0.9954`) | `1.7558×` (bal `0.9957`) |

## 3. OOD Data-Parallel Rank Scaling on Held-Out (Trained on R in {4, 8}; Audited on R=4, 8, and OOD R=16)

| Ranks (R) | # Workloads | Human Baseline | Zero-Shot Gemini Pro | PrefixPack-RSI Round-1 | PrefixPack-RSI Stage-2 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `R=4` | 6 | `1.4941×` (bal `0.9705`) | `1.5833×` (bal `0.9997`) | `1.5868×` (bal `0.9997`) | `1.5874×` (bal `1.0000`) |
| `R=8` | 9 | `1.6563×` (bal `0.9249`) | `1.8416×` (bal `0.9972`) | `1.8399×` (bal `0.9940`) | `1.8428×` (bal `0.9956`) |
| `OOD R=16` | 9 | `1.6977×` (bal `0.8178`) | `2.0394×` (bal `0.9700`) | `2.0350×` (bal `0.9712`) | `2.0456×` (bal `0.9756`) |

## 4. Stress & Contract Edge-Case Audit (Stage-2 Champion `bff870e3`)

- **24 Held-Out + 10 Train workloads**: `34/34` passed exact contract (`U_t <= M`, partition bijection, valid ranks).
- **Adversarial & Boundary Stress Suite**: `28/28` passed (`N=1`, identical sequences, fully disjoint sequences, `len(s)==M`, `R=1`, `R=32`, single-huge + 150-tiny, 20 random fuzz batches).
