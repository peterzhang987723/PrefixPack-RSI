# 5-Framework Zero-GPU Cross-Framework Benchmark & Audit Report

- **Held-Out Workloads**: `24` locked multi-turn & GRPO batches (`seed=999001`), total `3,185,513` prompt tokens (`1,243,638` unique prefix-trie tokens).
- **Upstream Parity Check**: `verified=True` (`sglang=12` runs, `vllm=6` runs).

## Track A: Serving / Rollout Prefix Cache Hit Rate under KV Capacity Pressure

| Policy | KV = 25% | KV = 50% | KV = 75% | KV = 100% | Redundant Tokens @ 25% | Evictions @ 25% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vLLM V1 BlockPool (B=16, FCFS)` | `52.19%` | `59.52%` | `60.05%` | `60.12%` | `1,522,969` | `73,932` |
| `SGLang RadixCache (P=16, FCFS)` | `50.98%` | `59.33%` | `59.98%` | `60.12%` | `1,561,577` | `4,077` |
| `SGLang RadixCache (P=1, FCFS)` | `51.51%` | `60.15%` | `60.81%` | `60.96%` | `1,544,549` | `4,098` |
| `SGLang RadixCache (P=1, LPM)` | `60.96%` | `60.96%` | `60.96%` | `60.96%` | `1,243,638` | `3,501` |
| `SGLang RadixCache (P=1, DFS-Weight)` | `60.96%` | `60.96%` | `60.96%` | `60.96%` | `1,243,638` | `3,410` |

## Track B: RL Training Sequence Packing & Multi-Rank Load Balancing (24 Held-Out Workloads)

| Method | GPU Speedup vs verl | GPU Speedup vs AReaL | Prefix Token Savings | Unique Token Ratio | Rank Balance | Median CPU (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `verl Official (karmarkar_karp)` | `1.0000x` | `0.8855x` | `5.42%` | `0.9458` | `0.9438` | `2.71 ms` |
| `AReaL Official (_greedy_build_tries)` | `1.1293x` | `1.0000x` | `21.74%` | `0.7826` | `0.9071` | `49.65 ms` |
| `Human Baseline (Lex+FFD+LPT)` | `1.7892x` | `1.5844x` | `49.42%` | `0.5058` | `0.8996` | `0.90 ms` |
| `Human Baseline (Subtree+BestFit+LPT)` | `1.8399x` | `1.6292x` | `50.71%` | `0.4929` | `0.8961` | `3.76 ms` |
| `Zero-Shot Gemini Pro (Best of 3, Train-Selected)` | `2.0807x` | `1.8425x` | `50.54%` | `0.4946` | `0.9876` | `6.03 ms` |
| `PrefixPack-RSI Round-1 (80-Call Gen-1 Harvest, #65)` | `2.0795x` | `1.8414x` | `50.61%` | `0.4939` | `0.9869` | `5.65 ms` |
| `PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)` | `2.0850x` | `1.8462x` | `50.62%` | `0.4938` | `0.9892` | `6.47 ms` |

## Track C: 5-Framework Invariant & Edge-Case Audit Scorecard

| Framework | Pinned SHA | Verification / Fuzz Result | Status |
| :--- | :---: | :--- | :--- |
| **vLLM V1 (BlockPool)** | `0ee12948` | 8,000 randomized fuzz steps passed (0 invariant failures) | Honest negative (clean FreeKVCacheBlockQueue & BlockPool) |
| **SGLang (RadixCache)** | `c17042d2` | 12,000 randomized fuzz steps across 6 configs passed (0 failures) | Honest negative (RadixCache lock_ref/eviction invariants clean) |
| **verl (seqlen_balancing / math_reward)** | `f4fb2b63` | Confirmed & fixed 6 bugs across seqlen_balancing + math_reward | Open PRs #8885 & #8886 submitted upstream |
| **AReaL (_greedy_build_tries / tree_attn)** | `d0e216f` | 24 held-out workloads (0.7826 unique token ratio, 49.65 ms CPU) | Open RFC Issue #2014 + drop-in module ready |
| **OpenEvolve (evolution loop)** | `0d4a5807` | 1,175 unit tests (#625) + 1,168 unit tests (#626) passed | Open PR #625 & #626 submitted upstream |

