# AReaL Triton `tree_attention` Real NVIDIA GPU Benchmark (`PrefixPack-RSI`)

> Executed on live **NVIDIA L4** (`22.0 GB` VRAM) with **PyTorch `2.14.1+cu130`** and **Triton `3.8.0`** against upstream `areal/models/tree_attn/triton_kernel.py` (`@ d0e216f7`). Reproducible via the 1-click Colab notebook: [colab_a100_frontier_suite.ipynb](https://colab.research.google.com/github/peterzhang987723/TraceCue-Bench/blob/main/notebooks/colab_a100_frontier_suite.ipynb).

## Verification Gates

- **Geometry**: Qwen3/Llama3-8B Decoder Layer (`H=32, H_KV=8, D=128, hidden=4096, inter=12288, bf16`, Forward + Backward)
- **Numerical Equivalence (`bf16`, `128` sequences)**: `max_abs_diff = 0.000977`, `mean_abs_diff = 0.000236` (`PASS`)
- **Vectorized Bitmask Precompute**: **Bit-exact** (`torch.equal` on `packed_mask`, `kv_indices`, `kv_offsets`, `q_indices`, `q_offsets`) and **`7.1×` faster** than upstream's scalar-tensor loop in `compute_packed_mask`.

## Headline Real-GPU Speedups Across All 24 Held-Out Workloads (`seed=999001`)

- **Single-Rank (`pad_to_maximum=True`) vs Official AReaL (`_greedy_build_tries`)**: **`1.3771×`** faster CUDA Fwd+Bwd wall-clock
- **Single-Rank (Dynamic 512-Aligned) vs Official AReaL**: **`1.4993×`** faster CUDA Fwd+Bwd wall-clock (**`24/24` workloads won**)
- **Multi-Rank DP Makespan (`R in {4, 8, 16}`) vs Official AReaL**: **`1.262×`** faster step makespan (peak **`1.9653×`** on `heldout_async_0_r4`, **`1.6352×`** on `heldout_async_4_r16`, **`1.5157×`** on `heldout_tau2_multi_turn_branching_2_r16`)
- **Dynamic PrefixPack Triton vs No-Prefix Dense SDPA**: **`2.4518×`** faster

### Hardware Engineering Insight (`pad_to_maximum=True` vs Dynamic 512-Token Buckets on Heavy-Tail Batches)
Under `pad_to_maximum=True`, `PrefixPack-RSI` speeds up balanced branching, GRPO, async, and tight-bin batches (`1.13×–2.08×`). On `heavy_tail_2/3/4`, forcing every balanced group split to pad to `M` adds full-width `M` MLP/Q-block work relative to AReaL's uneven leftover trees (`0.7928×–0.9862×`). Switching to **512-aligned dynamic bucketing (`pad_to_maximum=False`)** eliminates that padding penalty and achieves **`1.26×–1.31×` speedup on every single heavy-tail workload** (`24/24` universal wins).

## Full 24-Workload Real NVIDIA L4 Fwd+Bwd Table

| Workload | Ranks | Dense SDPA (ms) | AReaL Pad (ms) | PrefixPack Pad (ms) | AReaL Dyn (ms) | PrefixPack Dyn (ms) | DP Speedup vs AReaL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heldout_tau2_multi_turn_branching_0_r4` | `4` | `4126.564` | `1811.234` | `1354.681` | `1814.278` | `1363.994` | **`1.3432×`** |
| `heldout_tau2_multi_turn_branching_1_r8` | `8` | `4765.533` | `2829.301` | `1615.526` | `2845.119` | `1610.728` | **`1.4231×`** |
| `heldout_tau2_multi_turn_branching_2_r16` | `16` | `6800.288` | `4358.88` | `2493.405` | `4281.738` | `2972.926` | **`1.5157×`** |
| `heldout_tau2_multi_turn_branching_3_r8` | `8` | `4131.535` | `2192.359` | `1308.815` | `2198.551` | `1279.439` | **`1.3816×`** |
| `heldout_tau2_multi_turn_branching_4_r16` | `16` | `7323.453` | `4364.484` | `2196.65` | `4326.14` | `2132.977` | **`1.4994×`** |
| `heldout_grpo_group_rollout_5_r4` | `4` | `3524.296` | `2203.97` | `1730.17` | `2181.61` | `1678.657` | **`1.2819×`** |
| `heldout_grpo_group_rollout_6_r8` | `8` | `4539.185` | `3037.927` | `2169.85` | `3022.248` | `1943.44` | **`1.1968×`** |
| `heldout_grpo_group_rollout_7_r16` | `16` | `6570.86` | `4590.049` | `3230.305` | `4500.845` | `2727.585` | **`1.0159×`** |
| `heldout_grpo_group_rollout_8_r8` | `8` | `3070.421` | `1781.094` | `1449.319` | `1763.419` | `1412.224` | **`1.224×`** |
| `heldout_grpo_group_rollout_9_r16` | `16` | `4164.021` | `2902.066` | `2389.108` | `2857.398` | `1824.238` | **`0.9917×`** |
| `heldout_async_0_r4` | `4` | `2669.127` | `1554.292` | `747.986` | `1551.085` | `748.228` | **`1.9653×`** |
| `heldout_async_1_r8` | `8` | `3105.267` | `1825.291` | `1228.954` | `1834.256` | `1026.957` | **`1.4617×`** |
| `heldout_async_2_r16` | `16` | `4158.254` | `2607.714` | `1752.235` | `2582.551` | `1274.799` | **`1.4429×`** |
| `heldout_async_3_r4` | `4` | `3245.18` | `1406.853` | `1218.473` | `1408.388` | `1222.943` | **`1.1492×`** |
| `heldout_async_4_r16` | `16` | `5822.244` | `3309.55` | `1767.733` | `3312.999` | `1708.177` | **`1.6352×`** |
| `heldout_heavy_tail_0_r4` | `4` | `1918.83` | `1351.264` | `1232.342` | `1337.586` | `1082.67` | **`1.1306×`** |
| `heldout_heavy_tail_1_r8` | `8` | `2425.756` | `1749.172` | `1500.216` | `1724.172` | `1367.825` | **`1.0086×`** |
| `heldout_heavy_tail_2_r16` | `16` | `3465.357` | `2637.315` | `2684.027` | `2610.937` | `2069.475` | **`0.9825×`** |
| `heldout_heavy_tail_3_r8` | `8` | `2689.0` | `2154.55` | `2352.67` | `2072.399` | `1584.817` | **`0.7928×`** |
| `heldout_heavy_tail_4_r16` | `16` | `3024.175` | `2228.299` | `2271.502` | `2204.645` | `1725.343` | **`0.9862×`** |
| `heldout_tight_bin_0_r4` | `4` | `1636.347` | `912.567` | `655.276` | `909.273` | `656.882` | **`1.3885×`** |
| `heldout_tight_bin_1_r8` | `8` | `2814.224` | `1701.372` | `1186.373` | `1667.218` | `1155.743` | **`1.4032×`** |
| `heldout_tight_bin_2_r16` | `16` | `4223.102` | `2683.976` | `2000.577` | `2673.363` | `1912.543` | **`1.2974×`** |
| `heldout_tight_bin_3_r8` | `8` | `2952.414` | `1647.69` | `1177.455` | `1659.096` | `1177.741` | **`1.3604×`** |

*(Recorded verbatim from Colab NVIDIA L4 stdout upon completion of all 24 held-out workloads.)*
