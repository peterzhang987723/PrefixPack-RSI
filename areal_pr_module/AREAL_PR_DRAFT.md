# Upstream PR / RFC Draft for `areal-project/AReaL`

> **Target Upstream File**: [`areal/models/tree_attn/tree.py`](https://github.com/areal-project/AReaL/blob/d0e216f7a8bc3f794de45ea290325843443cae7e/areal/models/tree_attn/tree.py) (pinned commit `d0e216f7a8bc3f794de45ea290325843443cae7e`)  
> **Drop-In Module**: [`prefix_pack_scheduler.py`](prefix_pack_scheduler.py)  
> **Test Suite**: [`test_prefix_pack_scheduler.py`](test_prefix_pack_scheduler.py)

---

## PR Title
`feat(tree_attn): prefix-aware LCP trie packing (-28.5% packed trees under pad_to_maximum, -38.0% tree_token_ratio, 11.4x faster CPU)`

---

## Summary (Copy-Paste Ready for GitHub PR / RFC)

### Problem in Current `areal/models/tree_attn/tree.py` (`d0e216f7`)
In `areal/models/tree_attn/tree.py`, `_greedy_build_tries` (lines `489–535`) scans sequences in shuffled arrival order and applies First-Fit insertion into `_BuildNode` tries (`_count_additional_nodes` + `_insert_sequence`). Because `build_packed_tree_batch` enforces `pad_to_maximum=True` (`L343–360`, padding every tree up to `max_tokens_per_tree`) and pads shorter ranks with `dummy_trie`s (`L366–386`), every unnecessary tree translates directly into extra full-size padded microbatch forward/backward passes:
1. **Unnecessary extra packed trees + fragmented prefix sharing**: Across 24 multi-turn/async/GRPO batches, arrival-order First-Fit creates `44.42` trees/batch on average (`0.7826` mean `tree_token_ratio`) because sibling branches arrive interleaved and fail to merge cleanly.
2. **Slow Python trie allocation in packing**: Building temporary `_BuildNode` dictionary trees incurs `44.26 ms` median CPU latency per batch (`49.65 ms` with multi-rank simulation).
3. **DP stragglers & `dummy_trie` padding (`L366–386`)**: Because each rank packs locally without cross-rank balance awareness, heterogeneous tree sizes cause DP load skew (`0.9071` mean rank balance across `R in {4, 8, 16}`), forcing `dist.all_reduce(..., MAX)` + dummy-tree padding on faster ranks.

### What This PR Does
Adds a zero-dependency, pure Python stdlib module (`prefix_pack_scheduler.py`) implementing `pack_prefix_trees` and a drop-in adapter `pack_sequences_for_areal_tree_attn`:
- Replaces arrival-order `_BuildNode` First-Fit with lexicographical sorting, identical-sequence deduplication, exponential/binary slice LCP computation, $O(1)$ Sparse-Table RMQ, analytical quadratic-cost WFD/DP partitioning, and local merge/split refinement.
- When `num_ranks > 1` (optional DP pre-scatter before dispatch), jointly balances tree costs across ranks using LPT + 2-for-2 / 2-hop relay swaps + straggler tree splitting.
- Reconstructs compressed tries cleanly for each packed index group using existing `_insert_sequence` + `_compress_trie` so all downstream `TrieNode`, `BlockMask`, `triton_kernel`, and `trie_to_parent_array` behavior remains **100% bit-exact and unchanged**.

### Verified Benchmark Results (Pinned vs `AReaL @ d0e216f7` Across 24 Held-Out Workloads)

#### A. Single-Rank Drop-In (`num_ranks=1`, zero pipeline change to `build_packed_tree_batch`)
Measured directly via [`single_rank_areal_parity.json`](../results/single_rank_areal_parity.json):

| Metric (24 Held-Out Batches) | Official `_greedy_build_tries` (`d0e216f7`) | `pack_sequences_for_areal_tree_attn(num_ranks=1)` | Improvement |
| :--- | :---: | :---: | :---: |
| Mean `tree_token_ratio` (`tree.py:396`) | `0.7826` | **`0.4855`** | **`-38.0%`** unique tokens |
| Mean packed `len(tries)` | `44.42` | **`31.75`** | **`-28.5%`** fewer trees / launches |
| Median CPU packing time | `44.26 ms` | **`3.87 ms`** | **`11.44×` faster CPU** |
| Analytic single-rank `C_tree` speedup | `1.000×` | **`1.711×`** | **`+71.1%`** |

#### B. Multi-Rank DP Scheduling (`R in {4, 8, 16}`, vs `AReaL` & `verl @ 8612d029`)
Measured via [`FINAL_BENCHMARK_REPORT.md`](../results/FINAL_BENCHMARK_REPORT.md):
- **Held-Out Geometric Step Makespan Speedup (`C_tree` model)**: **`1.8462×` vs `AReaL`** (**`2.0850×` vs `verl`**)
- **Mean DP Rank Balance**: **`0.9892`** (vs `0.9071` for `AReaL`; `1.0000` at `R=4`, `0.9756` at unseen `R=16`)
- **Median CPU Time**: **`6.47 ms`** (vs `49.65 ms` for `AReaL`, `7.67×` faster)
- **Contract & Stress Verification**: `34/34` workloads + `28/28` edge/fuzz tests passed (`0` token-budget violations).

#### C. Real NVIDIA L4 GPU Validation (`AReaL` Official `triton_kernel.py @ d0e216f7`, `24/24` Held-Out Workloads)
Measured on **`NVIDIA L4` (`22.0 GB` VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`)** with a Qwen3/Llama3-8B `bf16` decoder block (Forward + Backward) in [`AREAL_L4_GPU_REPORT.md`](../results/AREAL_L4_GPU_REPORT.md):
- **Numerical Equivalence (`bf16`, 128 sequences)**: `max_abs_diff = 0.000977`, `mean_abs_diff = 0.000236` (`PASS`).
- **Single-Rank (`pad_to_maximum=True`) vs Official `_greedy_build_tries`**: **`1.3771×`** geometric mean CUDA Fwd+Bwd speedup (up to `2.078×` on `heldout_async_0_r4`).
- **Single-Rank (`Dynamic 512-Aligned`, `pad_to_maximum=False`) vs Official AReaL**: **`1.4993×`** geometric mean CUDA Fwd+Bwd speedup (**`24/24` workloads won**; **`2.4518×`** vs no-prefix dense SDPA).
- **Multi-Rank DP Makespan (`R in {4, 8, 16}`)**: **`1.262×`** faster real-kernel step makespan (peak `1.9653×`).
- **Hardware Insight (`heavy_tail`)**: Under `pad_to_maximum=True`, balanced splits on `heavy_tail_2/3/4` occasionally add a full-width padded tree (`0.7928×–0.9862×`), whereas 512-aligned dynamic bucketing eliminates padding waste (`1.26×–1.31×` across every heavy-tail batch).
- **Bonus Upstream Win**: Bit-exact vectorized `uint64 -> int64` `compute_packed_mask` precomputation runs **`7.1×` faster** than upstream scalar tensor loops.

*(Verified on single-GPU NVIDIA L4 running real `triton_kernel.py` Fwd+Bwd across all 24 held-out workloads; multi-node NCCL distributed `all_reduce` end-to-end profiling across physical 8×/16× GPUs remains future cluster validation.)*

---

## Minimal Integration Patch in `areal/models/tree_attn/tree.py`

Replace the First-Fit loop inside `_greedy_build_tries` (`tree.py:495-535`) with grouped insertion from `pack_sequences_for_areal_tree_attn`:

```python
from areal.models.tree_attn.prefix_pack_scheduler import pack_sequences_for_areal_tree_attn

def _build_prefix_packed_tries(
    data: dict[str, Any],
    max_tokens_per_tree: int,
) -> tuple[list[TrieNode], list[int]]:
    sequences = _extract_sequences(data)
    if not sequences:
        return [], []
    for seq in sequences:
        if len(seq) > max_tokens_per_tree:
            raise ValueError(
                f"Sequence length {len(seq)} exceeds max_tokens_per_tree "
                f"{max_tokens_per_tree}; adjust limit or split sequences."
            )

    grouped_trees = pack_sequences_for_areal_tree_attn(
        sequences, max_tokens_per_tree=max_tokens_per_tree, num_ranks=1
    )[0]

    tries: list[TrieNode] = []
    num_tokens_list: list[int] = []
    for tree_id, seq_ids in enumerate(grouped_trees):
        root = _BuildNode(tree_id, -1, -1)
        all_nodes: list[_BuildNode] = []
        for seq_id in seq_ids:
            _insert_sequence(root, all_nodes, sequences[seq_id], tree_id, seq_id)
        tries.append(_compress_trie(root))
        num_tokens_list.append(len(all_nodes))
    return tries, num_tokens_list
```

Note how inserting already-grouped `seq_ids` skips all quadratic `_count_additional_nodes` scans (`tree.py:501-513`), which is why Python CPU time drops from `44.26 ms` to `3.87 ms` while cutting `tree_token_ratio` by `38%`.
