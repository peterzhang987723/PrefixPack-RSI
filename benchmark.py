"""Formal verifier, physics-grounded GPU step cost model, and RL workloads for PrefixPack-RSI."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Workload:
    name: str
    regime: str
    sequences: List[List[int]]
    max_tokens_per_tree: int
    num_ranks: int


def exact_trie_token_count(sequences: Sequence[Sequence[int]], seq_indices: Sequence[int]) -> int:
    """Compute exact unique prefix-trie token count for a set of sequence indices in O(sum_len log m)."""
    if not seq_indices:
        return 0
    if len(seq_indices) == 1:
        return len(sequences[seq_indices[0]])
    ordered = sorted(sequences[i] for i in seq_indices)
    total = len(ordered[0])
    for k in range(1, len(ordered)):
        prev_s = ordered[k - 1]
        cur_s = ordered[k]
        limit = len(prev_s) if len(prev_s) < len(cur_s) else len(cur_s)
        lcp = 0
        while lcp + 32 <= limit and prev_s[lcp : lcp + 32] == cur_s[lcp : lcp + 32]:
            lcp += 32
        while lcp < limit and prev_s[lcp] == cur_s[lcp]:
            lcp += 1
        total += len(cur_s) - lcp
    return total


def tree_compute_cost(unique_tokens: int, max_tokens_per_tree: int) -> float:
    """Transformer tree forward/backward cost: linear FFN + quadratic self-attn + fixed microbatch launch."""
    u = float(unique_tokens)
    m = float(max_tokens_per_tree)
    return u + 0.6 * (u * u / m) + 0.08 * m


def verify_and_measure_packing(
    workload: Workload,
    output: Any,
) -> Tuple[bool, Dict[str, float], str]:
    """Formally verify packing contract and return detailed GPU/efficiency metrics."""
    sequences = workload.sequences
    n = len(sequences)
    m = workload.max_tokens_per_tree
    r = workload.num_ranks

    if not isinstance(output, (list, tuple)) or len(output) == 0:
        return False, {}, "output must be a non-empty list/tuple of (rank_id, seq_indices)"

    seen = [False] * n
    seen_count = 0
    rank_costs = [0.0] * r
    total_unique_tokens = 0
    raw_tokens = sum(len(s) for s in sequences)

    for t_idx, entry in enumerate(output):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return False, {}, f"entry {t_idx} must be a 2-tuple (rank_id, seq_indices)"
        rank_id, seq_indices = entry
        if isinstance(rank_id, bool) or not isinstance(rank_id, int):
            return False, {}, f"entry {t_idx} rank_id must be int (not bool)"
        if rank_id < 0 or rank_id >= r:
            return False, {}, f"entry {t_idx} rank_id {rank_id} out of [0, {r})"
        if not isinstance(seq_indices, (list, tuple)) or len(seq_indices) == 0:
            return False, {}, f"entry {t_idx} seq_indices must be non-empty"

        for s_idx in seq_indices:
            if isinstance(s_idx, bool) or not isinstance(s_idx, int):
                return False, {}, f"entry {t_idx} contains non-int seq index"
            if s_idx < 0 or s_idx >= n:
                return False, {}, f"entry {t_idx} seq index {s_idx} out of [0, {n})"
            if seen[s_idx]:
                return False, {}, f"duplicate seq index {s_idx}"
            seen[s_idx] = True
            seen_count += 1

        u_t = exact_trie_token_count(sequences, seq_indices)
        if u_t > m:
            return False, {}, f"tree {t_idx} uses {u_t} unique tokens > max_tokens_per_tree {m}"

        total_unique_tokens += u_t
        rank_costs[rank_id] += tree_compute_cost(u_t, m)

    if seen_count != n:
        return False, {}, f"dropped sequences: covered {seen_count}/{n}"

    gpu_makespan = max(rank_costs)
    mean_rank_cost = sum(rank_costs) / r
    rank_balance = mean_rank_cost / gpu_makespan if gpu_makespan > 0 else 0.0
    unique_token_ratio = total_unique_tokens / raw_tokens if raw_tokens > 0 else 1.0

    return (
        True,
        {
            "gpu_makespan": gpu_makespan,
            "total_unique_tokens": float(total_unique_tokens),
            "raw_tokens": float(raw_tokens),
            "unique_token_ratio": unique_token_ratio,
            "rank_balance": rank_balance,
            "num_trees": float(len(output)),
        },
        "ok",
    )


def _gen_token_block(rng: random.Random, length: int, vocab_lo: int = 100, vocab_hi: int = 50000) -> List[int]:
    return [rng.randint(vocab_lo, vocab_hi) for _ in range(length)]


def _make_hierarchical_branching_batch(
    rng: random.Random,
    num_roots: int,
    branches_per_root: int,
    rollouts_per_branch: int,
    root_len_range: Tuple[int, int],
    branch_len_range: Tuple[int, int],
    leaf_len_range: Tuple[int, int],
    max_seq_len: int,
    shuffle: bool = True,
) -> List[List[int]]:
    seqs: List[List[int]] = []
    for _ in range(num_roots):
        root_toks = _gen_token_block(rng, rng.randint(*root_len_range))
        for _ in range(branches_per_root):
            br_toks = root_toks + _gen_token_block(rng, rng.randint(*branch_len_range))
            for _ in range(rollouts_per_branch):
                leaf_len = rng.randint(*leaf_len_range)
                full = (br_toks + _gen_token_block(rng, leaf_len))[:max_seq_len]
                seqs.append(full)
    if shuffle:
        rng.shuffle(seqs)
    return seqs


def _make_heavy_tail_batch(
    rng: random.Random,
    num_heavy: int,
    num_medium_groups: int,
    group_size: int,
    max_seq_len: int,
) -> List[List[int]]:
    seqs: List[List[int]] = []
    for _ in range(num_heavy):
        shared = _gen_token_block(rng, rng.randint(450, 750))
        for _k in range(2):
            tail = _gen_token_block(rng, rng.randint(600, max(650, max_seq_len - len(shared))))
            seqs.append((shared + tail)[:max_seq_len])
    for _ in range(num_medium_groups):
        shared = _gen_token_block(rng, rng.randint(180, 420))
        for _ in range(group_size):
            seqs.append((shared + _gen_token_block(rng, rng.randint(80, 320)))[:max_seq_len])
    rng.shuffle(seqs)
    return seqs


def _make_tight_bin_trap_batch(
    rng: random.Random,
    num_groups: int,
    rollouts_per_group: int,
    max_tokens: int,
) -> List[List[int]]:
    """Groups where two subtrees fit nicely together OR one group spans ~0.7*M with varied leaves."""
    seqs: List[List[int]] = []
    for g in range(num_groups):
        prefix_len = rng.randint(int(0.18 * max_tokens), int(0.35 * max_tokens))
        prefix = _gen_token_block(rng, prefix_len)
        for _ in range(rollouts_per_group):
            leaf_len = rng.randint(int(0.06 * max_tokens), int(0.22 * max_tokens))
            seqs.append((prefix + _gen_token_block(rng, leaf_len))[:max_tokens])
    rng.shuffle(seqs)
    return seqs


def build_train_workloads(seed: int = 202611) -> List[Workload]:
    """10 deterministic multi-turn RL & GRPO workloads across 5 distinct regimes."""
    rng = random.Random(seed)
    workloads: List[Workload] = [
        Workload(
            name="train_tau2_branch_r4",
            regime="tau2_multi_turn_branching",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=3, branches_per_root=4, rollouts_per_branch=6,
                root_len_range=(320, 520), branch_len_range=(180, 350), leaf_len_range=(120, 420),
                max_seq_len=1900, shuffle=True,
            ),
            max_tokens_per_tree=2048,
            num_ranks=4,
        ),
        Workload(
            name="train_tau2_branch_r8",
            regime="tau2_multi_turn_branching",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=4, branches_per_root=4, rollouts_per_branch=8,
                root_len_range=(300, 550), branch_len_range=(150, 320), leaf_len_range=(100, 380),
                max_seq_len=1900, shuffle=True,
            ),
            max_tokens_per_tree=2048,
            num_ranks=8,
        ),
        Workload(
            name="train_grpo_rollout_r4",
            regime="grpo_group_rollout",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=10, branches_per_root=1, rollouts_per_branch=10,
                root_len_range=(220, 620), branch_len_range=(0, 0), leaf_len_range=(120, 520),
                max_seq_len=1800, shuffle=True,
            ),
            max_tokens_per_tree=2048,
            num_ranks=4,
        ),
        Workload(
            name="train_grpo_rollout_r8",
            regime="grpo_group_rollout",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=12, branches_per_root=1, rollouts_per_branch=12,
                root_len_range=(250, 650), branch_len_range=(0, 0), leaf_len_range=(80, 480),
                max_seq_len=1800, shuffle=True,
            ),
            max_tokens_per_tree=2048,
            num_ranks=8,
        ),
        Workload(
            name="train_async_interleaved_r4",
            regime="interleaved_async_rollouts",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=6, branches_per_root=3, rollouts_per_branch=6,
                root_len_range=(380, 680), branch_len_range=(100, 220), leaf_len_range=(90, 320),
                max_seq_len=1536, shuffle=True,
            ),
            max_tokens_per_tree=1536,
            num_ranks=4,
        ),
        Workload(
            name="train_async_interleaved_r8",
            regime="interleaved_async_rollouts",
            sequences=_make_hierarchical_branching_batch(
                rng, num_roots=8, branches_per_root=3, rollouts_per_branch=6,
                root_len_range=(350, 650), branch_len_range=(90, 200), leaf_len_range=(90, 300),
                max_seq_len=1536, shuffle=True,
            ),
            max_tokens_per_tree=1536,
            num_ranks=8,
        ),
        Workload(
            name="train_heavy_tail_r4",
            regime="heavy_tail_swe_agent",
            sequences=_make_heavy_tail_batch(
                rng, num_heavy=4, num_medium_groups=10, group_size=8, max_seq_len=1900,
            ),
            max_tokens_per_tree=2048,
            num_ranks=4,
        ),
        Workload(
            name="train_heavy_tail_r8",
            regime="heavy_tail_swe_agent",
            sequences=_make_heavy_tail_batch(
                rng, num_heavy=6, num_medium_groups=14, group_size=8, max_seq_len=1900,
            ),
            max_tokens_per_tree=2048,
            num_ranks=8,
        ),
        Workload(
            name="train_tight_bin_r4",
            regime="tight_capacity_bin_trap",
            sequences=_make_tight_bin_trap_batch(rng, num_groups=12, rollouts_per_group=7, max_tokens=1024),
            max_tokens_per_tree=1024,
            num_ranks=4,
        ),
        Workload(
            name="train_tight_bin_r8",
            regime="tight_capacity_bin_trap",
            sequences=_make_tight_bin_trap_batch(rng, num_groups=16, rollouts_per_group=8, max_tokens=1536),
            max_tokens_per_tree=1536,
            num_ranks=8,
        ),
    ]
    return workloads


def build_heldout_workloads(seed: int = 999001) -> List[Workload]:
    """24 locked held-out generalization workloads spanning larger N, unseen M, and R in {4, 8, 16}."""
    rng = random.Random(seed)
    workloads: List[Workload] = []

    configs = [
        ("tau2_multi_turn_branching", 4, 4, 8, (350, 650), (180, 380), (100, 420), 2048, 4),
        ("tau2_multi_turn_branching", 5, 4, 8, (350, 700), (200, 400), (120, 450), 3072, 8),
        ("tau2_multi_turn_branching", 6, 4, 8, (400, 800), (200, 450), (150, 500), 4096, 16),
        ("tau2_multi_turn_branching", 4, 5, 8, (300, 600), (150, 300), (80, 350), 2048, 8),
        ("tau2_multi_turn_branching", 5, 4, 10, (500, 900), (220, 450), (120, 480), 4096, 16),
        ("grpo_group_rollout", 12, 1, 12, (280, 720), (0, 0), (100, 580), 2048, 4),
        ("grpo_group_rollout", 14, 1, 12, (320, 800), (0, 0), (120, 620), 3072, 8),
        ("grpo_group_rollout", 16, 1, 14, (400, 950), (0, 0), (140, 650), 4096, 16),
        ("grpo_group_rollout", 10, 1, 16, (250, 550), (0, 0), (80, 450), 2048, 8),
        ("grpo_group_rollout", 18, 1, 10, (300, 750), (0, 0), (100, 500), 3072, 16),
    ]
    for idx, (reg, nr, br, ro, rr, brr, lr, m, r) in enumerate(configs):
        workloads.append(
            Workload(
                name=f"heldout_{reg}_{idx}_r{r}",
                regime=reg,
                sequences=_make_hierarchical_branching_batch(
                    rng, nr, br, ro, rr, brr, lr, max_seq_len=m, shuffle=True
                ),
                max_tokens_per_tree=m,
                num_ranks=r,
            )
        )

    for idx, (m, r, nr, ro) in enumerate(
        [(1536, 4, 7, 6), (2048, 8, 9, 6), (3072, 16, 12, 6), (1024, 4, 8, 5), (2048, 16, 12, 8)]
    ):
        workloads.append(
            Workload(
                name=f"heldout_async_{idx}_r{r}",
                regime="interleaved_async_rollouts",
                sequences=_make_hierarchical_branching_batch(
                    rng, nr, 3, ro, (260, 520), (90, 210), (70, 260), max_seq_len=m, shuffle=True
                ),
                max_tokens_per_tree=m,
                num_ranks=r,
            )
        )

    for idx, (nh, nm, gs, m, r) in enumerate(
        [(5, 12, 8, 2048, 4), (7, 16, 8, 2048, 8), (10, 20, 8, 3072, 16), (6, 14, 10, 4096, 8), (8, 18, 8, 3072, 16)]
    ):
        workloads.append(
            Workload(
                name=f"heldout_heavy_tail_{idx}_r{r}",
                regime="heavy_tail_swe_agent",
                sequences=_make_heavy_tail_batch(rng, nh, nm, gs, max_seq_len=m),
                max_tokens_per_tree=m,
                num_ranks=r,
            )
        )

    for idx, (ng, ro, m, r) in enumerate(
        [(14, 8, 1024, 4), (18, 8, 1536, 8), (22, 8, 2048, 16), (16, 10, 1536, 8)]
    ):
        workloads.append(
            Workload(
                name=f"heldout_tight_bin_{idx}_r{r}",
                regime="tight_capacity_bin_trap",
                sequences=_make_tight_bin_trap_batch(rng, ng, ro, m),
                max_tokens_per_tree=m,
                num_ranks=r,
            )
        )

    assert len(workloads) == 24
    return workloads


def areal_official_reference_pack(
    sequences: List[List[int]],
    max_tokens_per_tree: int,
    num_ranks: int,
) -> List[Tuple[int, List[int]]]:
    """Faithful port of AReaL _greedy_build_tries (d0e216f) + round-robin DP rank assignment."""
    trees: List[Dict[str, Any]] = []
    for seq_id, seq in enumerate(sequences):
        inserted = False
        for tree in trees:
            cur = tree["root"]
            additional = 0
            for idx, tok in enumerate(seq):
                nxt = cur.get(tok)
                if nxt is None:
                    additional = len(seq) - idx
                    break
                cur = nxt
            if tree["nodes"] + additional <= max_tokens_per_tree:
                cur = tree["root"]
                for tok in seq:
                    if tok not in cur:
                        cur[tok] = {}
                    cur = cur[tok]
                tree["nodes"] += additional
                tree["seq_ids"].append(seq_id)
                inserted = True
                break
        if not inserted:
            root: Dict[int, dict] = {}
            cur = root
            for tok in seq:
                cur[tok] = {}
                cur = cur[tok]
            trees.append({"root": root, "nodes": len(seq), "seq_ids": [seq_id]})

    return [(idx % num_ranks, tree["seq_ids"]) for idx, tree in enumerate(trees)]


def compute_reference_baselines(workloads: Sequence[Workload]) -> Dict[str, Dict[str, float]]:
    """Compute exact Official AReaL GPU makespans and metrics for each workload."""
    refs: Dict[str, Dict[str, float]] = {}
    for w in workloads:
        t0 = time.perf_counter()
        out = areal_official_reference_pack(
            [list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks
        )
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        ok, metrics, msg = verify_and_measure_packing(w, out)
        if not ok:
            raise RuntimeError(f"AReaL reference failed on {w.name}: {msg}")
        metrics["cpu_ms"] = cpu_ms
        refs[w.name] = metrics
    return refs


def evaluate_packer_suite(
    pack_fn: Callable[[List[List[int]], int, int], List[Tuple[int, List[int]]]],
    workloads: Sequence[Workload],
    areal_refs: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    """Evaluate a candidate pack_prefix_trees() across a workload suite."""
    workload_scores: List[float] = []
    gpu_speedups: List[float] = []
    unique_ratios: List[float] = []
    balances: List[float] = []
    cpu_times: List[float] = []
    per_workload: List[Dict[str, Any]] = []

    for w in workloads:
        seqs_copy = [list(s) for s in w.sequences]
        t0 = time.perf_counter()
        try:
            out = pack_fn(seqs_copy, w.max_tokens_per_tree, w.num_ranks)
        except Exception as exc:
            return {
                "valid": False,
                "error": f"Exception on {w.name}: {type(exc).__name__}: {exc}",
                "combined_score": 0.0,
            }
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        if cpu_ms > 2000.0:
            return {
                "valid": False,
                "error": f"CPU latency exceeded 2000ms on {w.name}: {cpu_ms:.1f}ms",
                "combined_score": 0.0,
            }

        ok, metrics, msg = verify_and_measure_packing(w, out)
        if not ok:
            return {
                "valid": False,
                "error": f"Contract violation on {w.name}: {msg}",
                "combined_score": 0.0,
            }

        ref_gpu = areal_refs[w.name]["gpu_makespan"]
        gpu_speedup = ref_gpu / metrics["gpu_makespan"]
        cpu_factor = 1.0 / (1.0 + max(0.0, cpu_ms - 15.0) / 150.0)
        w_score = gpu_speedup * (0.85 + 0.15 * cpu_factor)

        workload_scores.append(w_score)
        gpu_speedups.append(gpu_speedup)
        unique_ratios.append(metrics["unique_token_ratio"])
        balances.append(metrics["rank_balance"])
        cpu_times.append(cpu_ms)
        per_workload.append(
            {
                "name": w.name,
                "regime": w.regime,
                "gpu_makespan": metrics["gpu_makespan"],
                "areal_gpu_makespan": ref_gpu,
                "gpu_speedup_vs_areal": gpu_speedup,
                "unique_token_ratio": metrics["unique_token_ratio"],
                "rank_balance": metrics["rank_balance"],
                "num_trees": metrics["num_trees"],
                "cpu_ms": cpu_ms,
                "workload_score": w_score,
            }
        )

    geom_score = math.exp(sum(math.log(max(1e-9, s)) for s in workload_scores) / len(workload_scores))
    min_score = min(workload_scores)
    combined_score = 0.7 * geom_score + 0.3 * min_score

    geom_gpu_speedup = math.exp(sum(math.log(max(1e-9, s)) for s in gpu_speedups) / len(gpu_speedups))
    mean_cpu_ms = sum(cpu_times) / len(cpu_times)
    cpu_speed_score = 100.0 / (10.0 + mean_cpu_ms)

    worst = sorted(per_workload, key=lambda x: x["workload_score"])[:3]
    return {
        "valid": True,
        "combined_score": combined_score,
        "gpu_speedup_vs_areal": geom_gpu_speedup,
        "min_gpu_speedup_vs_areal": min(gpu_speedups),
        "mean_unique_token_ratio": sum(unique_ratios) / len(unique_ratios),
        "mean_rank_balance": sum(balances) / len(balances),
        "mean_cpu_ms": mean_cpu_ms,
        "cpu_speed_score": cpu_speed_score,
        "worst_workloads": worst,
        "per_workload": per_workload,
    }
