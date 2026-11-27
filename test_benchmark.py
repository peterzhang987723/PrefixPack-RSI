"""Unit tests verifying exact trie token counter, formal packing contract, and all 4 seed baselines."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (
    Workload,
    build_heldout_workloads,
    build_train_workloads,
    compute_reference_baselines,
    evaluate_packer_suite,
    exact_trie_token_count,
    verify_and_measure_packing,
)


def naive_dict_trie_count(sequences, indices):
    root = {}
    nodes = 0
    for idx in indices:
        cur = root
        for tok in sequences[idx]:
            if tok not in cur:
                cur[tok] = {}
                nodes += 1
            cur = cur[tok]
    return nodes


def load_packer(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack_prefix_trees


def test_exact_trie_token_count_matches_naive_dict_oracle():
    rng = random.Random(42)
    for _ in range(100):
        roots = [[rng.randint(0, 50) for _ in range(rng.randint(5, 45))] for _ in range(3)]
        seqs = []
        for r in roots:
            for _ in range(rng.randint(2, 6)):
                seqs.append(r + [rng.randint(0, 50) for _ in range(rng.randint(1, 60))])
        subset = rng.sample(range(len(seqs)), k=rng.randint(1, len(seqs)))
        assert exact_trie_token_count(seqs, subset) == naive_dict_trie_count(seqs, subset)


def test_formal_contract_rejects_all_exploits():
    w = Workload(
        name="toy",
        regime="toy",
        sequences=[[1, 2, 3, 4], [1, 2, 5, 6], [7, 8, 9, 10]],
        max_tokens_per_tree=6,
        num_ranks=2,
    )
    assert verify_and_measure_packing(w, [(0, [0, 1]), (1, [2])])[0] is True
    assert verify_and_measure_packing(w, [(0, [0, 1])])[0] is False  # dropped seq 2
    assert verify_and_measure_packing(w, [(0, [0, 1]), (1, [1, 2])])[0] is False  # duplicate seq 1
    assert verify_and_measure_packing(w, [(0, [0, 2]), (1, [1])])[0] is False  # 8 tokens > 6
    assert verify_and_measure_packing(w, [(2, [0, 1]), (0, [2])])[0] is False  # bad rank 2
    assert verify_and_measure_packing(w, [(True, [0, 1]), (0, [2])])[0] is False  # bool rank


def test_all_four_seed_baselines_pass_train_and_heldout():
    train = build_train_workloads()
    heldout = build_heldout_workloads()
    train_refs = compute_reference_baselines(train)
    heldout_refs = compute_reference_baselines(heldout)

    for seed_file in sorted((ROOT / "seeds").glob("seed_*.py")):
        fn = load_packer(seed_file)
        tr = evaluate_packer_suite(fn, train, train_refs)
        ho = evaluate_packer_suite(fn, heldout, heldout_refs)
        assert tr["valid"], f"{seed_file.name} failed train: {tr.get('error')}"
        assert ho["valid"], f"{seed_file.name} failed heldout: {ho.get('error')}"
        print(
            f"{seed_file.name}: train_score={tr['combined_score']:.4f} "
            f"(speedup={tr['gpu_speedup_vs_areal']:.3f}x), "
            f"heldout_score={ho['combined_score']:.4f} "
            f"(speedup={ho['gpu_speedup_vs_areal']:.3f}x, "
            f"uniq_ratio={ho['mean_unique_token_ratio']:.3f}, "
            f"bal={ho['mean_rank_balance']:.3f}, cpu={ho['mean_cpu_ms']:.2f}ms)"
        )
