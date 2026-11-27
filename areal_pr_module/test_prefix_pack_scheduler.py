"""Verification and regression test suite for PrefixPack-RSI drop-in AReaL PR scheduler."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from areal_pr_module.prefix_pack_scheduler import (
    pack_prefix_trees,
    pack_sequences_for_areal_tree_attn,
)
from benchmark import (
    Workload,
    build_heldout_workloads,
    build_train_workloads,
    exact_trie_token_count,
    verify_and_measure_packing,
)


def test_pack_prefix_trees_all_34_workloads():
    all_workloads = build_train_workloads() + build_heldout_workloads()
    assert len(all_workloads) == 34
    for w in all_workloads:
        out = pack_prefix_trees([list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks)
        ok, _, msg = verify_and_measure_packing(w, out)
        assert ok, f"Contract violation on {w.name}: {msg}"


def test_pack_prefix_trees_edge_and_fuzz_cases():
    assert pack_prefix_trees([], 128, 4) == []

    edge_cases = [
        Workload("n1", "edge", [[10, 20, 30]], 64, 4),
        Workload("identical", "edge", [[1, 2, 3, 4] for _ in range(30)], 64, 8),
        Workload("exact_cap", "edge", [[i * 500 + j for j in range(128)] for i in range(10)], 128, 4),
        Workload("disjoint", "edge", [[1000 + i * 100 + j for j in range(32)] for i in range(25)], 64, 8),
        Workload("r1", "edge", [[1, 2, k] for k in range(20)], 64, 1),
        Workload("r32", "edge", [[k % 3, k + 10, k + 20] for k in range(80)], 64, 32),
    ]
    rng = random.Random(12345)
    for k in range(10):
        m = rng.choice([256, 512])
        r = rng.choice([2, 4, 8, 16])
        seqs = [[1, 2, rng.randint(1, 4)] + [rng.randint(10, 5000) for _ in range(rng.randint(5, 60))] for _ in range(40)]
        edge_cases.append(Workload(f"fuzz_{k}", "fuzz", seqs, m, r))

    for w in edge_cases:
        out = pack_prefix_trees([list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks)
        ok, _, msg = verify_and_measure_packing(w, out)
        assert ok, f"Edge/fuzz failure on {w.name}: {msg}"


def test_areal_tree_attn_adapter_contract():
    assert pack_sequences_for_areal_tree_attn([], 128, num_ranks=4) == [[], [], [], []]

    seqs = [
        [1, 2, 3, 4, 5],
        [1, 2, 3, 6, 7],
        [1, 2, 8, 9, 10],
        [50, 51, 52, 53],
        [50, 51, 54, 55],
    ]
    per_rank = pack_sequences_for_areal_tree_attn(seqs, max_tokens_per_tree=16, num_ranks=2)
    assert len(per_rank) == 2

    covered = []
    for trees in per_rank:
        for tree_seq_ids in trees:
            assert len(tree_seq_ids) > 0
            u_t = exact_trie_token_count(seqs, tree_seq_ids)
            assert u_t <= 16
            covered.extend(tree_seq_ids)
    assert sorted(covered) == list(range(len(seqs)))


def test_stage2_beats_all_baselines_in_final_report():
    report_path = ROOT / "results" / "FINAL_BENCHMARK_REPORT.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    by_method = {row["method"]: row for row in report["leaderboard"]}

    stage2 = by_method["PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)"]
    zeroshot = by_method["Zero-Shot Gemini Pro (Best of 3, Train-Selected)"]
    human = by_method["Human Baseline (Subtree+BestFit+LPT)"]
    areal = by_method["AReaL Official (_greedy_build_tries)"]
    verl = by_method["verl Official (karmarkar_karp)"]

    assert stage2["heldout"]["combined_score"] > zeroshot["heldout"]["combined_score"]
    assert stage2["heldout"]["gpu_speedup_vs_areal"] > zeroshot["heldout"]["gpu_speedup_vs_areal"]
    assert stage2["heldout"]["gpu_speedup_vs_areal"] > human["heldout"]["gpu_speedup_vs_areal"]
    assert stage2["heldout"]["gpu_speedup_vs_areal"] > areal["heldout"]["gpu_speedup_vs_areal"]
    assert stage2["heldout"]["gpu_speedup_vs_verl"] > verl["heldout"]["gpu_speedup_vs_verl"]
    assert report["stage2_stress_audit"]["all_valid"] is True


def test_single_rank_beats_areal_greedy_tree_token_ratio():
    from seeds.seed_0_areal_greedy import pack_prefix_trees as areal_greedy

    heldout = build_heldout_workloads()
    areal_ratios = []
    pp_ratios = []
    for w in heldout:
        raw = sum(len(s) for s in w.sequences)
        ar_out = areal_greedy([list(s) for s in w.sequences], w.max_tokens_per_tree, 1)
        ar_u = sum(exact_trie_token_count(w.sequences, idxs) for _, idxs in ar_out)
        areal_ratios.append(ar_u / raw)

        pp_trees = pack_sequences_for_areal_tree_attn([list(s) for s in w.sequences], w.max_tokens_per_tree, num_ranks=1)[0]
        pp_u = sum(exact_trie_token_count(w.sequences, idxs) for idxs in pp_trees)
        pp_ratios.append(pp_u / raw)

    mean_ar = sum(areal_ratios) / len(areal_ratios)
    mean_pp = sum(pp_ratios) / len(pp_ratios)
    assert mean_pp < mean_ar * 0.70, f"Expected single-rank token ratio reduction, got {mean_pp:.4f} vs {mean_ar:.4f}"
