"""Unit & property tests for the zero-GPU cross-framework prefix cache benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from cross_framework_bench.run_4framework_bench import (
    StandaloneBlockPoolSim,
    StandaloneRadixCacheSim,
    _dfs_weight_order,
    _run_fcfs_or_dfs_policy,
    _run_lpm_policy,
)


def test_block_alignment_vs_token_radix_granularity() -> None:
    """Shared prefix of 25 tokens yields 16 cached tokens for B=16 and 25 for P=1."""
    s1 = list(range(1, 26)) + [1001, 1002, 1003, 1004, 1005, 1006, 1007]
    s2 = list(range(1, 26)) + [2001, 2002, 2003, 2004, 2005, 2006, 2007]

    bp = StandaloneBlockPoolSim(capacity_tokens=512, block_size=16)
    h1, _ = bp.process(s1)
    h2, _ = bp.process(s2)
    assert (h1, h2) == (0, 16)

    rc16 = StandaloneRadixCacheSim(capacity_tokens=512, page_size=16)
    r16_1, _ = rc16.process(s1)
    r16_2, _ = rc16.process(s2)
    assert (r16_1, r16_2) == (0, 16)

    rc1 = StandaloneRadixCacheSim(capacity_tokens=512, page_size=1)
    r1_1, _ = rc1.process(s1)
    r1_2, _ = rc1.process(s2)
    assert (r1_1, r1_2) == (0, 25)


def test_kv_budget_monotonicity_and_dfs_lpm_under_tight_cache() -> None:
    """Larger KV capacity never degrades FCFS hits, and DFS/LPM beat interleaved FCFS under tight KV."""
    p0 = list(range(1, 201))
    p1 = list(range(1001, 1201))
    p2 = list(range(2001, 2201))
    # Interleaved arrival of 3 roots x 2 branches each
    seqs = [
        p0 + [10, 11],
        p1 + [20, 21],
        p2 + [30, 31],
        p0 + [12, 13],
        p1 + [22, 23],
        p2 + [32, 33],
    ]

    # Tight KV budget fits ~1.5 roots (300 tokens): interleaved FCFS evicts roots before reuse
    fcfs_tight = _run_fcfs_or_dfs_policy(seqs, 300, "sglang", 1, list(range(len(seqs))))
    fcfs_wide = _run_fcfs_or_dfs_policy(seqs, 1200, "sglang", 1, list(range(len(seqs))))
    assert fcfs_wide["cached_tokens"] >= fcfs_tight["cached_tokens"]
    assert fcfs_tight["cached_tokens"] == 0

    dfs_tight = _run_fcfs_or_dfs_policy(seqs, 300, "sglang", 1, _dfs_weight_order(seqs))
    lpm_tight = _run_lpm_policy(seqs, 300)
    assert dfs_tight["cached_tokens"] == 600
    assert lpm_tight["cached_tokens"] == 600


def test_generated_report_schema_if_present() -> None:
    report_path = Path(__file__).resolve().parent.parent / "results" / "CROSS_FRAMEWORK_BENCHMARK_REPORT.json"
    if not report_path.exists():
        return
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["workload_count"] == 24
    assert len(data["track_a_serving_kv_reuse"]) == 5
    assert len(data["track_b_rl_training_packing"]["leaderboard_heldout"]) == 7
    assert len(data["track_c_audit_scorecard"]) == 5
