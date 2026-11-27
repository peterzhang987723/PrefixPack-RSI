"""Definitive same-process warmup + median-CPU benchmark, OOD scaling, and stress audit."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (
    Workload,
    build_heldout_workloads,
    build_train_workloads,
    compute_reference_baselines,
    verify_and_measure_packing,
)


def compile_packer(code: str, label: str) -> Callable[[List[List[int]], int, int], List[Tuple[int, List[int]]]]:
    ns: Dict[str, Any] = {"__name__": label}
    exec(compile(code, label, "exec"), ns)
    fn = ns.get("pack_prefix_trees")
    if fn is None or not callable(fn):
        raise AttributeError(f"Missing pack_prefix_trees in {label}")
    return fn


def evaluate_suite_median(
    pack_fn: Callable[[List[List[int]], int, int], List[Tuple[int, List[int]]]],
    workloads: Sequence[Workload],
    areal_refs: Dict[str, Dict[str, float]],
    verl_refs: Dict[str, Dict[str, float]],
    repeats: int = 3,
) -> Dict[str, Any]:
    """1 warmup + 3 timed passes reporting deterministic GPU metrics and median CPU latency."""
    # Unmeasured warmup across first 2 workloads
    for w in workloads[:2]:
        pack_fn([list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks)

    per_workload: List[Dict[str, Any]] = []
    workload_scores: List[float] = []
    speedups_areal: List[float] = []
    speedups_verl: List[float] = []
    unique_ratios: List[float] = []
    balances: List[float] = []
    cpu_medians: List[float] = []

    for w in workloads:
        timings: List[float] = []
        last_metrics: Dict[str, float] = {}
        for rep in range(repeats):
            seqs_copy = [list(s) for s in w.sequences]
            t0 = time.perf_counter()
            out = pack_fn(seqs_copy, w.max_tokens_per_tree, w.num_ranks)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            timings.append(dt_ms)
            if rep == 0:
                ok, metrics, msg = verify_and_measure_packing(w, out)
                if not ok:
                    raise RuntimeError(f"Contract violation on {w.name}: {msg}")
                last_metrics = metrics

        med_cpu = statistics.median(timings)
        ref_areal = areal_refs[w.name]["gpu_makespan"]
        ref_verl = verl_refs[w.name]["gpu_makespan"]
        spd_areal = ref_areal / last_metrics["gpu_makespan"]
        spd_verl = ref_verl / last_metrics["gpu_makespan"]
        cpu_factor = 1.0 / (1.0 + max(0.0, med_cpu - 15.0) / 150.0)
        w_score = spd_areal * (0.85 + 0.15 * cpu_factor)

        workload_scores.append(w_score)
        speedups_areal.append(spd_areal)
        speedups_verl.append(spd_verl)
        unique_ratios.append(last_metrics["unique_token_ratio"])
        balances.append(last_metrics["rank_balance"])
        cpu_medians.append(med_cpu)
        per_workload.append(
            {
                "name": w.name,
                "regime": w.regime,
                "num_ranks": w.num_ranks,
                "max_tokens_per_tree": w.max_tokens_per_tree,
                "num_sequences": len(w.sequences),
                "gpu_makespan": last_metrics["gpu_makespan"],
                "areal_gpu_makespan": ref_areal,
                "verl_gpu_makespan": ref_verl,
                "gpu_speedup_vs_areal": spd_areal,
                "gpu_speedup_vs_verl": spd_verl,
                "unique_token_ratio": last_metrics["unique_token_ratio"],
                "rank_balance": last_metrics["rank_balance"],
                "num_trees": last_metrics["num_trees"],
                "cpu_ms": med_cpu,
                "workload_score": w_score,
            }
        )

    geom_score = math.exp(sum(math.log(max(1e-9, s)) for s in workload_scores) / len(workload_scores))
    min_score = min(workload_scores)
    combined_score = 0.7 * geom_score + 0.3 * min_score
    geom_spd_areal = math.exp(sum(math.log(max(1e-9, s)) for s in speedups_areal) / len(speedups_areal))
    geom_spd_verl = math.exp(sum(math.log(max(1e-9, s)) for s in speedups_verl) / len(speedups_verl))
    mean_cpu_ms = sum(cpu_medians) / len(cpu_medians)

    return {
        "valid": True,
        "combined_score": combined_score,
        "gpu_speedup_vs_areal": geom_spd_areal,
        "gpu_speedup_vs_verl": geom_spd_verl,
        "min_gpu_speedup_vs_areal": min(speedups_areal),
        "mean_unique_token_ratio": sum(unique_ratios) / len(unique_ratios),
        "mean_rank_balance": sum(balances) / len(balances),
        "mean_cpu_ms": mean_cpu_ms,
        "cpu_speed_score": 100.0 / (10.0 + mean_cpu_ms),
        "per_workload": per_workload,
    }


def group_breakdown(per_workload: List[Dict[str, Any]], key: str) -> Dict[str, Dict[str, float]]:
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for row in per_workload:
        buckets[row[key]].append(row)
    out: Dict[str, Dict[str, float]] = {}
    for gval in sorted(buckets.keys()):
        rows = buckets[gval]
        sp_a = [r["gpu_speedup_vs_areal"] for r in rows]
        sp_v = [r["gpu_speedup_vs_verl"] for r in rows]
        bals = [r["rank_balance"] for r in rows]
        uniqs = [r["unique_token_ratio"] for r in rows]
        cpus = [r["cpu_ms"] for r in rows]
        out[str(gval)] = {
            "count": float(len(rows)),
            "geom_speedup_vs_areal": round(math.exp(sum(math.log(s) for s in sp_a) / len(sp_a)), 4),
            "geom_speedup_vs_verl": round(math.exp(sum(math.log(s) for s in sp_v) / len(sp_v)), 4),
            "min_speedup_vs_areal": round(min(sp_a), 4),
            "mean_rank_balance": round(sum(bals) / len(bals), 4),
            "mean_unique_token_ratio": round(sum(uniqs) / len(uniqs), 4),
            "mean_cpu_ms": round(sum(cpus) / len(cpus), 3),
        }
    return out


def run_stress_audit(pack_fn: Callable[[List[List[int]], int, int], List[Tuple[int, List[int]]]]) -> Dict[str, Any]:
    rng = random.Random(20261127)
    cases: List[Workload] = [
        Workload("edge_n1_r4", "edge", [[10, 20, 30, 40]], 128, 4),
        Workload("edge_n2_identical_r8", "edge", [[7, 8, 9] * 20, [7, 8, 9] * 20], 128, 8),
        Workload("edge_all_identical_r4", "edge", [[1, 2, 3, 4, 5] for _ in range(40)], 64, 4),
        Workload("edge_all_disjoint_r8", "edge", [[1000 + i * 200 + j for j in range(50)] for i in range(32)], 100, 8),
        Workload("edge_exact_capacity_r4", "edge", [[i * 1000 + j for j in range(256)] for i in range(12)], 256, 4),
        Workload("edge_r1_single_rank", "edge", [[1, 2, 3] + [rng.randint(10, 99) for _ in range(20)] for _ in range(50)], 256, 1),
        Workload("edge_r32_many_ranks", "edge", [[rng.randint(1, 5), rng.randint(1, 5)] + [rng.randint(10, 999) for _ in range(40)] for _ in range(96)], 256, 32),
        Workload(
            "edge_one_huge_150_tiny_r8",
            "edge",
            [list(range(1024))] + [[rng.randint(1, 4)] + [rng.randint(10, 500) for _ in range(15)] for _ in range(150)],
            1024,
            8,
        ),
    ]
    for k in range(20):
        m = rng.choice([256, 512, 1024, 2048])
        r = rng.choice([1, 2, 4, 8, 16])
        n = rng.randint(3, 180)
        roots = [[rng.randint(1, 500) for _ in range(rng.randint(1, max(2, m // 4)))] for _ in range(rng.randint(1, 8))]
        seqs = []
        for _ in range(n):
            rt = rng.choice(roots)
            extra_len = rng.randint(1, max(1, m - len(rt)))
            seqs.append((rt + [rng.randint(501, 50000) for _ in range(extra_len)])[:m])
        cases.append(Workload(f"fuzz_{k}", "fuzz", seqs, m, r))

    passed = 0
    for w in cases:
        out = pack_fn([list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks)
        ok, _, msg = verify_and_measure_packing(w, out)
        if not ok:
            raise AssertionError(f"Stress case {w.name} failed: {msg}")
        passed += 1
    return {"total_stress_cases": len(cases), "passed": passed, "all_valid": passed == len(cases)}


def main() -> None:
    train = build_train_workloads()
    heldout = build_heldout_workloads()

    verl_code = (ROOT / "seeds" / "seed_1_verl_kk.py").read_text(encoding="utf-8")
    verl_fn = compile_packer(verl_code, "verl_ref")

    def compute_verl_refs(wlist: Sequence[Workload]) -> Dict[str, Dict[str, float]]:
        refs = {}
        for w in wlist:
            out = verl_fn([list(s) for s in w.sequences], w.max_tokens_per_tree, w.num_ranks)
            ok, metrics, msg = verify_and_measure_packing(w, out)
            if not ok:
                raise RuntimeError(f"verl ref failed on {w.name}: {msg}")
            refs[w.name] = metrics
        return refs

    train_areal_refs = compute_reference_baselines(train)
    heldout_areal_refs = compute_reference_baselines(heldout)
    train_verl_refs = compute_verl_refs(train)
    heldout_verl_refs = compute_verl_refs(heldout)

    zs_data = json.loads((ROOT / "results" / "zeroshot_pro_ablation.json").read_text(encoding="utf-8"))
    zs_code = zs_data["best_by_train"]["code"]

    competitors = [
        ("verl Official (karmarkar_karp)", (ROOT / "seeds" / "seed_1_verl_kk.py").read_text(encoding="utf-8")),
        ("AReaL Official (_greedy_build_tries)", (ROOT / "seeds" / "seed_0_areal_greedy.py").read_text(encoding="utf-8")),
        ("Human Baseline (Lex+FFD+LPT)", (ROOT / "seeds" / "seed_2_lex_ffd_lpt.py").read_text(encoding="utf-8")),
        ("Human Baseline (Subtree+BestFit+LPT)", (ROOT / "seeds" / "seed_3_subtree_lpt.py").read_text(encoding="utf-8")),
        ("Zero-Shot Gemini Pro (Best of 3, Train-Selected)", zs_code),
        ("PrefixPack-RSI Round-1 (80-Call Gen-1 Harvest, #65)", (ROOT / "results" / "best_harvested_packer.py").read_text(encoding="utf-8")),
        ("PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)", (ROOT / "results" / "stage2_rsi" / "best_stage2_packer.py").read_text(encoding="utf-8")),
    ]

    leaderboard = []
    stage2_stress = None
    for label, code in competitors:
        fn = compile_packer(code, label)
        tr = evaluate_suite_median(fn, train, train_areal_refs, train_verl_refs, repeats=3)
        ho = evaluate_suite_median(fn, heldout, heldout_areal_refs, heldout_verl_refs, repeats=3)
        if "Stage-2" in label:
            stage2_stress = run_stress_audit(fn)
        leaderboard.append(
            {
                "method": label,
                "code_chars": len(code),
                "train": {k: v for k, v in tr.items() if k != "per_workload"},
                "heldout": {k: v for k, v in ho.items() if k != "per_workload"},
                "heldout_regimes": group_breakdown(ho["per_workload"], "regime"),
                "heldout_by_ranks": group_breakdown(ho["per_workload"], "num_ranks"),
                "heldout_per_workload": ho["per_workload"],
            }
        )

    payload = {
        "methodology": {
            "train_workloads": len(train),
            "heldout_workloads": len(heldout),
            "warmup_passes": 1,
            "timed_repeats": 3,
            "cpu_metric": "median_per_workload_ms",
            "selection_rule": "train_only_combined_score_zero_heldout_leakage",
        },
        "stage2_stress_audit": stage2_stress,
        "leaderboard": leaderboard,
    }
    json_out = ROOT / "results" / "FINAL_BENCHMARK_REPORT.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# PrefixPack-RSI Definitive Benchmark Report (34 RL Workloads + 28 Stress Tests)",
        "",
        "> **Protocol**: Zero held-out leakage (Train-only model selection), same-process execution, `1` warmup + `3` timed repeats (median CPU per workload), exact trie & partition verification (`verify_and_measure_packing`).",
        "",
        "## 1. Main Leaderboard (10 Train + 24 Locked Held-Out)",
        "",
        "| Method | Chars | Train Score | Held-Out Score | Held-Out vs AReaL | Held-Out vs verl | Min Held-Out vs AReaL | Unique Token Ratio | Rank Balance | Median CPU (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in leaderboard:
        tr = e["train"]
        ho = e["heldout"]
        lines.append(
            f"| {e['method']} | `{e['code_chars']}` | `{tr['combined_score']:.4f}` | "
            f"`{ho['combined_score']:.4f}` | **`{ho['gpu_speedup_vs_areal']:.4f}×`** | "
            f"**`{ho['gpu_speedup_vs_verl']:.4f}×`** | `{ho['min_gpu_speedup_vs_areal']:.4f}×` | "
            f"`{ho['mean_unique_token_ratio']:.4f}` | `{ho['mean_rank_balance']:.4f}` | "
            f"`{ho['mean_cpu_ms']:.2f} ms` |"
        )

    lines.extend(["", "## 2. Per-Regime Held-Out GPU Speedup vs AReaL (24 Workloads)", ""])
    focus = leaderboard[3:]  # Human Subtree, Zero-Shot Pro, Round-1, Stage-2
    lines.append("| Regime (#) | " + " | ".join(m["method"].split(" (")[0] for m in focus) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in focus) + " |")
    for reg in leaderboard[0]["heldout_regimes"].keys():
        cnt = int(leaderboard[0]["heldout_regimes"][reg]["count"])
        cells = [
            f"`{m['heldout_regimes'][reg]['geom_speedup_vs_areal']:.4f}×` (bal `{m['heldout_regimes'][reg]['mean_rank_balance']:.4f}`)"
            for m in focus
        ]
        lines.append(f"| `{reg}` ({cnt}) | " + " | ".join(cells) + " |")

    lines.extend(["", "## 3. OOD Data-Parallel Rank Scaling on Held-Out (Trained on R in {4, 8}; Audited on R=4, 8, and OOD R=16)", ""])
    lines.append("| Ranks (R) | # Workloads | " + " | ".join(m["method"].split(" (")[0] for m in focus) + " |")
    lines.append("| :---: | :---: | " + " | ".join(":---:" for _ in focus) + " |")
    for r_key in ["4", "8", "16"]:
        cnt = int(leaderboard[0]["heldout_by_ranks"][r_key]["count"])
        cells = [
            f"`{m['heldout_by_ranks'][r_key]['geom_speedup_vs_areal']:.4f}×` (bal `{m['heldout_by_ranks'][r_key]['mean_rank_balance']:.4f}`)"
            for m in focus
        ]
        tag = "OOD R=16" if r_key == "16" else f"R={r_key}"
        lines.append(f"| `{tag}` | {cnt} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 4. Stress & Contract Edge-Case Audit (Stage-2 Champion `bff870e3`)",
            "",
            f"- **24 Held-Out + 10 Train workloads**: `34/34` passed exact contract (`U_t <= M`, partition bijection, valid ranks).",
            f"- **Adversarial & Boundary Stress Suite**: `{stage2_stress['passed']}/{stage2_stress['total_stress_cases']}` passed (`N=1`, identical sequences, fully disjoint sequences, `len(s)==M`, `R=1`, `R=32`, single-huge + 150-tiny, 20 random fuzz batches).",
        ]
    )

    md_out = ROOT / "results" / "FINAL_BENCHMARK_REPORT.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "stress_audit": stage2_stress,
                "summary": [
                    {
                        "method": e["method"],
                        "train_score": round(e["train"]["combined_score"], 5),
                        "heldout_score": round(e["heldout"]["combined_score"], 5),
                        "vs_areal": round(e["heldout"]["gpu_speedup_vs_areal"], 4),
                        "vs_verl": round(e["heldout"]["gpu_speedup_vs_verl"], 4),
                        "rank_balance": round(e["heldout"]["mean_rank_balance"], 4),
                        "cpu_ms": round(e["heldout"]["mean_cpu_ms"], 2),
                    }
                    for e in leaderboard
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
