"""80-Generation 4-Island OpenEvolve RSI runner for PrefixPack-RSI."""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openevolve.config import Config, LLMModelConfig
from openevolve.controller import OpenEvolve

from benchmark import (
    build_heldout_workloads,
    build_train_workloads,
    compute_reference_baselines,
    evaluate_packer_suite,
)

SOLVER_SYSTEM_PROMPT = """You are a world-class distributed LLM systems & algorithms researcher participating in an 80-generation evolutionary optimization (OpenEvolve).

Problem: Prefix-Aware Dynamic Sequence Packing & Multi-Rank Scheduling (`pack_prefix_trees`).
Signature (required inside `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`):
```python
def pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks):
```
Inputs:
- `sequences`: `list[list[int]]` of N token-ID sequences (`1 <= len(s) <= max_tokens_per_tree`). Arrival order may be heavily scrambled across multi-turn agent branches, GRPO groups, heavy-tail trajectories, and tight capacity bins.
- `max_tokens_per_tree`: integer capacity M on the EXACT unique prefix-trie token count U_t of every packed tree.
- `num_ranks`: integer number of data-parallel GPU ranks R (e.g., 4, 8, 16).

Output contract (strictly verified; any violation = 0.0 score):
- Return a non-empty list of `(rank_id, seq_indices)` tuples, where `0 <= rank_id < num_ranks`, every sequence index `0..N-1` appears EXACTLY ONCE across all trees, and every tree's exact compressed trie node count U_t <= max_tokens_per_tree.

Objective (Physics-grounded distributed RL step makespan):
- Each tree t with U_t unique trie tokens costs:
  `C_tree(U_t) = U_t + 0.6 * (U_t ** 2) / M + 0.08 * M`
  (Notice the quadratic self-attention term U_t^2 / M AND the fixed 0.08*M microbatch launch overhead!)
- Synchronized distributed GPU step makespan across R ranks is:
  `T_GPU = max_{r in 0..R-1} sum_{t assigned to r} C_tree(U_t)`
- Score is normalized against Official AReaL Greedy (`T_GPU_AReaL / T_GPU_yours`) with geometric mean (70%) + worst-case workload (30%), plus a gentle CPU latency factor (keep packing fast, ideally < 15ms per workload using Python stdlib / bisect / heapq / prefix-slice LCP).

Key Algorithmic Insights to Explore & Surpass Static Heuristics:
1. Do NOT blindly pack trees to M if splitting/balancing subtrees cuts U_t^2 / M or aligns total tree count / rank loads cleanly across `num_ranks` (elimination of straggler rank imbalance is huge when rank_balance < 0.98!).
2. Consider global prefix-trie / LCP structure: sorting sequences lexicographically puts shared prefixes adjacent, and adjacent `lcp[i] = LCP(seq[i-1], seq[i])` turns ANY contiguous slice [l..r] cost into O(1) incremental or fast segment computation!
3. Consider DP / optimal linear partitioning along prefix order, best-fit merging with cost-delta evaluation (`delta(C_tree)` rather than greedy token count), or iterative 2-opt / swap / move local search across trees and across ranks!
4. Keep code pure Python stdlib (`heapq`, `bisect`, `math`, etc. — fast, deterministic, zero external dependencies).

Return ONLY a single ```python ... ``` code block containing the complete module with `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`."""

SOLVER_SYSTEM_PROMPT_DIFF = """You are a world-class distributed LLM systems & algorithms researcher participating in multi-generation evolutionary code optimization (OpenEvolve Diff Mode).

Problem: Prefix-Aware Dynamic Sequence Packing & Multi-Rank Scheduling (`pack_prefix_trees`).
Inputs & Contract:
- `sequences`: `list[list[int]]` of N token-ID sequences (`1 <= len(s) <= max_tokens_per_tree`).
- `max_tokens_per_tree`: integer capacity M on EXACT unique prefix-trie token count U_t of every packed tree.
- `num_ranks`: integer number of data-parallel GPU ranks R (4, 8, 16, or more).
- Return non-empty list of `(rank_id, seq_indices)` tuples (`0 <= rank_id < num_ranks`), covering every `0..N-1` EXACTLY ONCE, with every tree's exact unique trie node count `U_t <= M`.

Objective (Physics-grounded distributed RL step makespan):
- Each tree t with U_t unique trie tokens costs: `C_tree(U_t) = U_t + 0.6 * (U_t ** 2) / M + 0.08 * M`.
- Synchronized distributed GPU step makespan across R ranks is: `T_GPU = max_{r} sum_{t on r} C_tree(U_t)`.
- Score balances geometric mean speedup over AReaL (70%) + worst-case workload (30%) + CPU speed bonus (keep mean CPU latency well below 5ms in pure Python stdlib).

High-Leverage Optimization Directions to Evolve Beyond Generation-1 Pareto Seeds:
1. Eliminate residual straggler rank imbalance across ALL R (4, 8, 16+): multi-rank swap/chain moves (2-for-2, 3-way cyclic rank exchanges, subset-sum DP / multi-start LPT+local-search) and makespan-aware tree splitting/re-merging targeted at both tight-bin and heavy-tail regimes.
2. Push unique-token compression further (`delta(C_tree)`): consider non-contiguous subtree merges across distant clusters, adaptive tree-size caps when rank load variance dominates vs when `0.08*M` fixed launch overhead dominates, and merging tiny leftover singletons/twins cleanly.
3. Cut Python CPU overhead (< 5ms mean): replace inner loops/sorting inside local search with incremental sums, early-exit lower bounds, compact prefix-trie node counts, or fast candidate pruning without losing solution quality.

CRITICAL OUTPUT FORMAT:
You MUST use OpenEvolve SEARCH/REPLACE diff blocks matching exact lines in `# Current Program` verbatim (do NOT rewrite the whole file in a ```python``` fence):
<<<<<<< SEARCH
exact lines from Current Program
=======
improved replacement lines
>>>>>>> REPLACE"""


def load_packer(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack_prefix_trees


async def run_evolution_async(
    work_dir: Path,
    iterations: int,
    seeds_dir: Path | None = None,
    results_dir: Path | None = None,
    diff_mode: bool = False,
) -> dict:
    seeds_dir = seeds_dir or (ROOT / "seeds")
    results_dir = results_dir or (ROOT / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    progress_log = results_dir / "eval_progress.jsonl"
    if progress_log.exists():
        progress_log.unlink()
    os.environ["PREFIX_PACK_PROGRESS_LOG"] = str(progress_log)

    default_seeds_dir = ROOT / "seeds"
    if seeds_dir.resolve() == default_seeds_dir.resolve():
        initial_program_path = seeds_dir / "seed_0_areal_greedy.py"
        island_seeds = [
            None,
            str(seeds_dir / "seed_1_verl_kk.py"),
            str(seeds_dir / "seed_2_lex_ffd_lpt.py"),
            str(seeds_dir / "seed_3_subtree_lpt.py"),
        ]
    else:
        custom_seeds = sorted(seeds_dir.glob("*.py"))
        if not custom_seeds:
            raise FileNotFoundError(f"No .py seed files found in {seeds_dir}")
        initial_program_path = custom_seeds[0]
        island_seeds = [None] + [str(p) for p in custom_seeds[1:4]]
        while len(island_seeds) < 4:
            island_seeds.append(None)

    cfg = Config()
    cfg.random_seed = 42
    cfg.language = "python"
    cfg.diff_based_evolution = bool(diff_mode)
    cfg.full_rewrite_probability = 0.0
    cfg.max_code_length = 100000
    cfg.checkpoint_interval = 12 if diff_mode else 20
    cfg.database.num_islands = 4
    cfg.database.island_initial_programs = island_seeds
    cfg.database.migration_interval = 6 if diff_mode else 10
    cfg.database.migration_rate = 0.25 if diff_mode else 0.2
    cfg.database.population_size = 140
    cfg.database.archive_size = 48
    cfg.database.feature_dimensions = ["complexity", "cpu_speed_score"]
    cfg.evaluator.cascade_evaluation = False
    cfg.evaluator.max_retries = 0
    cfg.evaluator.parallel_evaluations = 4
    cfg.evaluator.timeout = 45
    cfg.prompt.system_message = SOLVER_SYSTEM_PROMPT_DIFF if diff_mode else SOLVER_SYSTEM_PROMPT
    cfg.prompt.include_artifacts = True
    cfg.prompt.num_top_programs = 3 if diff_mode else 4
    cfg.prompt.num_diverse_programs = 2
    cfg.evolution_trace.enabled = True
    cfg.evolution_trace.format = "jsonl"
    cfg.evolution_trace.include_code = False
    cfg.evolution_trace.output_path = str(results_dir / "evolution_trace_log.jsonl")
    cfg.llm.manual_mode = True
    cfg.llm.models = [
        LLMModelConfig(
            name="prefix-pack-rsi",
            api_key="manual",
            manual_mode=True,
            timeout=1800,
            retries=0,
            weight=1.0,
        )
    ]
    cfg.llm.evaluator_models = []

    controller = OpenEvolve(
        initial_program_path=str(initial_program_path),
        evaluation_file=str(ROOT / "rsi_evaluator.py"),
        config=cfg,
        output_dir=str(work_dir),
    )

    best_program = await controller.run(iterations=iterations)
    best_path = results_dir / "best_evolved_packer.py"
    if best_program is not None:
        best_path.write_text(best_program.code, encoding="utf-8")

    return {
        "best_id": best_program.id if best_program else None,
        "best_metrics": best_program.metrics if best_program else {},
        "best_path": str(best_path),
    }


def _eval_with_warmup(fn, train, train_refs, heldout, heldout_refs):
    # Warmup JIT/caches lightly on first workload for clean CPU timing
    fn([list(s) for s in train[0].sequences], train[0].max_tokens_per_tree, train[0].num_ranks)
    tr = evaluate_packer_suite(fn, train, train_refs)
    ho = evaluate_packer_suite(fn, heldout, heldout_refs)
    return tr, ho


def write_heldout_comparison(results_dir: Path, zeroshot_path: Path | None) -> dict:
    train = build_train_workloads()
    heldout = build_heldout_workloads()
    train_refs = compute_reference_baselines(train)
    heldout_refs = compute_reference_baselines(heldout)

    entries = []
    competitors = [
        ("AReaL Official (_greedy_build_tries)", ROOT / "seeds" / "seed_0_areal_greedy.py"),
        ("verl Official (karmarkar_karp)", ROOT / "seeds" / "seed_1_verl_kk.py"),
        ("Human Baseline (Lex+FFD+LPT)", ROOT / "seeds" / "seed_2_lex_ffd_lpt.py"),
        ("Human Baseline (Subtree+BestFit+LPT)", ROOT / "seeds" / "seed_3_subtree_lpt.py"),
    ]
    round1_harvested = ROOT / "results" / "best_harvested_packer.py"
    best_evolved = results_dir / "best_evolved_packer.py"
    if round1_harvested.exists() and round1_harvested.resolve() != best_evolved.resolve():
        competitors.append(("Round-1 Harvested Champion (#65)", round1_harvested))
    if best_evolved.exists():
        evo_label = (
            "PrefixPack-RSI Stage-2 Champion (Multi-Gen 4-Island Diff)"
            if results_dir.name == "stage2_rsi"
            else "PrefixPack-RSI Champion (80-Gen 4-Island)"
        )
        competitors.append((evo_label, best_evolved))

    for label, path in competitors:
        fn = load_packer(path)
        tr, ho = _eval_with_warmup(fn, train, train_refs, heldout, heldout_refs)
        entries.append(
            {
                "method": label,
                "train": {k: v for k, v in tr.items() if k != "per_workload"},
                "heldout": {k: v for k, v in ho.items() if k != "per_workload"},
                "heldout_per_workload": ho.get("per_workload", []),
            }
        )

    if zeroshot_path and zeroshot_path.exists():
        zs = json.loads(zeroshot_path.read_text(encoding="utf-8"))
        best_zs = zs.get("best_by_train")
        if best_zs and best_zs.get("valid") and best_zs.get("code"):
            ns: dict = {}
            exec(compile(best_zs["code"], "<zeroshot_best>", "exec"), ns)
            tr_zs, ho_zs = _eval_with_warmup(ns["pack_prefix_trees"], train, train_refs, heldout, heldout_refs)
            entries.insert(
                4,
                {
                    "method": "Zero-Shot Gemini Pro (Best of 3)",
                    "train": {k: v for k, v in tr_zs.items() if k != "per_workload"},
                    "heldout": {k: v for k, v in ho_zs.items() if k != "per_workload"},
                    "heldout_per_workload": ho_zs.get("per_workload", []),
                },
            )

    # Write evolution curve CSV from eval_progress.jsonl
    progress_log = results_dir / "eval_progress.jsonl"
    curve_csv = results_dir / "evolution_curve.csv"
    if progress_log.exists():
        best_so_far = 0.0
        rows = []
        for idx, line in enumerate(progress_log.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            sc = float(item.get("combined_score", 0.0))
            if sc > best_so_far:
                best_so_far = sc
            rows.append(
                {
                    "eval_idx": idx,
                    "valid": item.get("valid"),
                    "combined_score": sc,
                    "best_so_far": best_so_far,
                    "gpu_speedup_vs_areal": item.get("gpu_speedup_vs_areal", 0.0),
                    "mean_rank_balance": item.get("mean_rank_balance", 0.0),
                    "mean_unique_token_ratio": item.get("mean_unique_token_ratio", 1.0),
                    "mean_cpu_ms": item.get("mean_cpu_ms", 0.0),
                }
            )
        with curve_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "eval_idx",
                    "valid",
                    "combined_score",
                    "best_so_far",
                    "gpu_speedup_vs_areal",
                    "mean_rank_balance",
                    "mean_unique_token_ratio",
                    "mean_cpu_ms",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    out_json = results_dir / "heldout_comparison.json"
    out_json.write_text(json.dumps({"leaderboard": entries}, indent=2), encoding="utf-8")

    # Write RESULTS_SUMMARY.md
    lines = [
        "# PrefixPack-RSI: 24-Workload Held-Out Generalization Leaderboard",
        "",
        "| Method | Train Score | Held-Out Score | Held-Out GPU Speedup vs AReaL | Unique Token Ratio | Rank Balance | Mean CPU (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in entries:
        tr = e["train"]
        ho = e["heldout"]
        lines.append(
            f"| {e['method']} | `{tr.get('combined_score', 0.0):.4f}` | "
            f"`{ho.get('combined_score', 0.0):.4f}` | "
            f"**`{ho.get('gpu_speedup_vs_areal', 0.0):.3f}×`** | "
            f"`{ho.get('mean_unique_token_ratio', 1.0):.3f}` | "
            f"`{ho.get('mean_rank_balance', 0.0):.3f}` | "
            f"`{ho.get('mean_cpu_ms', 0.0):.2f} ms` |"
        )
    (results_dir / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"leaderboard": entries}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/prefix_pack_rsi_run")
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--zeroshot-json", default="")
    parser.add_argument("--seeds-dir", default="")
    parser.add_argument("--results-dir", default="")
    parser.add_argument("--diff-mode", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("ENABLE_ARTIFACTS", "true")
    work_dir = Path(args.work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    seeds_dir = Path(args.seeds_dir) if args.seeds_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else (ROOT / "results")
    t0 = time.time()
    evo_info = asyncio.run(
        run_evolution_async(
            work_dir,
            args.iterations,
            seeds_dir=seeds_dir,
            results_dir=results_dir,
            diff_mode=bool(args.diff_mode),
        )
    )
    zs_path = Path(args.zeroshot_json) if args.zeroshot_json else (ROOT / "results" / "zeroshot_pro_ablation.json")
    comp = write_heldout_comparison(results_dir, zs_path)
    elapsed = round(time.time() - t0, 2)
    print(
        json.dumps(
            {
                "status": "completed",
                "elapsed_seconds": elapsed,
                "evolution": evo_info,
                "leaderboard": [
                    {
                        "method": e["method"],
                        "heldout_score": round(e["heldout"].get("combined_score", 0.0), 4),
                        "heldout_gpu_speedup": round(e["heldout"].get("gpu_speedup_vs_areal", 0.0), 3),
                        "rank_balance": round(e["heldout"].get("mean_rank_balance", 0.0), 3),
                        "unique_token_ratio": round(e["heldout"].get("mean_unique_token_ratio", 1.0), 3),
                        "cpu_ms": round(e["heldout"].get("mean_cpu_ms", 0.0), 2),
                    }
                    for e in comp["leaderboard"]
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
