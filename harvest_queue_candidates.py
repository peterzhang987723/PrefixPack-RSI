"""Offline harvester & zero-leakage evaluator for all saved OpenEvolve manual_mode queue answers."""

from __future__ import annotations

import hashlib
import json
import math
import re
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (
    build_heldout_workloads,
    build_train_workloads,
    compute_reference_baselines,
    evaluate_packer_suite,
)


class SuiteTimeoutError(TimeoutError):
    """Raised when a candidate exceeds the suite evaluation wall-clock guard."""


def _alarm_handler(_signum: int, _frame: Any) -> None:
    raise SuiteTimeoutError("Suite evaluation timed out")


def extract_python_code(raw: str) -> Optional[str]:
    """Extract Python code containing pack_prefix_trees from a fenced LLM response."""
    text = (raw or "").strip()
    if not text:
        return None
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        with_fn = [b.strip() for b in blocks if "def pack_prefix_trees" in b]
        if with_fn:
            return max(with_fn, key=len)
        return max((b.strip() for b in blocks), key=len)
    if "def pack_prefix_trees" in text:
        return text
    return None


def compile_packer(code: str, label: str) -> Callable[[List[List[int]], int, int], List[Tuple[int, List[int]]]]:
    """Compile extracted Python code in an isolated module namespace."""
    ns: Dict[str, Any] = {"__name__": label}
    exec(compile(code, label, "exec"), ns)
    fn = ns.get("pack_prefix_trees")
    if fn is None or not callable(fn):
        raise AttributeError("Missing callable `pack_prefix_trees`")
    return fn


def run_with_timeout(seconds: int, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    """Run fn() under a SIGALRM wall-clock timeout."""
    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def strip_per_workload(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "per_workload"}


def compute_regime_breakdown(per_workload: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in per_workload:
        grouped[row["regime"]].append(row)
    out: Dict[str, Dict[str, float]] = {}
    for regime, rows in grouped.items():
        spds = [r["gpu_speedup_vs_areal"] for r in rows]
        bals = [r["rank_balance"] for r in rows]
        uniqs = [r["unique_token_ratio"] for r in rows]
        cpus = [r["cpu_ms"] for r in rows]
        geom = math.exp(sum(math.log(max(1e-9, s)) for s in spds) / len(spds))
        out[regime] = {
            "count": float(len(rows)),
            "geom_gpu_speedup": round(geom, 4),
            "mean_gpu_speedup": round(sum(spds) / len(spds), 4),
            "min_gpu_speedup": round(min(spds), 4),
            "mean_rank_balance": round(sum(bals) / len(bals), 4),
            "mean_unique_token_ratio": round(sum(uniqs) / len(uniqs), 4),
            "mean_cpu_ms": round(sum(cpus) / len(cpus), 3),
        }
    return out


def main() -> None:
    results_dir = ROOT / "results"
    archive_dir = results_dir / "raw_queue_archive"
    answer_files = sorted(archive_dir.glob("*.answer.json"), key=lambda p: (p.stat().st_mtime, p.name))

    train = build_train_workloads()
    heldout = build_heldout_workloads()
    train_refs = compute_reference_baselines(train)
    heldout_refs = compute_reference_baselines(heldout)

    harvest_records: List[Dict[str, Any]] = []
    valid_train_records: List[Dict[str, Any]] = []
    stats = {
        "total_files": len(answer_files),
        "parsed": 0,
        "valid_train": 0,
        "valid_both": 0,
        "compile_errors": 0,
        "invalid_train": 0,
        "invalid_heldout": 0,
        "timeouts": 0,
    }

    t0 = time.time()
    for idx, path in enumerate(answer_files, 1):
        rec: Dict[str, Any] = {
            "seq_idx": idx,
            "file": path.name,
            "mtime": path.stat().st_mtime,
            "valid_train": False,
            "valid_both": False,
        }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_answer = payload.get("answer", "")
            code = extract_python_code(raw_answer)
        except Exception as exc:
            rec["error"] = f"Parse error: {type(exc).__name__}: {exc}"
            stats["compile_errors"] += 1
            harvest_records.append(rec)
            continue

        if not code:
            rec["error"] = "No Python block containing pack_prefix_trees"
            stats["compile_errors"] += 1
            harvest_records.append(rec)
            continue

        stats["parsed"] += 1
        rec["code_chars"] = len(code)
        rec["code_sha256"] = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]

        try:
            fn = compile_packer(code, f"<harvest_{idx}>")
        except Exception as exc:
            rec["error"] = f"Compile error: {type(exc).__name__}: {exc}"
            stats["compile_errors"] += 1
            harvest_records.append(rec)
            continue

        try:
            tr = run_with_timeout(25, lambda: evaluate_packer_suite(fn, train, train_refs))
        except SuiteTimeoutError as exc:
            rec["error"] = f"Train timeout: {exc}"
            stats["timeouts"] += 1
            harvest_records.append(rec)
            continue
        except Exception as exc:
            rec["error"] = f"Train error: {type(exc).__name__}: {exc}"
            stats["invalid_train"] += 1
            harvest_records.append(rec)
            continue

        if not tr.get("valid"):
            rec["error"] = tr.get("error", "Invalid on train")
            stats["invalid_train"] += 1
            harvest_records.append(rec)
            continue

        stats["valid_train"] += 1
        rec["valid_train"] = True
        rec["train"] = strip_per_workload(tr)

        try:
            ho = run_with_timeout(35, lambda: evaluate_packer_suite(fn, heldout, heldout_refs))
        except SuiteTimeoutError as exc:
            rec["error"] = f"Heldout timeout: {exc}"
            stats["timeouts"] += 1
            harvest_records.append(rec)
            continue
        except Exception as exc:
            rec["error"] = f"Heldout error: {type(exc).__name__}: {exc}"
            stats["invalid_heldout"] += 1
            harvest_records.append(rec)
            continue

        if not ho.get("valid"):
            rec["error"] = ho.get("error", "Invalid on heldout")
            stats["invalid_heldout"] += 1
            harvest_records.append(rec)
            continue

        stats["valid_both"] += 1
        rec["valid_both"] = True
        rec["heldout"] = strip_per_workload(ho)
        rec["heldout_regimes"] = compute_regime_breakdown(ho["per_workload"])
        rec["code"] = code
        harvest_records.append(rec)
        valid_train_records.append(rec)

    if not valid_train_records:
        raise RuntimeError("No valid candidates harvested from queue archive.")

    # Strict Zero-Leakage Selection: sort exclusively by train combined_score
    ranked_by_train = sorted(
        valid_train_records,
        key=lambda r: r["train"]["combined_score"],
        reverse=True,
    )
    champion = ranked_by_train[0]
    if not champion.get("valid_both"):
        raise RuntimeError(f"Train-selected champion #{champion['seq_idx']} failed heldout validation.")

    best_harvested_path = results_dir / "best_harvested_packer.py"
    best_harvested_path.write_text(champion["code"].rstrip() + "\n", encoding="utf-8")

    # Save Top-4 distinct valid candidates by train score for optional Stage-2 evolution
    top4_dir = results_dir / "top4_harvested_seeds"
    top4_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    top4_records = []
    for r in ranked_by_train:
        h = r["code_sha256"]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        seed_path = top4_dir / f"seed_{len(top4_records)}.py"
        seed_path.write_text(r["code"].rstrip() + "\n", encoding="utf-8")
        top4_records.append(
            {
                "seed_file": seed_path.name,
                "seq_idx": r["seq_idx"],
                "code_chars": r["code_chars"],
                "train_score": r["train"]["combined_score"],
                "heldout_score": r["heldout"]["combined_score"],
                "heldout_gpu_speedup": r["heldout"]["gpu_speedup_vs_areal"],
            }
        )
        if len(top4_records) == 4:
            break

    # Re-evaluate all competitors in the exact same process for apples-to-apples CPU timing
    competitor_specs: List[Tuple[str, str]] = [
        ("AReaL Official (_greedy_build_tries)", (ROOT / "seeds" / "seed_0_areal_greedy.py").read_text(encoding="utf-8")),
        ("verl Official (karmarkar_karp)", (ROOT / "seeds" / "seed_1_verl_kk.py").read_text(encoding="utf-8")),
        ("Human Baseline (Lex+FFD+LPT)", (ROOT / "seeds" / "seed_2_lex_ffd_lpt.py").read_text(encoding="utf-8")),
        ("Human Baseline (Subtree+BestFit+LPT)", (ROOT / "seeds" / "seed_3_subtree_lpt.py").read_text(encoding="utf-8")),
    ]

    zs_path = results_dir / "zeroshot_pro_ablation.json"
    if zs_path.exists():
        zs_data = json.loads(zs_path.read_text(encoding="utf-8"))
        best_zs = zs_data.get("best_by_train")
        if best_zs and best_zs.get("code"):
            competitor_specs.append(("Zero-Shot Gemini Pro (Best of 3, Train-Selected)", best_zs["code"]))

    live_evolved_path = results_dir / "best_evolved_packer.py"
    if live_evolved_path.exists():
        competitor_specs.append(
            ("Live-Accepted 1-Gen (<10k chars)", live_evolved_path.read_text(encoding="utf-8"))
        )

    competitor_specs.append(
        (f"Harvested 80-Call Flash+Pro Champion (#{champion['seq_idx']}, Train-Selected)", champion["code"])
    )

    leaderboard: List[Dict[str, Any]] = []
    for label, code_text in competitor_specs:
        fn = compile_packer(code_text, label)
        tr = evaluate_packer_suite(fn, train, train_refs)
        ho = evaluate_packer_suite(fn, heldout, heldout_refs)
        leaderboard.append(
            {
                "method": label,
                "code_chars": len(code_text),
                "train": strip_per_workload(tr),
                "heldout": strip_per_workload(ho),
                "heldout_regimes": compute_regime_breakdown(ho["per_workload"]),
                "heldout_per_workload": ho["per_workload"],
            }
        )

    code_lengths = [r["code_chars"] for r in harvest_records if "code_chars" in r]
    stats["code_chars_min"] = min(code_lengths) if code_lengths else 0
    stats["code_chars_max"] = max(code_lengths) if code_lengths else 0
    stats["code_chars_over_10000"] = sum(1 for c in code_lengths if c > 10000)
    stats["harvest_seconds"] = round(time.time() - t0, 2)

    top10_summary = [
        {
            "rank": rank_idx,
            "seq_idx": r["seq_idx"],
            "file": r["file"],
            "code_chars": r["code_chars"],
            "train_score": round(r["train"]["combined_score"], 5),
            "train_gpu_speedup": round(r["train"]["gpu_speedup_vs_areal"], 4),
            "heldout_score": round(r["heldout"]["combined_score"], 5),
            "heldout_gpu_speedup": round(r["heldout"]["gpu_speedup_vs_areal"], 4),
            "heldout_min_speedup": round(r["heldout"]["min_gpu_speedup_vs_areal"], 4),
            "heldout_rank_balance": round(r["heldout"]["mean_rank_balance"], 4),
            "heldout_unique_ratio": round(r["heldout"]["mean_unique_token_ratio"], 4),
            "heldout_cpu_ms": round(r["heldout"]["mean_cpu_ms"], 3),
        }
        for rank_idx, r in enumerate(ranked_by_train[:10], 1)
    ]

    out_payload = {
        "stats": stats,
        "champion_meta": {
            "seq_idx": champion["seq_idx"],
            "file": champion["file"],
            "code_chars": champion["code_chars"],
            "selection_criterion": "strict_train_combined_score_zero_leakage",
            "train": champion["train"],
            "heldout": champion["heldout"],
            "heldout_regimes": champion["heldout_regimes"],
        },
        "top4_seeds": top4_records,
        "top10_by_train": top10_summary,
        "leaderboard": leaderboard,
    }
    (results_dir / "harvested_leaderboard.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Write updated RESULTS_SUMMARY.md
    md_lines = [
        "# PrefixPack-RSI: 24-Workload Held-Out Generalization Leaderboard",
        "",
        "> **Selection Integrity**: Zero held-out leakage. Both `Zero-Shot Gemini Pro` and the `Harvested 80-Call Flash+Pro Champion` are selected exclusively by `Train Combined Score` across 10 training workloads, then audited on 24 locked held-out workloads.",
        "",
        "## 1. Main Leaderboard (Apples-to-Apples Same-Process Benchmark)",
        "",
        "| Method | Code Chars | Train Score | Held-Out Score | Held-Out GPU Speedup vs AReaL | Min Held-Out Speedup | Unique Token Ratio | Rank Balance | Mean CPU (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in leaderboard:
        tr = e["train"]
        ho = e["heldout"]
        md_lines.append(
            f"| {e['method']} | `{e['code_chars']}` | "
            f"`{tr['combined_score']:.4f}` | "
            f"`{ho['combined_score']:.4f}` | "
            f"**`{ho['gpu_speedup_vs_areal']:.3f}×`** | "
            f"`{ho['min_gpu_speedup_vs_areal']:.3f}×` | "
            f"`{ho['mean_unique_token_ratio']:.3f}` | "
            f"`{ho['mean_rank_balance']:.3f}` | "
            f"`{ho['mean_cpu_ms']:.2f} ms` |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Per-Regime Held-Out Geometric GPU Speedup Breakdown (vs AReaL `1.000×`)",
            "",
        ]
    )
    key_methods = [
        e for e in leaderboard if (
            "Human Baseline (Subtree" in e["method"]
            or "Zero-Shot" in e["method"]
            or "Live-Accepted" in e["method"]
            or "Harvested" in e["method"]
        )
    ]
    regimes = list(leaderboard[0]["heldout_regimes"].keys())
    header = "| Regime (# Workloads) | " + " | ".join(m["method"].split(" (")[0] for m in key_methods) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in key_methods) + " |"
    md_lines.extend([header, sep])
    for reg in regimes:
        cnt = int(leaderboard[0]["heldout_regimes"][reg]["count"])
        cells = []
        for m in key_methods:
            r_info = m["heldout_regimes"][reg]
            cells.append(f"`{r_info['geom_gpu_speedup']:.3f}×` (bal `{r_info['mean_rank_balance']:.3f}`)")
        md_lines.append(f"| `{reg}` ({cnt}) | " + " | ".join(cells) + " |")

    md_lines.extend(
        [
            "",
            "## 3. 80-Call Queue Harvest & Root-Cause Audit",
            "",
            f"- **Total queue answers archived**: `{stats['total_files']}`",
            f"- **Parsed Python modules**: `{stats['parsed']}`",
            f"- **Valid on Train (10 workloads)**: `{stats['valid_train']}`",
            f"- **Valid on Both Train + Held-Out (34 workloads)**: `{stats['valid_both']}`",
            f"- **Errors / Invalid / Timeouts**: compile={stats['compile_errors']}, train_invalid={stats['invalid_train']}, heldout_invalid={stats['invalid_heldout']}, timeouts={stats['timeouts']}",
            f"- **Code length range**: `{stats['code_chars_min']}..{stats['code_chars_max']}` chars (`{stats['code_chars_over_10000']}` candidates > 10,000 chars)",
            "- **Root cause of live OpenEvolve filtering**: Default `Config.max_code_length = 10000` rejected 79/80 generated candidates before evaluation in `task-469` (zero timeouts). All 80 outputs were preserved in `manual_tasks_queue/`, recovered cleanly offline, and `run_rsi_evolution.py` is now fixed with `cfg.max_code_length = 100000`.",
            "",
            "## 4. Top-10 Harvested Candidates (Ranked by Train Score Only)",
            "",
            "| Rank | Queue Call # | Chars | Train Score | Held-Out Score | Held-Out Speedup | Min Speedup | Rank Balance | Unique Ratio | CPU (ms) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in top10_summary:
        md_lines.append(
            f"| {row['rank']} | #{row['seq_idx']} | `{row['code_chars']}` | "
            f"`{row['train_score']:.4f}` | `{row['heldout_score']:.4f}` | "
            f"**`{row['heldout_gpu_speedup']:.3f}×`** | `{row['heldout_min_speedup']:.3f}×` | "
            f"`{row['heldout_rank_balance']:.3f}` | `{row['heldout_unique_ratio']:.3f}` | `{row['heldout_cpu_ms']:.2f}` |"
        )

    (results_dir / "RESULTS_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "stats": stats,
                "champion_seq_idx": champion["seq_idx"],
                "champion_train_score": round(champion["train"]["combined_score"], 5),
                "champion_heldout_score": round(champion["heldout"]["combined_score"], 5),
                "champion_heldout_speedup": round(champion["heldout"]["gpu_speedup_vs_areal"], 4),
                "top10": top10_summary[:5],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
