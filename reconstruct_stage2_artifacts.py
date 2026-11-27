"""Reconstruct exact Stage-2 Multi-Gen Champion (bff870e3), lineage, and evolution curve."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

OPENVOLVE_ROOT = Path("/Users/peter/Documents/智能引擎/rsi-research/openevolve")
if str(OPENVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENVOLVE_ROOT))

from openevolve.utils.code_utils import apply_diff_blocks, extract_diffs

ROOT = Path(__file__).resolve().parent
STAGE2_DIR = ROOT / "results" / "stage2_rsi"


def reconstruct_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    user_prompt = entry["prompt"]["user"]
    m = re.search(r"# Current Program\s*```python\s*\n(.*?)\n```", user_prompt, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not locate # Current Program in trace for {entry.get('child_id')}")
    parent_code = m.group(1)
    diffs = extract_diffs(entry["llm_response"])
    if not diffs:
        raise RuntimeError(f"No diffs extracted for {entry.get('child_id')}")
    child_code, applied = apply_diff_blocks(parent_code, diffs)
    if applied != len(diffs):
        raise RuntimeError(f"Diff mismatch for {entry.get('child_id')}: applied {applied}/{len(diffs)}")
    return {
        "child_id": entry.get("child_id"),
        "parent_id": entry.get("parent_id"),
        "iteration": entry.get("iteration"),
        "generation": entry.get("generation"),
        "island_id": entry.get("island_id"),
        "parent_metrics": entry.get("parent_metrics"),
        "child_metrics": entry.get("child_metrics"),
        "improvement_delta": entry.get("improvement_delta"),
        "iteration_time_sec": (entry.get("metadata") or {}).get("iteration_time"),
        "num_diffs": len(diffs),
        "applied_diffs": applied,
        "diffs": [
            {"search": s, "replace": r, "search_lines": len(s.splitlines()), "replace_lines": len(r.splitlines())}
            for s, r in diffs
        ],
        "changes_summary": (entry.get("metadata") or {}).get("changes"),
        "artifacts": entry.get("artifacts"),
        "parent_code": parent_code,
        "child_code": child_code,
    }


def main() -> None:
    trace_path = STAGE2_DIR / "evolution_trace_log.jsonl"
    progress_path = STAGE2_DIR / "eval_progress.jsonl"
    entries = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_child: Dict[str, Dict[str, Any]] = {e["child_id"]: e for e in entries if e.get("child_id")}

    # Strictly select highest train combined_score
    best_entry = max(entries, key=lambda e: (e.get("child_metrics") or {}).get("combined_score", 0.0))
    best_rec = reconstruct_entry(best_entry)
    child_code = best_rec["child_code"]
    if len(child_code) != 55487:
        raise RuntimeError(f"Unexpected reconstructed champion length {len(child_code)} != 55487")

    champ_path = STAGE2_DIR / "best_stage2_packer.py"
    champ_path.write_text(child_code, encoding="utf-8")

    # Walk parent chain back to initial Stage-2 seed
    chain: List[Dict[str, Any]] = []
    cur_entry = best_entry
    visited = set()
    while cur_entry is not None:
        cid = cur_entry.get("child_id")
        if cid in visited:
            break
        visited.add(cid)
        rec = reconstruct_entry(cur_entry)
        chain.append(
            {
                "child_id": rec["child_id"],
                "parent_id": rec["parent_id"],
                "iteration": rec["iteration"],
                "generation": rec["generation"],
                "island_id": rec["island_id"],
                "parent_metrics": rec["parent_metrics"],
                "child_metrics": rec["child_metrics"],
                "improvement_delta": rec["improvement_delta"],
                "iteration_time_sec": rec["iteration_time_sec"],
                "code_chars": len(rec["child_code"]),
                "parent_code_chars": len(rec["parent_code"]),
                "num_diffs": rec["num_diffs"],
                "diffs": rec["diffs"],
            }
        )
        pid = rec["parent_id"]
        cur_entry = by_child.get(pid)
    chain.reverse()

    # Read initial Gen-0 seed #65 metrics for root node context
    gen0_seed_path = ROOT / "results" / "stage2_seeds" / "seed_0.py"
    lineage_payload = {
        "champion_id": best_rec["child_id"],
        "champion_generation": best_rec["generation"],
        "champion_iteration": best_rec["iteration"],
        "champion_code_chars": len(child_code),
        "root_seed_file": str(gen0_seed_path),
        "root_seed_chars": len(gen0_seed_path.read_text(encoding="utf-8")) if gen0_seed_path.exists() else None,
        "steps_root_to_champion": chain,
        "total_trace_entries": len(entries),
        "max_generation_in_trace": max(e.get("generation", 0) for e in entries),
    }
    (STAGE2_DIR / "champion_lineage.json").write_text(
        json.dumps(lineage_payload, indent=2), encoding="utf-8"
    )

    # Build evolution_curve.csv from eval_progress.jsonl
    best_so_far = 0.0
    curve_rows = []
    for idx, line in enumerate(progress_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        sc = float(item.get("combined_score", 0.0))
        if sc > best_so_far:
            best_so_far = sc
        curve_rows.append(
            {
                "eval_idx": idx,
                "valid": item.get("valid"),
                "combined_score": sc,
                "best_so_far": best_so_far,
                "gpu_speedup_vs_areal": item.get("gpu_speedup_vs_areal", 0.0),
                "min_gpu_speedup_vs_areal": item.get("min_gpu_speedup_vs_areal", 0.0),
                "mean_rank_balance": item.get("mean_rank_balance", 0.0),
                "mean_unique_token_ratio": item.get("mean_unique_token_ratio", 1.0),
                "mean_cpu_ms": item.get("mean_cpu_ms", 0.0),
            }
        )

    curve_path = STAGE2_DIR / "evolution_curve.csv"
    with curve_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "eval_idx",
                "valid",
                "combined_score",
                "best_so_far",
                "gpu_speedup_vs_areal",
                "min_gpu_speedup_vs_areal",
                "mean_rank_balance",
                "mean_unique_token_ratio",
                "mean_cpu_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(curve_rows)

    print(
        json.dumps(
            {
                "champion_id": best_rec["child_id"],
                "champion_chars": len(child_code),
                "lineage_steps": [(s["iteration"], s["generation"], str(s["child_id"])[:8], round((s["child_metrics"] or {}).get("combined_score", 0), 5)) for s in chain],
                "curve_rows": len(curve_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
