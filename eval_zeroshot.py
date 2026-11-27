"""Evaluate Zero-Shot Gemini Pro ablation candidates on Train (10) and Held-Out (24) workloads."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import build_heldout_workloads, build_train_workloads, compute_reference_baselines, evaluate_packer_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    codes = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
    train = build_train_workloads()
    heldout = build_heldout_workloads()
    train_refs = compute_reference_baselines(train)
    heldout_refs = compute_reference_baselines(heldout)

    records = []
    for idx, code in enumerate(codes):
        ns: dict = {}
        try:
            exec(compile(code, f"<zeroshot_{idx}>", "exec"), ns)
            fn = ns["pack_prefix_trees"]
            tr = evaluate_packer_suite(fn, train, train_refs)
            ho = evaluate_packer_suite(fn, heldout, heldout_refs)
        except Exception as exc:
            records.append({"shot": idx, "valid": False, "error": f"{type(exc).__name__}: {exc}", "code": code})
            continue
        records.append(
            {
                "shot": idx,
                "valid": bool(tr["valid"] and ho["valid"]),
                "train": {k: v for k, v in tr.items() if k != "per_workload"},
                "heldout": {k: v for k, v in ho.items() if k != "per_workload"},
                "code": code,
            }
        )

    valid_shots = [r for r in records if r.get("valid")]
    best = max(valid_shots, key=lambda r: r["train"]["combined_score"]) if valid_shots else None
    out_payload = {"shots": records, "best_by_train": best}
    Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps({"valid_shots": len(valid_shots), "best_heldout_score": best["heldout"]["combined_score"] if best else 0.0}))


if __name__ == "__main__":
    main()
