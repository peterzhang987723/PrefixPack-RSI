"""OpenEvolve evaluator file for PrefixPack-RSI (10 multi-turn RL & GRPO workloads)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openevolve.evaluation_result import EvaluationResult
from benchmark import build_train_workloads, compute_reference_baselines, evaluate_packer_suite

_TRAIN_WORKLOADS = build_train_workloads()
_TRAIN_REFS = compute_reference_baselines(_TRAIN_WORKLOADS)
_PROGRESS_LOG = Path(os.environ.get("PREFIX_PACK_PROGRESS_LOG", str(ROOT / "results" / "eval_progress.jsonl")))


def evaluate(program_path: str) -> EvaluationResult:
    try:
        spec = importlib.util.spec_from_file_location("candidate_packer", program_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {program_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "pack_prefix_trees"):
            raise AttributeError("Missing required function `pack_prefix_trees(sequences, max_tokens_per_tree, num_ranks)`")
        pack_fn = mod.pack_prefix_trees
    except Exception as exc:
        return EvaluationResult(
            metrics={
                "combined_score": 0.0,
                "gpu_speedup_vs_areal": 0.0,
                "unique_token_ratio": 1.0,
                "rank_balance": 0.0,
                "cpu_speed_score": 0.0,
            },
            artifacts={"evaluation_feedback": f"Import/load error: {type(exc).__name__}: {exc}"},
        )

    res = evaluate_packer_suite(pack_fn, _TRAIN_WORKLOADS, _TRAIN_REFS)
    if not res["valid"]:
        _append_progress(
            {
                "ts": time.time(),
                "valid": False,
                "combined_score": 0.0,
                "error": res.get("error", "invalid"),
            }
        )
        return EvaluationResult(
            metrics={
                "combined_score": 0.0,
                "gpu_speedup_vs_areal": 0.0,
                "unique_token_ratio": 1.0,
                "rank_balance": 0.0,
                "cpu_speed_score": 0.0,
            },
            artifacts={"evaluation_feedback": res.get("error", "Contract validation failed")},
        )

    worst_lines = []
    for w in res["worst_workloads"]:
        worst_lines.append(
            f"- {w['name']} ({w['regime']}): gpu_speedup={w['gpu_speedup_vs_areal']:.3f}x, "
            f"uniq_ratio={w['unique_token_ratio']:.3f}, balance={w['rank_balance']:.3f}, "
            f"trees={int(w['num_trees'])}, cpu={w['cpu_ms']:.2f}ms"
        )
    feedback = (
        f"combined_score={res['combined_score']:.4f} | "
        f"geom_gpu_speedup={res['gpu_speedup_vs_areal']:.3f}x (min={res['min_gpu_speedup_vs_areal']:.3f}x) | "
        f"mean_uniq_ratio={res['mean_unique_token_ratio']:.3f} | "
        f"mean_rank_balance={res['mean_rank_balance']:.3f} | "
        f"mean_cpu={res['mean_cpu_ms']:.2f}ms\n"
        f"Worst 3 workloads (target these for gains):\n" + "\n".join(worst_lines)
    )

    _append_progress(
        {
            "ts": time.time(),
            "valid": True,
            "combined_score": round(res["combined_score"], 6),
            "gpu_speedup_vs_areal": round(res["gpu_speedup_vs_areal"], 6),
            "min_gpu_speedup_vs_areal": round(res["min_gpu_speedup_vs_areal"], 6),
            "mean_unique_token_ratio": round(res["mean_unique_token_ratio"], 6),
            "mean_rank_balance": round(res["mean_rank_balance"], 6),
            "mean_cpu_ms": round(res["mean_cpu_ms"], 3),
        }
    )

    return EvaluationResult(
        metrics={
            "combined_score": float(res["combined_score"]),
            "gpu_speedup_vs_areal": float(res["gpu_speedup_vs_areal"]),
            "unique_token_ratio": float(res["mean_unique_token_ratio"]),
            "rank_balance": float(res["mean_rank_balance"]),
            "cpu_speed_score": float(res["cpu_speed_score"]),
        },
        artifacts={"evaluation_feedback": feedback},
    )


def _append_progress(entry: dict) -> None:
    try:
        _PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with _PROGRESS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass
