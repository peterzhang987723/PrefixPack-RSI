"""Generate publication-grade vector SVG figures directly from verified PrefixPack-RSI outputs."""

from __future__ import annotations

import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"

BG = "#0F172A"
PANEL_BG = "#1E293B"
GRID = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
SLATE = "#64748B"
VIOLET = "#A78BFA"


def _svg_header(w: int, h: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs><style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
        "</style></defs>",
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="38" fill="{TEXT}" font-size="20" font-weight="700">{escape(title)}</text>',
        f'<text x="32" y="60" fill="{MUTED}" font-size="13">{escape(subtitle)}</text>',
    ]


def _write_svg(path: Path, lines: List[str]) -> None:
    lines.append("</svg>")
    content = "\n".join(lines)
    path.write_text(content, encoding="utf-8")
    ET.parse(path)


def build_fig1_leaderboard_pareto(report: Dict) -> Path:
    w, h = 1240, 540
    lines = _svg_header(
        w,
        h,
        "PrefixPack-RSI: Held-Out GPU Speedup & Speed-Latency Pareto Frontier (24 Locked RL Workloads)",
        "Same-process 1-warmup + 3-repeat median CPU audit | Exact prefix-trie verification | Zero held-out leakage",
    )

    lb = report["leaderboard"]
    short_names = {
        "verl Official (karmarkar_karp)": "verl Official (Karmarkar-Karp)",
        "AReaL Official (_greedy_build_tries)": "AReaL Official (Greedy Trie)",
        "Human Baseline (Lex+FFD+LPT)": "Human (Lex+FFD+LPT)",
        "Human Baseline (Subtree+BestFit+LPT)": "Human (Subtree+BestFit+LPT)",
        "Zero-Shot Gemini Pro (Best of 3, Train-Selected)": "Zero-Shot Gemini Pro (Best/3)",
        "PrefixPack-RSI Round-1 (80-Call Gen-1 Harvest, #65)": "PrefixPack-RSI R1 (#65, Gen 1)",
        "PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)": "PrefixPack-RSI Stage-2 (bff870e3)",
    }
    colors = [ROSE, SLATE, "#60A5FA", VIOLET, AMBER, CYAN, EMERALD]

    # Left panel: horizontal bar chart
    px1, py1, pw1, ph1 = 32, 82, 620, 430
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Held-Out Geometric GPU Speedup vs AReaL (Higher = Faster)</text>')

    bar_left = px1 + 218
    bar_max_w = 248
    max_val = 2.05
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0]:
        tx = bar_left + (tick / max_val) * bar_max_w
        lines.append(f'<line x1="{tx:.1f}" y1="{py1 + 48}" x2="{tx:.1f}" y2="{py1 + ph1 - 38}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{py1 + ph1 - 18}" fill="{MUTED}" font-size="11" text-anchor="middle">{tick:.1f}x</text>')

    row_y0 = py1 + 66
    row_step = 46
    for idx, entry in enumerate(lb):
        spd_a = entry["heldout"]["gpu_speedup_vs_areal"]
        spd_v = entry["heldout"]["gpu_speedup_vs_verl"]
        cy = row_y0 + idx * row_step
        bw = (spd_a / max_val) * bar_max_w
        col = colors[idx]
        label = short_names.get(entry["method"], entry["method"])
        fw = "700" if idx == len(lb) - 1 else "500"
        lines.append(f'<text x="{bar_left - 10}" y="{cy + 18}" fill="{TEXT}" font-size="12" font-weight="{fw}" text-anchor="end">{escape(label)}</text>')
        lines.append(f'<rect x="{bar_left}" y="{cy + 3}" width="{bw:.1f}" height="22" fill="{col}" rx="4" opacity="0.92"/>')
        lines.append(
            f'<text x="{bar_left + bw + 8:.1f}" y="{cy + 18}" fill="{TEXT}" font-size="11.5" font-weight="{fw}">{spd_a:.4f}x (vs verl {spd_v:.2f}x)</text>'
        )

    # Right panel: Pareto scatter with clean non-overlapping leader-line callouts
    px2, py2, pw2, ph2 = 674, 82, 534, 430
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 28}" fill="{TEXT}" font-size="15" font-weight="600">GPU Speedup vs CPU Scheduler Latency Pareto</text>')

    gx, gy, gw, gh = px2 + 58, py2 + 54, pw2 - 84, ph2 - 108
    log_min, log_max = math.log10(0.6), math.log10(80.0)
    y_min, y_max = 0.75, 2.02

    def x_pos(cpu_ms: float) -> float:
        t = (math.log10(max(0.6, min(80.0, cpu_ms))) - log_min) / (log_max - log_min)
        return gx + t * gw

    def y_pos(spd: float) -> float:
        t = (spd - y_min) / (y_max - y_min)
        return gy + gh - t * gh

    x15 = x_pos(15.0)
    lines.append(f'<rect x="{gx}" y="{gy}" width="{x15 - gx:.1f}" height="{y_pos(1.75) - gy:.1f}" fill="{EMERALD}" opacity="0.08"/>')
    lines.append(f'<line x1="{x15:.1f}" y1="{gy}" x2="{x15:.1f}" y2="{gy + gh}" stroke="{EMERALD}" stroke-dasharray="4,4" opacity="0.6"/>')
    lines.append(f'<text x="{gx + 8}" y="{gy + 16}" fill="{EMERALD}" font-size="11" font-weight="600">Target Zone (&lt; 15ms CPU)</text>')

    for tick in [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
        tx = x_pos(tick)
        lines.append(f'<line x1="{tx:.1f}" y1="{gy}" x2="{tx:.1f}" y2="{gy + gh}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{gy + gh + 18}" fill="{MUTED}" font-size="11" text-anchor="middle">{int(tick)}ms</text>')
    for yt in [0.8, 1.0, 1.2, 1.4, 1.6, 1.8]:
        yy = y_pos(yt)
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{yt:.1f}x</text>')

    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{gy + gh + 38}" fill="{MUTED}" font-size="12" text-anchor="middle">Median CPU Packing Time (ms, log scale) - Left is Faster</text>')

    # Dedicated non-overlapping callout positions (lx, ly, anchor)
    callouts = {
        0: (x_pos(4.2), y_pos(0.88), "start", "verl (2.71ms, 0.89x)"),
        1: (x_pos(46.0), y_pos(1.12), "end", "AReaL (49.65ms, 1.00x)"),
        2: (x_pos(1.6), y_pos(1.50), "start", "Human Lex (0.90ms, 1.58x)"),
        3: (x_pos(8.5), y_pos(1.59), "start", "Human Subtree (3.76ms, 1.63x)"),
        4: (x_pos(16.5), y_pos(1.85), "start", "Zero-Shot Pro (6.03ms, 1.84x)"),
        5: (x_pos(16.5), y_pos(1.74), "start", "RSI R1 #65 (5.65ms, 1.84x)"),
        6: (x_pos(16.5), y_pos(1.96), "start", "Stage-2 bff870e3 (6.47ms, 1.85x)"),
    }
    for idx, entry in enumerate(lb):
        cx = x_pos(entry["heldout"]["mean_cpu_ms"])
        cy = y_pos(entry["heldout"]["gpu_speedup_vs_areal"])
        lx, ly, anchor, text_lbl = callouts[idx]
        rad = 7.5 if idx == len(lb) - 1 else 5.5
        lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx:.1f}" y2="{ly - 4:.1f}" stroke="{colors[idx]}" stroke-width="1.1" opacity="0.75"/>')
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{colors[idx]}" stroke="{BG}" stroke-width="1.5"/>')
        lines.append(
            f'<text x="{lx + (4 if anchor == "start" else -4):.1f}" y="{ly:.1f}" fill="{TEXT}" font-size="11" font-weight="{"700" if idx == 6 else "500"}" text-anchor="{anchor}">{escape(text_lbl)}</text>'
        )

    out_path = FIG_DIR / "fig1_leaderboard_pareto.svg"
    _write_svg(out_path, lines)
    return out_path


def build_fig2_regime_and_ood(report: Dict) -> Path:
    w, h = 1240, 580
    lines = _svg_header(
        w,
        h,
        "Per-Regime Breakdown & Out-of-Distribution Rank Scaling (R=4, R=8 -> Unseen R=16)",
        "Held-out 24 RL workloads across 5 rollout regimes | Trained strictly on R in {4, 8}; tested zero-shot on R=16",
    )

    by_method = {e["method"]: e for e in report["leaderboard"]}
    human = by_method["Human Baseline (Subtree+BestFit+LPT)"]
    zs = by_method["Zero-Shot Gemini Pro (Best of 3, Train-Selected)"]
    st2 = by_method["PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)"]

    # Left panel: 5 regimes grouped bars
    px1, py1, pw1, ph1 = 32, 82, 600, 470
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Held-Out Speedup by RL Workload Regime (vs AReaL 1.0x)</text>')

    for lx, col, name in [(px1 + 20, VIOLET, "Human Subtree"), (px1 + 150, AMBER, "Zero-Shot Pro"), (px1 + 285, EMERALD, "Stage-2 bff870e3")]:
        lines.append(f'<rect x="{lx}" y="{py1 + 42}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 17}" y="{py1 + 52}" fill="{TEXT}" font-size="11">{escape(name)}</text>')

    gx, gy, gw, gh = px1 + 50, py1 + 76, pw1 - 70, ph1 - 126
    y_min, y_max = 1.0, 2.28
    for yt in [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]:
        yy = gy + gh - ((yt - y_min) / (y_max - y_min)) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 6}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{yt:.2f}x</text>')

    reg_order = [
        ("interleaved_async_rollouts", "Async Interleaved"),
        ("tau2_multi_turn_branching", "Tau2 Branching"),
        ("grpo_group_rollout", "GRPO Groups"),
        ("tight_capacity_bin_trap", "Tight Bin Trap"),
        ("heavy_tail_swe_agent", "Heavy-Tail SWE"),
    ]
    group_w = gw / len(reg_order)
    bar_w = 22
    for g_idx, (r_key, r_label) in enumerate(reg_order):
        cx = gx + (g_idx + 0.5) * group_w
        vals = [
            (human["heldout_regimes"][r_key]["geom_speedup_vs_areal"], VIOLET),
            (zs["heldout_regimes"][r_key]["geom_speedup_vs_areal"], AMBER),
            (st2["heldout_regimes"][r_key]["geom_speedup_vs_areal"], EMERALD),
        ]
        for b_idx, (val, col) in enumerate(vals):
            bx = cx + (b_idx - 1.5) * (bar_w + 3) + 1.5
            by = gy + gh - ((val - y_min) / (y_max - y_min)) * gh
            bh = gy + gh - by
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            if b_idx == 2:
                lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" fill="{EMERALD}" font-size="10.5" font-weight="700" text-anchor="middle">{val:.2f}x</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy + gh + 20}" fill="{TEXT}" font-size="11" text-anchor="middle">{escape(r_label)}</text>')

    # Right panel: spacious stacked subcharts
    px2, py2, pw2, ph2 = 654, 82, 554, 470
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 28}" fill="{TEXT}" font-size="15" font-weight="600">OOD Rank Scaling: Speedup &amp; Rank Balance (R=4, 8 -&gt; 16)</text>')

    rx, rw = px2 + 56, pw2 - 84
    xs = [rx + 60, rx + rw * 0.5, rx + rw - 60]
    ranks = ["4", "8", "16"]
    r_labels = ["R=4 (6)", "R=8 (9)", "OOD R=16 (9)"]

    # Top sub-chart: Rank Balance
    ty, th = py2 + 72, 138
    lines.append(f'<text x="{rx}" y="{ty - 14}" fill="{MUTED}" font-size="12" font-weight="600">Mean DP Rank Balance (1.000 = Perfect)</text>')
    for bt in [0.80, 0.90, 1.00]:
        yy = ty + th - ((bt - 0.78) / (1.03 - 0.78)) * th
        lines.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{rx - 6}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{bt:.2f}</text>')

    for m_obj, col, lbl_off in [(human, VIOLET, 18), (zs, AMBER, 0), (st2, EMERALD, -10)]:
        pts = []
        for idx, rk in enumerate(ranks):
            val = m_obj["heldout_by_ranks"][rk]["mean_rank_balance"]
            yy = ty + th - ((val - 0.78) / (1.03 - 0.78)) * th
            pts.append((xs[idx], yy, val))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for idx, (x, y, val) in enumerate(pts):
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            if m_obj is human or m_obj is st2:
                lines.append(f'<text x="{x:.1f}" y="{y + lbl_off:.1f}" fill="{col}" font-size="10.5" font-weight="700" text-anchor="middle">{val:.4f}</text>')

    # Bottom sub-chart: Speedup vs AReaL (clear 56px gap below top sub-chart)
    by0, bh0 = py2 + 278, 138
    lines.append(f'<text x="{rx}" y="{by0 - 14}" fill="{MUTED}" font-size="12" font-weight="600">Geometric GPU Speedup vs AReaL (Higher = Better)</text>')
    for st in [1.4, 1.7, 2.0]:
        yy = by0 + bh0 - ((st - 1.38) / (2.18 - 1.38)) * bh0
        lines.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{rx - 6}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{st:.1f}x</text>')

    for m_obj, col, dy_off in [(human, VIOLET, 18), (zs, AMBER, 0), (st2, EMERALD, -10)]:
        pts = []
        for idx, rk in enumerate(ranks):
            val = m_obj["heldout_by_ranks"][rk]["geom_speedup_vs_areal"]
            yy = by0 + bh0 - ((val - 1.38) / (2.18 - 1.38)) * bh0
            pts.append((xs[idx], yy, val))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for idx, (x, y, val) in enumerate(pts):
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            if m_obj is st2 or (m_obj is human and idx >= 1):
                lines.append(f'<text x="{x:.1f}" y="{y + dy_off:.1f}" fill="{col}" font-size="10.5" font-weight="700" text-anchor="middle">{val:.4f}x</text>')

    for idx, rl in enumerate(r_labels):
        lines.append(f'<text x="{xs[idx]:.1f}" y="{by0 + bh0 + 26}" fill="{TEXT}" font-size="11.5" font-weight="600" text-anchor="middle">{escape(rl)}</text>')

    out_path = FIG_DIR / "fig2_regime_and_ood_scaling.svg"
    _write_svg(out_path, lines)
    return out_path


def _extract_code_len(ans_path: Path) -> int:
    raw = json.loads(ans_path.read_text(encoding="utf-8")).get("answer", "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        with_fn = [b.strip() for b in blocks if "def pack_prefix_trees" in b]
        return len(max(with_fn or [b.strip() for b in blocks], key=len))
    return len(raw.strip())


def build_fig3_cliff_and_evolution() -> Path:
    w, h = 1240, 540
    lines = _svg_header(
        w,
        h,
        "Systems Discovery: OpenEvolve max_code_length Cliff (79/80 Dropped) & Stage-2 Multi-Gen Trajectory",
        "Left: Raw queue archive code lengths vs default 10k cutoff | Right: Stage-2 Diff evolution progression (Train score)",
    )

    arch_dir = ROOT / "results" / "raw_queue_archive"
    lengths = [_extract_code_len(p) for p in sorted(arch_dir.glob("*.answer.json"))]

    # Left panel: Code length histogram with generous top band for callout
    px1, py1, pw1, ph1 = 32, 82, 570, 430
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Round-1 Code Length Distribution (80 Gemini Answers)</text>')

    gx, gy, gw, gh = px1 + 52, py1 + 78, pw1 - 78, ph1 - 134
    bins = [(5000, 10000), (10000, 15000), (15000, 20000), (20000, 25000), (25000, 30000), (30000, 35000), (35000, 45000)]
    counts = [sum(1 for ln in lengths if lo <= ln < hi or (hi == 45000 and ln >= lo)) for lo, hi in bins]
    max_c = max(counts) + 12  # generous headroom above bars for callout text
    bin_w = gw / len(bins)

    for yt in range(0, max_c + 1, 10):
        yy = gy + gh - (yt / max_c) * gh
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 6}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{yt}</text>')

    for idx, ((lo, hi), cnt) in enumerate(zip(bins, counts)):
        bx = gx + idx * bin_w + 8
        bw = bin_w - 16
        bh = (cnt / max_c) * gh
        by = gy + gh - bh
        col = EMERALD if idx == 0 else ROSE
        op = "0.95" if idx == 0 else "0.75"
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" opacity="{op}" rx="3"/>')
        lines.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 7:.1f}" fill="{TEXT}" font-size="11" font-weight="600" text-anchor="middle">{cnt}</text>')
        lbl = f"{lo // 1000}-{hi // 1000}k" if hi < 45000 else "35k+"
        lines.append(f'<text x="{bx + bw / 2:.1f}" y="{gy + gh + 18}" fill="{MUTED}" font-size="10.5" text-anchor="middle">{lbl}</text>')

    cutoff_x = gx + bin_w
    lines.append(f'<line x1="{cutoff_x:.1f}" y1="{gy - 12}" x2="{cutoff_x:.1f}" y2="{gy + gh}" stroke="{AMBER}" stroke-width="2" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{cutoff_x + 10:.1f}" y="{gy + 2}" fill="{AMBER}" font-size="12" font-weight="700">Default max_code_length = 10,000</text>')
    lines.append(f'<text x="{cutoff_x + 10:.1f}" y="{gy + 20}" fill="{ROSE}" font-size="11.5" font-weight="600">79 / 80 silently dropped until raised to 100k</text>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{gy + gh + 38}" fill="{MUTED}" font-size="12" text-anchor="middle">Generated Python Program Size (Characters)</text>')

    # Right panel: Stage-2 evolution curve with separated milestone callouts
    px2, py2, pw2, ph2 = 624, 82, 584, 430
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Stage-2 Diff Evolution Trajectory (Train Combined Score)</text>')

    curve_path = ROOT / "results" / "stage2_rsi" / "evolution_curve.csv"
    with curve_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    gx2, gy2, gw2, gh2 = px2 + 56, py2 + 64, pw2 - 80, ph2 - 120
    ymin2, ymax2 = 1.415, 1.515
    n_pts = len(rows)

    def cx2(idx1: int) -> float:
        return gx2 + ((idx1 - 1) / max(1, n_pts - 1)) * gw2

    def cy2(val: float) -> float:
        return gy2 + gh2 - ((val - ymin2) / (ymax2 - ymin2)) * gh2

    for yt in [1.42, 1.44, 1.46, 1.48, 1.50]:
        yy = cy2(yt)
        lines.append(f'<line x1="{gx2}" y1="{yy:.1f}" x2="{gx2 + gw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx2 - 6}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="11" text-anchor="end">{yt:.2f}</text>')

    zs_y = cy2(1.4787)
    lines.append(f'<line x1="{gx2}" y1="{zs_y:.1f}" x2="{gx2 + gw2}" y2="{zs_y:.1f}" stroke="{AMBER}" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{gx2 + gw2 - 6:.1f}" y="{zs_y + 15:.1f}" fill="{AMBER}" font-size="11" text-anchor="end">Zero-Shot Pro Train Baseline (1.4787)</text>')

    best_pts = []
    valid_pts = []
    for row in rows:
        idx1 = int(row["eval_idx"])
        best_pts.append(f"{cx2(idx1):.1f},{cy2(float(row['best_so_far'])):.1f}")
        if row["valid"] == "True":
            sc = float(row["combined_score"])
            if sc >= ymin2:
                valid_pts.append((cx2(idx1), cy2(sc), idx1, sc))

    lines.append(f'<polyline points="{" ".join(best_pts)}" fill="none" stroke="{EMERALD}" stroke-width="2.8"/>')
    for x, y, idx1, sc in valid_pts:
        is_peak = idx1 == 22
        col = EMERALD if is_peak else CYAN
        r = 5.5 if is_peak else 3.8
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}"/>')

    # Non-overlapping callouts separated vertically & horizontally with leader lines
    s_x, s_y = cx2(1), cy2(1.49865)
    lines.append(f'<line x1="{s_x:.1f}" y1="{s_y:.1f}" x2="{s_x + 18:.1f}" y2="{s_y + 22:.1f}" stroke="{TEXT}" stroke-width="1"/>')
    lines.append(f'<text x="{s_x + 22:.1f}" y="{s_y + 26:.1f}" fill="{TEXT}" font-size="11">R1 Seed #65 (1.4987)</text>')

    p_x, p_y = cx2(22), cy2(1.49937)
    lines.append(f'<line x1="{p_x:.1f}" y1="{p_y:.1f}" x2="{p_x:.1f}" y2="{p_y - 16:.1f}" stroke="{EMERALD}" stroke-width="1.2"/>')
    lines.append(f'<text x="{p_x:.1f}" y="{p_y - 20:.1f}" fill="{EMERALD}" font-size="11.5" font-weight="700" text-anchor="middle">Stage-2 bff870e3 (1.4994 | 1.600x)</text>')

    for xt in [1, 7, 14, 21, 27]:
        lines.append(f'<text x="{cx2(xt):.1f}" y="{gy2 + gh2 + 18}" fill="{MUTED}" font-size="11" text-anchor="middle">{xt}</text>')
    lines.append(f'<text x="{gx2 + gw2 / 2:.1f}" y="{gy2 + gh2 + 38}" fill="{MUTED}" font-size="12" text-anchor="middle">Stage-2 Evaluation Index (4 Seeds + Diff Children)</text>')

    out_path = FIG_DIR / "fig3_max_length_cliff_and_evolution.svg"
    _write_svg(out_path, lines)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / "results" / "FINAL_BENCHMARK_REPORT.json").read_text(encoding="utf-8"))
    f1 = build_fig1_leaderboard_pareto(report)
    f2 = build_fig2_regime_and_ood(report)
    f3 = build_fig3_cliff_and_evolution()
    print(json.dumps({"figures": [str(f1), str(f2), str(f3)]}, indent=2))


if __name__ == "__main__":
    main()
