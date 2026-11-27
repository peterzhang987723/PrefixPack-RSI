#!/usr/bin/env python3
"""Generate Figure 4: 5-Framework Zero-GPU Cross-Framework Benchmark SVG & verify 0 overlaps."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple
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
SLATE = "#94A3B8"
VIOLET = "#A78BFA"


def _estimate_text_bbox(el: ET.Element) -> Tuple[float, float, float, float]:
    x = float(el.attrib.get("x", "0"))
    y = float(el.attrib.get("y", "0"))
    fs = float(el.attrib.get("font-size", "12"))
    anchor = el.attrib.get("text-anchor", "start")
    content = "".join(el.itertext())
    w = max(fs * 0.6, len(content) * fs * 0.56)
    h = fs * 1.05
    if anchor == "middle":
        x0, x1 = x - w / 2.0, x + w / 2.0
    elif anchor == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w
    y0, y1 = y - fs * 0.85, y + fs * 0.20
    return (x0, y0, x1, y1)


def _assert_no_text_overlaps(svg_path: Path) -> int:
    tree = ET.parse(svg_path)
    root = tree.getroot()
    boxes: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for el in root.iter():
        if el.tag.endswith("text"):
            txt = "".join(el.itertext()).strip()
            if txt:
                boxes.append((txt, _estimate_text_bbox(el)))

    overlaps = []
    for i in range(len(boxes)):
        t1, (ax0, ay0, ax1, ay1) = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, (bx0, by0, bx1, by1) = boxes[j]
            ix = min(ax1, bx1) - max(ax0, bx0)
            iy = min(ay1, by1) - max(ay0, by0)
            if ix > 1.0 and iy > 1.0:
                overlaps.append((t1, t2, round(ix, 1), round(iy, 1)))
    if overlaps:
        raise AssertionError(f"Detected SVG text overlaps in {svg_path.name}: {overlaps}")
    return len(boxes)


def build_fig4(cross_report: Dict) -> Path:
    w, h = 1280, 580
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs><style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
        "</style></defs>",
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="38" fill="{TEXT}" font-size="20" font-weight="700">5-Framework Zero-GPU Benchmark: Serving KV Prefix Reuse vs RL Tree Packing</text>',
        f'<text x="32" y="60" fill="{MUTED}" font-size="13">24 locked held-out RL workloads (seed=999001, {cross_report["total_prompt_tokens"]:,} prompt tokens) | Parity verified against pinned vLLM &amp; SGLang</text>',
    ]

    # ------------------------------------------------------------------
    # Left panel: Track A Serving KV Hit Rate across {25%, 50%, 75%, 100%}
    # ------------------------------------------------------------------
    px1, py1, pw1, ph1 = 32, 82, 608, 468
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 26}" fill="{TEXT}" font-size="15" font-weight="600">Track A: Serving KV Prefix Hit Rate under Memory Pressure</text>')

    series_meta = [
        ("vLLM V1 BlockPool (B=16, FCFS)", "vLLM V1 (B=16, FCFS)", ROSE, "4,3"),
        ("SGLang RadixCache (P=16, FCFS)", "SGLang (P=16, FCFS)", AMBER, "6,3"),
        ("SGLang RadixCache (P=1, FCFS)", "SGLang (P=1, FCFS)", SLATE, ""),
        ("SGLang RadixCache (P=1, LPM)", "SGLang (P=1, LPM)", CYAN, ""),
        ("SGLang RadixCache (P=1, DFS-Weight)", "SGLang (P=1, DFS-Weight)", EMERALD, "7,4"),
    ]

    # Legend in dedicated band above chart (2 rows)
    for idx, (_key, short_lbl, col, _dash) in enumerate(series_meta):
        row = idx // 3
        col_idx = idx % 3
        lx = px1 + 18 + col_idx * 194
        ly = py1 + 46 + row * 20
        lines.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 16}" y2="{ly}" stroke="{col}" stroke-width="3"/>')
        lines.append(f'<circle cx="{lx + 8}" cy="{ly}" r="3.5" fill="{col}"/>')
        lines.append(f'<text x="{lx + 22}" y="{ly + 4}" fill="{TEXT}" font-size="10.8">{escape(short_lbl)}</text>')

    gx, gy, gw, gh = px1 + 52, py1 + 102, pw1 - 122, ph1 - 150
    bkeys = ["25pct", "50pct", "75pct", "100pct"]
    blabels = ["25% KV", "50% KV", "75% KV", "100% KV"]
    oracle_pct = float(cross_report["oracle_prefix_reuse_ceiling_pct"])

    all_hits = [
        float(cross_report["track_a_serving_kv_reuse"][k][b]["hit_rate_pct"])
        for k, *_ in series_meta
        for b in bkeys
    ]
    y_min = max(0.0, math.floor((min(all_hits) - 12.0) / 10.0) * 10.0)
    y_max = max(68.0, min(100.0, math.ceil((max(all_hits + [oracle_pct]) + 5.0) / 5.0) * 5.0))

    def xp1(idx_b: int) -> float:
        return gx + (idx_b / (len(bkeys) - 1)) * gw

    def yp1(val: float) -> float:
        return gy + gh - ((val - y_min) / (y_max - y_min)) * gh

    # Grid lines
    step_y = 5 if (y_max - y_min) <= 35 else 10
    yt = int(y_min)
    while yt <= int(y_max):
        yy = yp1(float(yt))
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{yt}%</text>')
        yt += step_y

    for i_b, blbl in enumerate(blabels):
        xx = xp1(i_b)
        lines.append(f'<line x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy + gh}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{xx:.1f}" y="{gy + gh + 18}" fill="{MUTED}" font-size="11" text-anchor="middle">{blbl}</text>')
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{gy + gh + 38}" fill="{MUTED}" font-size="11.5" text-anchor="middle">KV Cache Memory Budget (% of Exact Sequence-Trie Tokens)</text>')

    # Oracle ceiling line
    oy = yp1(oracle_pct)
    lines.append(f'<line x1="{gx}" y1="{oy:.1f}" x2="{gx + gw}" y2="{oy:.1f}" stroke="{VIOLET}" stroke-width="1.5" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{gx + gw - 4:.1f}" y="{oy - 6:.1f}" fill="{VIOLET}" font-size="10.5" font-weight="600" text-anchor="end">Trie Reuse Ceiling ({oracle_pct:.1f}%)</text>')

    # Plot lines + collect end callouts for greedy de-overlap
    end_labels: List[Tuple[float, str, str, float]] = []
    track_a = cross_report["track_a_serving_kv_reuse"]
    for key, short_lbl, col, dash in series_meta:
        pts = []
        for i_b, bk in enumerate(bkeys):
            val = float(track_a[key][bk]["hit_rate_pct"])
            px, py = xp1(i_b), yp1(val)
            pts.append(f"{px:.1f},{py:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        sw = "2.8" if "DFS" in key or "vLLM" in key else "2.2"
        lines.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr}/>')
        for i_b, bk in enumerate(bkeys):
            val = float(track_a[key][bk]["hit_rate_pct"])
            px, py = xp1(i_b), yp1(val)
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}" stroke="{BG}" stroke-width="1.2"/>')
        val_100 = float(track_a[key]["100pct"]["hit_rate_pct"])
        end_labels.append((yp1(val_100), f"{val_100:.1f}%", col, val_100))

    # Separate end-value labels vertically by at least 15px
    end_labels.sort(key=lambda t: t[0])
    placed_y: List[float] = []
    for raw_y, lbl, col, _val in end_labels:
        ly = raw_y
        for py_prev in placed_y:
            if abs(ly - py_prev) < 15.0:
                ly = py_prev + 15.0
        placed_y.append(ly)
        ex = xp1(len(bkeys) - 1)
        lines.append(f'<line x1="{ex + 5:.1f}" y1="{raw_y:.1f}" x2="{ex + 12:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="1" opacity="0.7"/>')
        lines.append(f'<text x="{ex + 15:.1f}" y="{ly + 4:.1f}" fill="{col}" font-size="10.5" font-weight="700">{lbl}</text>')

    # Highlight 25% KV callout cleanly for DFS-Weight vs vLLM
    dfs25 = float(track_a["SGLang RadixCache (P=1, DFS-Weight)"]["25pct"]["hit_rate_pct"])
    vllm25 = float(track_a["vLLM V1 BlockPool (B=16, FCFS)"]["25pct"]["hit_rate_pct"])
    lines.append(f'<text x="{xp1(0) + 8:.1f}" y="{yp1(dfs25) - 9:.1f}" fill="{EMERALD}" font-size="10.5" font-weight="700">DFS @25%: {dfs25:.1f}%</text>')
    lines.append(f'<text x="{xp1(0) + 8:.1f}" y="{yp1(vllm25) + 16:.1f}" fill="{ROSE}" font-size="10.5" font-weight="700">vLLM @25%: {vllm25:.1f}%</text>')

    # ------------------------------------------------------------------
    # Right panel: Track B RL Training Prefix Savings & Speedup vs verl
    # ------------------------------------------------------------------
    px2, py2, pw2, ph2 = 660, 82, 588, 468
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 26}" fill="{TEXT}" font-size="15" font-weight="600">Track B: RL Training Sequence Packing (24 Held-Out Workloads)</text>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 46}" fill="{MUTED}" font-size="11">Comparison on Prefix Token Savings (%) and GPU Speedup vs verl Karmarkar-Karp</text>')

    lb_map = {r["method"]: r for r in cross_report["track_b_rl_training_packing"]["leaderboard_heldout"]}
    chosen = [
        ("verl Official (karmarkar_karp)", "verl (Karmarkar-Karp)", ROSE),
        ("AReaL Official (_greedy_build_tries)", "AReaL (Greedy Trie)", SLATE),
        ("Human Baseline (Subtree+BestFit+LPT)", "Human (Subtree+BestFit)", VIOLET),
        ("PrefixPack-RSI Stage-2 (Multi-Gen Diff Champion, bff870e3)", "PrefixPack-RSI Stage-2", EMERALD),
    ]

    bar_x0 = px2 + 185
    bar_w_max = 265
    row_top = py2 + 78
    row_gap = 74

    for idx, (m_key, m_lbl, col) in enumerate(chosen):
        row = lb_map[m_key]
        spd = float(row["gpu_speedup_vs_verl"])
        sav = float(row["token_savings_pct"])
        bal = float(row["rank_balance"])
        cpu_ms = float(row["median_cpu_ms"])
        ry = row_top + idx * row_gap

        fw = "700" if idx == len(chosen) - 1 else "600"
        lines.append(f'<text x="{bar_x0 - 12}" y="{ry + 15}" fill="{TEXT}" font-size="11.5" font-weight="{fw}" text-anchor="end">{escape(m_lbl)}</text>')
        lines.append(f'<text x="{bar_x0 - 12}" y="{ry + 33}" fill="{MUTED}" font-size="10" text-anchor="end">bal {bal:.3f} | {cpu_ms:.1f}ms CPU</text>')

        # Top sub-bar: Speedup vs verl (max 2.3x)
        bw1 = (spd / 2.3) * bar_w_max
        lines.append(f'<rect x="{bar_x0}" y="{ry + 2}" width="{bw1:.1f}" height="15" fill="{col}" rx="3"/>')
        lines.append(f'<text x="{bar_x0 + bw1 + 8:.1f}" y="{ry + 14}" fill="{TEXT}" font-size="10.8" font-weight="{fw}">{spd:.2f}x GPU speedup</text>')

        # Bottom sub-bar: Prefix Token Savings % (max 65%)
        bw2 = (sav / 65.0) * bar_w_max
        lines.append(f'<rect x="{bar_x0}" y="{ry + 22}" width="{bw2:.1f}" height="15" fill="{CYAN}" opacity="0.82" rx="3"/>')
        lines.append(f'<text x="{bar_x0 + bw2 + 8:.1f}" y="{ry + 34}" fill="{CYAN}" font-size="10.5">{sav:.1f}% tokens saved</text>')

    # Track C Summary Box inside bottom of right panel
    box_y = py2 + 378
    lines.append(f'<rect x="{px2 + 18}" y="{box_y}" width="{pw2 - 36}" height="72" fill="{BG}" rx="8" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 32}" y="{box_y + 22}" fill="{EMERALD}" font-size="11.5" font-weight="700">Track C: Upstream Zero-GPU Invariant &amp; Bug Audit Scorecard (5 Repos)</text>')
    lines.append(f'<text x="{px2 + 32}" y="{box_y + 41}" fill="{TEXT}" font-size="10.8">vLLM V1 (8,000 steps) &amp; SGLang (12,000 steps): 0 invariant failures (honest negatives)</text>')
    lines.append(f'<text x="{px2 + 32}" y="{box_y + 59}" fill="{MUTED}" font-size="10.8">verl (PR #8885, #8886) | OpenEvolve (PR #625, #626) | AReaL (Issue #2014 + drop-in module)</text>')

    lines.append("</svg>")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_svg = FIG_DIR / "fig4_4framework_prefix_bench.svg"
    out_svg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_labels = _assert_no_text_overlaps(out_svg)
    print(f"Generated {out_svg.name} cleanly with {n_labels} non-overlapping text labels.")
    return out_svg


def main() -> None:
    cross_path = ROOT / "results" / "CROSS_FRAMEWORK_BENCHMARK_REPORT.json"
    cross_report = json.loads(cross_path.read_text(encoding="utf-8"))
    build_fig4(cross_report)


if __name__ == "__main__":
    main()
