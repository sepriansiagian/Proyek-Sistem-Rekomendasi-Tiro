"""W13: accuracy vs long-tail trade-off curve over the full W12 grid (RQ2, validation only).

    python make_w13_tradeoff.py

Answers the W10 to-do "report the whole alpha x beta trade-off curve, not only the selected
point" (reports/w10/analisis_awal.md). Reads experiments/w12_final/grid_results.csv
(212 configurations); trains nothing and does not touch test.

Output:
    experiments/w13_tradeoff/pareto_exposure.csv     Pareto front: NDCG@10 vs long-tail exposure@10
    experiments/w13_tradeoff/pareto_lt_recall.csv    Pareto front: NDCG@10 vs long-tail recall@10
    experiments/w13_tradeoff/summary.json            Key numbers quoted in the report
    reports/w13/tradeoff_ndcg_longtail.svg           Figure for the final report
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
GRID = ROOT / "experiments" / "w12_final" / "grid_results.csv"
SELECTION = ROOT / "experiments" / "w12_final" / "selection.json"
OUT = ROOT / "experiments" / "w13_tradeoff"
FIGURE = ROOT / "reports" / "w13" / "tradeoff_ndcg_longtail.svg"

NDCG, EXPOSURE, LT_RECALL = "ndcg@10", "long_tail_exposure@10", "long_tail_recall@10"
# Categorical slots 1-3 of the reference palette, in fixed order; each group also has its own shape.
GROUPS = [("E4", "MF rerank (E4)", "#257de0", "circle"),
          ("E5", "Hybrid (E5)", "#f47230", "square"),
          ("base", "Baseline (E1-E3)", "#00b894", "diamond")]
INK, INK_2, GRID_LINE, SURFACE = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#ffffff"


# --------------------------------------------------------------- analysis ---

def pareto_front(df: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Configurations not dominated on (x, y), both maximised. Sorted by x ascending.

    A point is dominated if another point is >= on both and > on at least one.
    """
    ordered = df.sort_values([x, y], ascending=[False, False])
    keep, best_y = [], float("-inf")
    for idx, row in ordered.iterrows():
        if row[y] > best_y:
            keep.append(idx)
            best_y = row[y]
    return df.loc[keep].sort_values(x).reset_index(drop=True)


def label(row) -> str:
    if row["experiment"] in ("E4", "E5"):
        return f"{row['experiment']} (g{row['gamma']:g}, a{row['alpha']:g}, b{row['beta']:g})"
    return str(row["name"])


def front_table(front: pd.DataFrame, x: str, best_ndcg: float) -> pd.DataFrame:
    cols = ["experiment", "name", "gamma", "alpha", "beta", NDCG, "recall@10", EXPOSURE, LT_RECALL,
            "long_tail_relevant_hits@10", "catalog_coverage@10"]
    out = front[[c for c in cols if c in front.columns]].copy()
    out["ndcg_vs_best"] = out[NDCG] / best_ndcg
    # NDCG given up per extra percentage point of x, relative to the previous point on the front.
    out[f"ndcg_cost_per_pp_{x.split('@')[0]}"] = (-out[NDCG].diff() / (out[x].diff() * 100)).round(8)
    return out


def summarise(grid: pd.DataFrame, selection: dict) -> dict:
    best = grid.loc[grid[NDCG].idxmax()]
    final = grid[grid["name"] == selection["final"]["name"]].iloc[0]
    floor = selection["ndcg_floor"]
    exp_front = pareto_front(grid, EXPOSURE, NDCG)
    rec_front = pareto_front(grid, LT_RECALL, NDCG)
    above = grid[grid[NDCG] >= floor]
    return {
        "configurations": int(len(grid)),
        "ndcg_floor": floor,
        "configs_passing_floor": int(len(above)),
        "best_ndcg": {"name": label(best), NDCG: float(best[NDCG]), EXPOSURE: float(best[EXPOSURE]),
                      LT_RECALL: float(best[LT_RECALL])},
        "final": {"name": label(final), NDCG: float(final[NDCG]), EXPOSURE: float(final[EXPOSURE]),
                  LT_RECALL: float(final[LT_RECALL]),
                  "on_exposure_front": bool((exp_front["name"] == final["name"]).any()),
                  "on_lt_recall_front": bool((rec_front["name"] == final["name"]).any())},
        "max_exposure_above_floor": {"name": label(above.loc[above[EXPOSURE].idxmax()]),
                                     EXPOSURE: float(above[EXPOSURE].max())},
        "max_lt_recall_above_floor": {"name": label(above.loc[above[LT_RECALL].idxmax()]),
                                      LT_RECALL: float(above[LT_RECALL].max())},
        "exposure_front_size": int(len(exp_front)),
        "lt_recall_front_size": int(len(rec_front)),
    }


# ----------------------------------------------------------------- figure ---

def marker(shape: str, x: float, y: float, r: float, fill: str, title: str, opacity: float) -> str:
    tip = f"<title>{escape(title)}</title>"
    ring = f'stroke="{SURFACE}" stroke-width="1" fill="{fill}" fill-opacity="{opacity}"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {ring}>{tip}</circle>'
    if shape == "square":
        return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" rx="1" {ring}>{tip}</rect>'
    pts = f"{x:.1f},{y - r - 1:.1f} {x + r + 1:.1f},{y:.1f} {x:.1f},{y + r + 1:.1f} {x - r - 1:.1f},{y:.1f}"
    return f'<polygon points="{pts}" {ring}>{tip}</polygon>'


def svg_figure(grid: pd.DataFrame, selection: dict, width: int = 860, height: int = 480) -> str:
    left, right, top, bottom = 70, 124, 64, 58
    pw, ph = width - left - right, height - top - bottom
    x_max = 0.8
    y_lo, y_hi = 0.004, 0.010
    sx = lambda v: left + v / x_max * pw
    sy = lambda v: top + (y_hi - v) / (y_hi - y_lo) * ph
    font = 'font-family="Segoe UI, Helvetica, Arial, sans-serif"'
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
             f'height="{height}" role="img" aria-labelledby="t d" {font}>',
             '<title id="t">Trade-off NDCG@10 vs long-tail exposure@10, 212 konfigurasi W12 (validation)</title>',
             '<desc id="d">Scatter semua konfigurasi grid W12 dengan Pareto front, batas NDCG 95% MF, '
             'dan model final yang dipilih.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             f'<text x="{left}" y="24" font-size="15" font-weight="600" fill="{INK}">'
             'Akurasi vs long-tail exposure (validation, 212 konfigurasi W12)</text>']
    # Legend, one row under the title.
    lx = left
    for _, name, color, shape in GROUPS:
        parts.append(marker(shape, lx + 5, 44, 4, color, name, 1))
        parts.append(f'<text x="{lx + 15}" y="48" font-size="12" fill="{INK_2}">{escape(name)}</text>')
        lx += 22 + 7 * len(name)
    parts.append(f'<line x1="{lx}" y1="44" x2="{lx + 18}" y2="44" stroke="{INK}" stroke-width="2"/>'
                 f'<text x="{lx + 24}" y="48" font-size="12" fill="{INK_2}">Pareto front</text>')
    # Recessive grid and axes.
    for i in range(0, 9):
        v = i / 10
        parts.append(f'<line x1="{sx(v):.1f}" y1="{top}" x2="{sx(v):.1f}" y2="{top + ph}" stroke="{GRID_LINE}"/>'
                     f'<text x="{sx(v):.1f}" y="{top + ph + 18}" font-size="11" fill="{INK_2}" '
                     f'text-anchor="middle">{int(v * 100)}%</text>')
    for i in range(0, 7):
        v = y_lo + i * 0.001
        parts.append(f'<line x1="{left}" y1="{sy(v):.1f}" x2="{left + pw}" y2="{sy(v):.1f}" stroke="{GRID_LINE}"/>'
                     f'<text x="{left - 8}" y="{sy(v) + 4:.1f}" font-size="11" fill="{INK_2}" '
                     f'text-anchor="end">{v:.3f}</text>')
    parts.append(f'<text x="{left + pw / 2}" y="{height - 14}" font-size="12" fill="{INK_2}" text-anchor="middle">'
                 'Long-tail exposure@10 (porsi slot rekomendasi untuk item long-tail)</text>'
                 f'<text transform="translate(18 {top + ph / 2}) rotate(-90)" font-size="12" fill="{INK_2}" '
                 'text-anchor="middle">NDCG@10</text>')
    # NDCG floor.
    floor = selection["ndcg_floor"]
    parts.append(f'<line x1="{left}" y1="{sy(floor):.1f}" x2="{left + pw}" y2="{sy(floor):.1f}" stroke="{INK_2}" '
                 f'stroke-width="1.5" stroke-dasharray="5 4"/>'
                 f'<text x="{left + pw + 8}" y="{sy(floor) + 4:.1f}" font-size="11" fill="{INK_2}">'
                 f'<tspan>Batas seleksi</tspan><tspan x="{left + pw + 8}" dy="14">95% NDCG MF</tspan>'
                 f'<tspan x="{left + pw + 8}" dy="14">= {floor:.5f}</tspan></text>')
    # Points: E4, E5, then baselines on top.
    groups = {"E4": grid[grid.experiment == "E4"], "E5": grid[grid.experiment == "E5"],
              "base": grid[grid.experiment.isin(["E1", "E2", "E3"])]}
    for key, name, color, shape in GROUPS:
        for _, row in groups[key].iterrows():
            tip = (f"{label(row)}: NDCG@10 {row[NDCG]:.5f}, LT exposure {row[EXPOSURE] * 100:.1f}%, "
                   f"LT recall {row[LT_RECALL] * 100:.2f}%")
            parts.append(marker(shape, sx(row[EXPOSURE]), sy(row[NDCG]), 4.5 if key == "base" else 4,
                                color, tip, 1 if key == "base" else 0.75))
    # Pareto front.
    front = pareto_front(grid, EXPOSURE, NDCG)
    path = " ".join(f"{'M' if i == 0 else 'L'}{sx(r[EXPOSURE]):.1f},{sy(r[NDCG]):.1f}" for i, r in front.iterrows())
    parts.append(f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>')
    # Selective direct labels: final model, best-NDCG config, and the baselines.
    final = grid[grid["name"] == selection["final"]["name"]].iloc[0]
    fx, fy = sx(final[EXPOSURE]), sy(final[NDCG])
    parts.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="8" fill="none" stroke="{INK}" stroke-width="2"/>'
                 f'<line x1="{fx + 6:.1f}" y1="{fy - 6:.1f}" x2="{fx + 18:.1f}" y2="{fy - 40:.1f}" stroke="{INK}"/>'
                 f'<text x="{fx + 20:.1f}" y="{fy - 56:.1f}" font-size="12" font-weight="600" fill="{INK}">'
                 f'<tspan>Model final</tspan><tspan x="{fx + 20:.1f}" dy="15">{escape(label(final))}</tspan></text>')
    best = grid.loc[grid[NDCG].idxmax()]
    parts.append(f'<text x="{sx(best[EXPOSURE]) - 4:.1f}" y="{sy(best[NDCG]) - 10:.1f}" font-size="11" '
                 f'fill="{INK}">NDCG tertinggi {escape(label(best))}</text>')
    offsets = {"popularity": (8, 14), "mf_f32": (8, -8), "tfidf_20000": (-8, 16)}
    for _, row in groups["base"].iterrows():
        if row["name"] in offsets:
            dx, dy = offsets[row["name"]]
            anchor = "end" if dx < 0 else "start"
            text = {"popularity": "Popularity", "mf_f32": "MF (32)", "tfidf_20000": "TF-IDF"}[row["name"]]
            parts.append(f'<text x="{sx(row[EXPOSURE]) + dx:.1f}" y="{sy(row[NDCG]) + dy:.1f}" font-size="11" '
                         f'fill="{INK}" text-anchor="{anchor}">{text}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ------------------------------------------------------------------- main ---

def main():
    grid = pd.read_csv(GRID)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    best_ndcg = float(grid[NDCG].max())
    OUT.mkdir(parents=True, exist_ok=True)
    front_table(pareto_front(grid, EXPOSURE, NDCG), EXPOSURE, best_ndcg).to_csv(OUT / "pareto_exposure.csv", index=False)
    front_table(pareto_front(grid, LT_RECALL, NDCG), LT_RECALL, best_ndcg).to_csv(OUT / "pareto_lt_recall.csv", index=False)
    summary = summarise(grid, selection)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    FIGURE.write_text(svg_figure(grid, selection), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
