"""Bandingkan performa model terbaik dari setiap eksperimen (E1–E4).

    python scripts/compare_models.py
    python scripts/compare_models.py --metric recall_at_10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sisrek.config import EXP_LOG

EXPERIMENTS = ["E1", "E2", "E3", "E4"]
DEFAULT_METRICS = ["ndcg_at_10", "recall_at_10", "lt_share_at_10", "catalog_coverage_at_10"]


def best_per_experiment(df, sort_col: str):
    rows = []
    for exp in EXPERIMENTS:
        subset = df[df["run_id"].str.startswith(exp)]
        if subset.empty:
            continue
        best = subset.sort_values(sort_col, ascending=False).iloc[0]
        rows.append(best)
    import pandas as pd
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", default="ndcg_at_10",
                        help="Metrik utama untuk memilih model terbaik (default: ndcg_at_10)")
    args = parser.parse_args()

    if not EXP_LOG.exists():
        print(f"File log tidak ditemukan: {EXP_LOG}")
        sys.exit(1)

    import pandas as pd

    df = pd.read_csv(EXP_LOG)

    if args.metric not in df.columns:
        print(f"Kolom '{args.metric}' tidak ada. Kolom tersedia: {list(df.columns)}")
        sys.exit(1)

    best = best_per_experiment(df, args.metric)
    if best.empty:
        print("Tidak ada data eksperimen.")
        sys.exit(1)

    display_cols = ["run_id"] + [c for c in DEFAULT_METRICS if c in best.columns]
    print(f"\nModel terbaik per eksperimen (dipilih berdasarkan {args.metric}):\n")
    print(best[display_cols].to_string(index=False))
    print()


if __name__ == "__main__":
    main()
