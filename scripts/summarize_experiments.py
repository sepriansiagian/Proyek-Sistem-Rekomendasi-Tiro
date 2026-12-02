"""Tampilkan ringkasan hasil eksperimen dari experiment_log.csv.

    python scripts/summarize_experiments.py
    python scripts/summarize_experiments.py --experiment E4
    python scripts/summarize_experiments.py --top 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sisrek.config import EXP_LOG


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", "-e", default=None,
                        help="Filter berdasarkan eksperimen, contoh: E4")
    parser.add_argument("--top", "-n", type=int, default=10,
                        help="Tampilkan N run teratas berdasarkan NDCG@10 (default: 10)")
    parser.add_argument("--sort-by", default="ndcg_at_10",
                        help="Kolom untuk sorting (default: ndcg_at_10)")
    args = parser.parse_args()

    if not EXP_LOG.exists():
        print(f"File log tidak ditemukan: {EXP_LOG}")
        sys.exit(1)

    import pandas as pd

    df = pd.read_csv(EXP_LOG)

    if args.experiment:
        df = df[df["run_id"].str.startswith(args.experiment)]
        if df.empty:
            print(f"Tidak ada run untuk eksperimen '{args.experiment}'.")
            sys.exit(1)

    sort_col = args.sort_by
    if sort_col not in df.columns:
        print(f"Kolom '{sort_col}' tidak ada. Kolom tersedia: {list(df.columns)}")
        sys.exit(1)

    df = df.sort_values(sort_col, ascending=False).head(args.top)

    display_cols = ["run_id", "ndcg_at_10", "recall_at_10", "coverage",
                    "lt_exposure", "git_commit", "git_dirty"]
    display_cols = [c for c in display_cols if c in df.columns]

    print(f"\nTop {len(df)} run" +
          (f" (eksperimen {args.experiment})" if args.experiment else "") +
          f" diurutkan berdasarkan {sort_col}:\n")
    print(df[display_cols].to_string(index=False))
    print()


if __name__ == "__main__":
    main()
