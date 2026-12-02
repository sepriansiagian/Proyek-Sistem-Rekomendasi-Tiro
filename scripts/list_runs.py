"""Tampilkan semua run eksperimen yang tersimpan di experiments/runs/.

    python scripts/list_runs.py
    python scripts/list_runs.py --experiment E4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "experiments" / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", "-e", default=None,
                        help="Filter berdasarkan eksperimen, contoh: E4")
    args = parser.parse_args()

    if not RUNS_DIR.exists():
        print(f"Folder runs tidak ditemukan: {RUNS_DIR}")
        sys.exit(1)

    runs = sorted(RUNS_DIR.iterdir())
    if args.experiment:
        runs = [r for r in runs if r.name.startswith(args.experiment)]

    if not runs:
        print("Tidak ada run yang ditemukan.")
        sys.exit(0)

    print(f"\n{'Run ID':<45} {'NDCG@10':>8} {'Recall@10':>10} {'Seed':>6}")
    print("-" * 75)

    for run_dir in runs:
        if not run_dir.is_dir():
            continue
        metrics_file = run_dir / "metrics.json"
        config_file = run_dir / "config.json"

        ndcg = recall = seed = "-"
        if metrics_file.exists():
            try:
                m = json.loads(metrics_file.read_text(encoding="utf-8"))
                ndcg = f"{m.get('ndcg@10', m.get('ndcg_at_10', '-')):.4f}" \
                    if isinstance(m.get('ndcg@10', m.get('ndcg_at_10')), float) else "-"
                recall = f"{m.get('recall@10', m.get('recall_at_10', '-')):.4f}" \
                    if isinstance(m.get('recall@10', m.get('recall_at_10')), float) else "-"
            except (json.JSONDecodeError, KeyError):
                pass
        if config_file.exists():
            try:
                c = json.loads(config_file.read_text(encoding="utf-8"))
                seed = str(c.get("seed", "-"))
            except (json.JSONDecodeError, KeyError):
                pass

        print(f"{run_dir.name:<45} {ndcg:>8} {recall:>10} {seed:>6}")

    print(f"\nTotal: {len(runs)} run")


if __name__ == "__main__":
    main()
