"""Runner utama eksperimen E1–E8.

Contoh:
    python scripts/run_experiments.py --prototype E1 E2 E3 E4 E5 E6 E7 E8
    python scripts/run_experiments.py --experiments E1 E2 E3
    python scripts/run_experiments.py --select E1 E2 E3
    python scripts/run_experiments.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sisrek import runner as R
from sisrek.data import load_warm
from sisrek.config import SELECTION_FILE


def load_config(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_selection() -> dict:
    if SELECTION_FILE.exists():
        return json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/experiment_matrix.json")
    parser.add_argument("--experiments", nargs="+", default=[])
    parser.add_argument("--prototype", nargs="+", default=[],
                        help="Jalankan dengan grid kecil (1 titik per dimensi)")
    parser.add_argument("--select", nargs="+", default=[],
                        help="Terapkan aturan seleksi dan tulis selection.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Tampilkan run_id yang akan dijalankan")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)

    if args.dry_run:
        for exp, spec in cfg["experiments"].items():
            for params in R.expand(spec.get("grid", {})):
                print(R.run_id(exp, spec["model"], params, cfg["seed"]))
        return

    exps_to_run = args.experiments or args.prototype
    if exps_to_run:
        provenance = dict(R.git_info(), data_sha=R.data_fingerprint())
        if provenance["git_dirty"]:
            print("WARNING: ada perubahan uncommitted — commit sebelum run yang akan dilaporkan.",
                  flush=True)
        print("Memuat data...", flush=True)
        data = load_warm()
        selection = load_selection()

        for exp in exps_to_run:
            spec = cfg["experiments"][exp]

            # prototype: pakai hanya nilai pertama tiap grid dimension
            if args.prototype:
                proto_grid = {k: v[:1] for k, v in spec.get("grid", {}).items()}
                spec = {**spec, "grid": proto_grid}

            print(f"\n=== {exp}: {spec['purpose']} ===", flush=True)
            t0 = time.time()
            results = R.run_experiment(exp, spec, cfg, data, selection)
            dur_per = (time.time() - t0) / max(len(results), 1)
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")

            for params, recs, extra in results:
                R.log_run(exp, spec, cfg, params, recs, extra, data[4],
                          provenance, started, dur_per)

    if args.select:
        selection = load_selection()
        for exp in args.select:
            result = R.select_best(exp, cfg, selection)
            if result:
                selection[exp] = result
                print(f"[{exp}] selected: {result['run_id']} "
                      f"ndcg@10={result['metrics'].get('ndcg@10', '?'):.5f}", flush=True)
            else:
                print(f"[{exp}] tidak ada run di log.", flush=True)
        SELECTION_FILE.parent.mkdir(exist_ok=True)
        SELECTION_FILE.write_text(json.dumps(selection, indent=2, default=str),
                                  encoding="utf-8")
        print(f"Disimpan ke {SELECTION_FILE}", flush=True)


if __name__ == "__main__":
    main()
