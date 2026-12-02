"""Validasi keberadaan dan format file data sebelum eksperimen dijalankan.

    python scripts/check_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sisrek.config import CANDIDATE_FILE, ITEM_FILE, TRAIN_FILE, VALIDATION_FILE

REQUIRED_FILES = {
    "interactions_train": TRAIN_FILE,
    "interactions_validation": VALIDATION_FILE,
    "candidate_items_warm": CANDIDATE_FILE,
    "items": ITEM_FILE,
}

REQUIRED_COLUMNS = {
    "interactions_train": {"user_id", "item_id", "rating", "timestamp"},
    "interactions_validation": {"user_id", "item_id", "rating", "timestamp"},
    "candidate_items_warm": {"item_id"},
    "items": {"item_id", "title"},
}


def main():
    import pandas as pd

    print("Memeriksa file data...\n")
    all_pass = True

    for name, path in REQUIRED_FILES.items():
        if not path.exists():
            print(f"  [FAIL] {name} — file tidak ditemukan: {path}")
            all_pass = False
            continue

        try:
            df = pd.read_csv(path, nrows=5)
            missing = REQUIRED_COLUMNS[name] - set(df.columns)
            if missing:
                print(f"  [FAIL] {name} — kolom tidak ada: {missing}")
                all_pass = False
            else:
                size_mb = path.stat().st_size / 1_048_576
                print(f"  [PASS] {name} ({size_mb:.1f} MB)")
        except Exception as exc:
            print(f"  [FAIL] {name} — error membaca file: {exc}")
            all_pass = False

    print(f"\nHasil: {'SEMUA OK' if all_pass else 'ADA FILE BERMASALAH'}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
