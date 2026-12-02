"""Leakage checklist — harus 12/12 PASS sebelum eksperimen penuh dimulai.

    python scripts/02_check_protocol.py

Exit codes:
    0  — semua check PASS
    1  — satu atau lebih check FAIL
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sisrek.data import load_warm
from sisrek.config import ALLOWED_ITEM_FIELDS, FORBIDDEN_ITEM_FIELDS


def run_checks(train, valid, item_ids, items, protocol) -> list[dict]:
    checks = []

    def chk(name, passed, detail=""):
        checks.append({"name": name, "passed": passed, "detail": detail})
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))

    candidate_set = set(item_ids)
    train_pairs = set(zip(train.user_id, train.item_id))
    valid_pairs = set(zip(valid.user_id, valid.item_id))

    chk("candidate_ids_unique",
        len(candidate_set) == len(item_ids),
        f"{len(item_ids)} kandidat")

    chk("candidates_subset_of_train_items",
        candidate_set <= set(train.item_id),
        f"{len(candidate_set - set(train.item_id))} kandidat tidak ada di train")

    chk("all_candidates_have_metadata",
        int(items.item_id.isin(candidate_set).sum()) == len(item_ids),
        f"{int(items.item_id.isin(candidate_set).sum())}/{len(item_ids)}")

    chk("temporal_order_respected",
        bool(train.timestamp.max() < valid.timestamp.min()),
        f"train_max={train.timestamp.max()}, valid_min={valid.timestamp.min()}")

    chk("no_train_valid_pair_overlap",
        len(train_pairs & valid_pairs) == 0,
        f"{len(train_pairs & valid_pairs)} overlap")

    chk("forbidden_fields_absent_from_allowed",
        not FORBIDDEN_ITEM_FIELDS & set(ALLOWED_ITEM_FIELDS),
        str(FORBIDDEN_ITEM_FIELDS & set(ALLOWED_ITEM_FIELDS)))

    chk("evaluable_users_positive",
        len(protocol.user_ids) > 0,
        f"{len(protocol.user_ids)} users")

    chk("all_evaluable_users_have_targets",
        all(len(t) > 0 for t in protocol.targets),
        f"{sum(len(t)==0 for t in protocol.targets)} users tanpa target")

    chk("all_evaluable_users_have_training_items",
        all(len(s) > 0 for s in protocol.seen),
        f"{sum(len(s)==0 for s in protocol.seen)} users tanpa training item")

    chk("candidate_items_all_in_warm",
        all(iid in candidate_set for iid in item_ids),
        "")

    chk("long_tail_items_exist",
        int(protocol.tail.sum()) > 0,
        f"{int(protocol.tail.sum())} long-tail items")

    chk("head_items_exist",
        int(protocol.head.sum()) > 0,
        f"{int(protocol.head.sum())} head items")

    return checks


def main():
    print("Memuat data...", flush=True)
    train, valid, item_ids, items, protocol = load_warm()
    print(f"\nLeakage checklist ({len(item_ids)} kandidat, "
          f"{len(protocol.user_ids)} evaluable users):\n")
    checks = run_checks(train, valid, item_ids, items, protocol)
    passed = sum(c["passed"] for c in checks)
    total = len(checks)
    failed = [c["name"] for c in checks if not c["passed"]]

    print(f"\nHasil: {passed}/{total} PASS")
    if failed:
        print(f"FAIL checks: {', '.join(failed)}")

    output = ROOT / "outputs" / "protocol" / "protocol_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "evaluable_users": len(protocol.user_ids),
        "candidate_items": len(item_ids),
        "long_tail_items": int(protocol.tail.sum()),
        "head_items": int(protocol.head.sum()),
        "checks": checks,
        "passed": passed,
        "total": total,
        "failed_checks": failed,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Laporan disimpan ke {output}", flush=True)

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
