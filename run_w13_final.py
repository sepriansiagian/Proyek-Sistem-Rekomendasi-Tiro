"""W13: one-time final evaluation of the frozen W12 model on the test split.

    python run_w13_final.py --rehearsal
        Dress rehearsal on validation. Test stays closed. Rebuilds every model from
        configs/final_config.json, fitted on train, and checks that the final model
        reproduces the frozen validation metrics. Output: experiments/w13_rehearsal/.

    python run_w13_final.py --reverify-code "alasan perubahan kode"
        Only after model code changed since the freeze: rebuilds the final model and, if all
        frozen validation metrics still match, records the new code hashes as accepted in
        configs/w13_code_reverification.json. final_config.json is never edited.

    python run_w13_final.py --open-test --test-file data/interactions_test.csv --fit-on train+validation
        The real W13 run. It can happen only once: experiments/w13_final/TEST_OPENED.json
        is written before the test file is read, and its presence blocks any later run.
        Output: experiments/w13_final/ and reports/w13/hasil_test.md.

Rules:
- No tuning. Every hyperparameter comes from configs/final_config.json.
- Before the test file is opened, the model code, the train/validation data, and the
  W12 search space must match the SHA-256 prefixes recorded at freeze time.
- --fit-on is a team decision and must be given explicitly for the test run:
    train              same fitted model as the W12 freeze;
    train+validation   same hyperparameters, refitted on all data before the test period.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import cp3_models as M
import cp3_protocol as P
import run_w12_final as W

ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / "configs" / "final_config.json"
SEARCH_SPACE = ROOT / "configs" / "w12_search_space.json"
OUT_TEST = ROOT / "experiments" / "w13_final"
OUT_REHEARSAL = ROOT / "experiments" / "w13_rehearsal"
REPORT = ROOT / "reports" / "w13" / "hasil_test.md"
REVERIFY = ROOT / "configs" / "w13_code_reverification.json"
MARKER = "TEST_OPENED.json"
FROZEN_CODE = ("run_w12_final.py", "cp3_protocol.py", "cp3_models.py")
FIT_CHOICES = ("train", "train+validation")
# Near-ties can swap under another BLAS build, so allow 0.1% relative difference (same as W12).
REL_TOL = 1e-3


# -------------------------------------------------------------- integrity ---

def file_sha(path: Path) -> str:
    """Full SHA-256 of a file's bytes (used for the test file, which has no frozen hash)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reverified_hashes(root: Path = ROOT) -> dict[str, set[str]]:
    """Code hashes accepted after a successful --reverify-code (all frozen metrics matched)."""
    path = root / REVERIFY.relative_to(ROOT)
    accepted = {name: set() for name in FROZEN_CODE}
    if path.is_file():
        for record in json.loads(path.read_text(encoding="utf-8"))["records"]:
            if record.get("all_match") is True:
                for name in FROZEN_CODE:
                    accepted[name].add(record["code_sha256_12"][name])
    return accepted


def integrity_problems(frozen: dict, root: Path = ROOT, check_code: bool = True) -> list[str]:
    """Differences between the working tree and the provenance recorded at freeze time.

    Model code may also match a hash recorded by --reverify-code. Data, items, and the
    search space must always match the freeze exactly.
    """
    prov = frozen["provenance"]
    problems = []
    accepted = reverified_hashes(root)
    for name in FROZEN_CODE if check_code else ():
        got, want = W.sha(root / name), prov["code_sha256_12"][name]
        if got != want and got not in accepted[name]:
            problems.append(f"{name}: sha {got} != frozen {want} and not re-verified "
                            "(run: python run_w13_final.py --reverify-code)")
    if W.data_fingerprint() != prov["data_sha256_12"]:
        problems.append(f"train/validation/candidates: sha {W.data_fingerprint()} != frozen {prov['data_sha256_12']}")
    if W.sha(P.DATA / P.PROTOCOL["item_file"]) != prov["items_sha256_12"]:
        problems.append("items.csv differs from the frozen version")
    if W.sha(root / "configs" / "w12_search_space.json") != prov["search_space_sha256_12"]:
        problems.append("configs/w12_search_space.json differs from the frozen version")
    return problems


def claim_test_run(out: Path, record: dict) -> Path:
    """Write the one-time marker before the test file is read. Refuses if it already exists."""
    marker = out / MARKER
    out.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as fh:  # "x" fails if the file exists
            json.dump(record, fh, indent=2)
    except FileExistsError:
        opened = json.loads(marker.read_text(encoding="utf-8"))
        raise SystemExit(f"Test was already opened at {opened.get('opened_at')} "
                         f"(commit {opened.get('git_commit')}). W13 allows only one test run; "
                         f"see {marker.relative_to(ROOT) if marker.is_relative_to(ROOT) else marker}.")
    return marker


# ------------------------------------------------------------- statistics ---

def holm(pvalues) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1). None stays None."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    out, running = [None] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        out[i] = running
    return out


# ------------------------------------------------------------------- data ---

def load_target(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"user_id": str, "item_id": str})
    missing = {"user_id", "item_id", "rating", "timestamp"} - set(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    return frame


def build_data(fit_on: str, target: pd.DataFrame):
    """Fit data, target, protocol, and a leakage report for the chosen fit set."""
    train, valid = P.load_split("train"), P.load_split("validation")
    fit = train if fit_on == "train" else pd.concat([train, valid], ignore_index=True)
    item_ids, items = P.load_candidates(), P.load_items()
    protocol = P.build_protocol(fit, target, item_ids)
    report = P.leakage_report(fit, target, item_ids, items, protocol)
    return fit, valid, items, protocol, report


def check_after_validation(valid: pd.DataFrame, target: pd.DataFrame) -> dict:
    """Extra test-only checks: the test period starts after validation and shares no pair with it."""
    overlap = len(set(zip(valid.user_id, valid.item_id)) & set(zip(target.user_id, target.item_id)))
    checks = {"validation_max_timestamp": int(valid.timestamp.max()),
              "test_min_timestamp": int(target.timestamp.min()),
              "test_after_validation": bool(valid.timestamp.max() < target.timestamp.min()),
              "validation_test_pair_overlap": int(overlap)}
    assert checks["test_after_validation"], "test must be strictly after validation"
    assert overlap == 0, "validation/test user-item pairs overlap"
    return checks


# ------------------------------------------------------------- evaluation ---

def evaluate_frozen(frozen: dict, fit, items, protocol) -> dict:
    """Top-50 lists for the final model and every comparison model, using frozen hyperparameters only."""
    m, cmp_ = frozen["model"], frozen["comparison_models"]
    seed = frozen["seed"]
    U, V = M.train_mf(fit, protocol, m["mf"]["factors"], seed, m["mf"]["max_iter"])
    tfidf = W.fit_tfidf(fit, items, protocol, m["tfidf"]["max_features"])
    assert cmp_["mf"]["factors"] == m["mf"]["factors"] == cmp_["rerank"]["mf_factors"]
    assert cmp_["tfidf"]["max_features"] == m["tfidf"]["max_features"]

    pop = M.popularity_scores(protocol)
    recs = {"popularity": W.rank_all(protocol, lambda idx: (lambda k: pop), ["x"])["x"]}

    def mf_batch(idx):
        scores = U[idx] @ V.T
        return lambda k: scores
    recs["mf"] = W.rank_all(protocol, mf_batch, ["x"])["x"]

    X, prof = tfidf

    def tf_batch(idx):
        scores = (prof[idx] @ X.T).toarray()
        return lambda k: scores
    recs["tfidf"] = W.rank_all(protocol, tf_batch, ["x"])["x"]

    rerank_key = (0, cmp_["rerank"]["alpha"], cmp_["rerank"]["beta"])
    final_key = (m["gamma"], m["alpha"], m["beta"])
    combined = W.rank_all(protocol, W.combined_batch_fn(protocol, (U, V), tfidf),
                          list(dict.fromkeys([rerank_key, final_key])))
    recs["rerank"] = combined[rerank_key]
    recs[m["name"]] = combined[final_key]
    return recs


def summarise(recs: dict, protocol, fit, frozen: dict, boot: dict, cutoffs) -> dict:
    per_user = {n: W.per_user_at_k(r, protocol, cutoffs) for n, r in recs.items()}
    main = []
    for n, df in per_user.items():
        extra = {k: v for k, v in W.top10_summary(recs[n], protocol).items() if k not in df.columns}
        main.append({"model": n, **df.drop(columns="user_id").mean().to_dict(), **extra})

    history = fit.groupby("user_id").size().reindex(protocol.user_ids).to_numpy()
    segments = []
    for name, lo, hi in W.SEGMENTS:
        mask = (history >= lo) & (history <= hi)
        segments.append({"segment": name, "users": int(mask.sum()),
                         **{n: float(df.loc[mask, "ndcg@10"].mean()) for n, df in per_user.items()}})

    final = frozen["model"]["name"]
    pairs = [(final, o) for o in ("popularity", "mf", "tfidf", "rerank") if o != final]
    pairs += [("rerank", "mf"), ("popularity", "mf")]
    stats = [{"model_a": a, "model_b": b, "metric": metric,
              **W.paired_stats(per_user[a][metric], per_user[b][metric], boot)}
             for a, b in dict.fromkeys(pairs) for metric in ("ndcg@10", "recall@10")]
    for row, adj in zip(stats, holm([s["wilcoxon_p"] for s in stats])):
        row["wilcoxon_p_holm"] = adj
    return {"per_user": per_user, "main": main, "segments": segments, "stats": stats}


def compare_to_freeze(main_rows, frozen: dict) -> list[dict]:
    """Final-model metrics vs the frozen validation metrics (only meaningful in rehearsal)."""
    got = next(r for r in main_rows if r["model"] == frozen["model"]["name"])
    rows = []
    for name, want in frozen["validation_metrics"].items():
        same = abs(got[name] - want) <= REL_TOL * abs(want) + 1e-12
        rows.append({"metric": name, "frozen": want, "rebuilt": got[name], "match": bool(same)})
    return rows


# ---------------------------------------------------------------- writing ---

def fmt(x, digits=5):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def markdown_summary(res: dict, meta: dict) -> str:
    split = "validation (rehearsal)" if meta["mode"] == "rehearsal" else "test"
    lines = [f"# W13 — Hasil evaluasi final ({split})", "",
             f"Dibuat otomatis oleh `run_w13_final.py` pada {meta['finished_at']}. "
             f"Model di-fit pada **{meta['fit_on']}**, dievaluasi pada **{split}**, "
             f"{meta['leakage']['evaluable_users']} evaluable users. Semua hyperparameter dari "
             "`configs/final_config.json` (freeze W12), tanpa tuning ulang.", "",
             "## Metrik utama (Top-10)", "",
             "| Model | Recall@10 | NDCG@10 | Coverage@10 | Long-tail exposure@10 | Long-tail recall@10 | Gini@10 |",
             "|---|---|---|---|---|---|---|"]
    for r in res["main"]:
        lines.append(f"| {r['model']} | {fmt(r['recall@10'])} | {fmt(r['ndcg@10'])} | {fmt(r['catalog_coverage@10'], 4)} "
                     f"| {fmt(r['long_tail_exposure@10'], 4)} | {fmt(r['long_tail_recall@10'])} "
                     f"| {fmt(r['exposure_gini@10'], 4)} |")
    lines += ["", "## Uji berpasangan per user", "",
              f"Bootstrap {meta['bootstrap']['resamples']} resample (CI {int(meta['bootstrap']['confidence'] * 100)}%), "
              "uji Wilcoxon dua sisi, dan p terkoreksi Holm atas seluruh perbandingan di tabel ini.", "",
              "| A vs B | Metrik | Selisih relatif | CI 95% selisih | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for s in res["stats"]:
        lines.append(f"| {s['model_a']} vs {s['model_b']} | {s['metric']} | {s['relative_diff'] * 100:+.1f}% "
                     f"| [{fmt(s['ci_low'])}; {fmt(s['ci_high'])}] | {fmt(s['wilcoxon_p'], 4)} "
                     f"| {fmt(s['wilcoxon_p_holm'], 4)} |")
    lines += ["", "## NDCG@10 per segmen riwayat user", "",
              "| Segmen | Users | " + " | ".join(r["model"] for r in res["main"]) + " |",
              "|---|---|" + "---|" * len(res["main"])]
    for seg in res["segments"]:
        lines.append(f"| {seg['segment']} | {seg['users']} | "
                     + " | ".join(fmt(seg[r["model"]]) for r in res["main"]) + " |")
    if meta.get("freeze_check"):
        ok = all(r["match"] for r in meta["freeze_check"])
        lines += ["", "## Cek terhadap freeze W12", "",
                  f"Model final {'**cocok**' if ok else '**TIDAK cocok**'} dengan metrik validation di "
                  f"`configs/final_config.json` (toleransi relatif {REL_TOL}).", "",
                  "| Metrik | Freeze | Rebuild | Cocok |", "|---|---|---|---|"]
        for r in meta["freeze_check"]:
            lines.append(f"| {r['metric']} | {fmt(r['frozen'], 6)} | {fmt(r['rebuilt'], 6)} | {'ya' if r['match'] else 'TIDAK'} |")
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, res: dict, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res["main"]).to_csv(out / "main_results.csv", index=False)
    pd.DataFrame(res["segments"]).to_csv(out / "user_segments.csv", index=False)
    pd.DataFrame(res["stats"]).to_csv(out / "paired_stats.csv", index=False)
    pd.concat([df.assign(model=n) for n, df in res["per_user"].items()]).to_csv(out / "per_user.csv.gz", index=False)
    (out / "run_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(markdown_summary(res, meta), encoding="utf-8")


# ------------------------------------------------------------------- main ---

def run(mode: str, fit_on: str, test_file: Path | None = None) -> int:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    space = json.loads(SEARCH_SPACE.read_text(encoding="utf-8"))
    problems = integrity_problems(frozen)
    if problems:
        print("Kode/data tidak sama dengan freeze W12:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {"mode": mode, "fit_on": fit_on, "started_at": started, "frozen_version": frozen["version"],
            "final_model": frozen["model"]["name"], "bootstrap": space["bootstrap"],
            "provenance": W.provenance()}

    if mode == "rehearsal":
        out, target = OUT_REHEARSAL, P.load_split("validation")
    else:
        out = OUT_TEST
        test_file = Path(test_file)
        if not test_file.is_file():
            print(f"Test file tidak ditemukan: {test_file}", file=sys.stderr)
            return 2
        meta["test_file"] = {"path": str(test_file), "sha256": file_sha(test_file)}
        claim_test_run(out, {"opened_at": started, "git_commit": meta["provenance"]["git_commit"],
                             "git_dirty": meta["provenance"]["git_dirty"], "fit_on": fit_on, **meta["test_file"]})
        target = load_target(test_file)

    fit, valid, items, protocol, leakage = build_data(fit_on, target)
    meta["leakage"] = leakage
    if mode == "test":
        meta["test_checks"] = check_after_validation(valid, target)
    print(f"{mode}: fit={fit_on}, evaluable users={len(protocol.user_ids)}", flush=True)

    recs = evaluate_frozen(frozen, fit, items, protocol)
    res = summarise(recs, protocol, fit, frozen, space["bootstrap"], frozen["protocol"]["cutoffs"])
    if mode == "rehearsal":
        meta["freeze_check"] = compare_to_freeze(res["main"], frozen)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_outputs(out, res, meta)
    if mode == "test":
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(markdown_summary(res, meta), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))

    if mode == "rehearsal" and not all(r["match"] for r in meta["freeze_check"]):
        print("Rehearsal TIDAK mereproduksi freeze W12. Jangan buka test sebelum ini diperbaiki.", file=sys.stderr)
        return 1
    return 0


def reverify_code(reason: str) -> int:
    """Rebuild the frozen final model with the current code and, if every frozen validation
    metric still matches, record the current code hashes as accepted for W13.

    Never edits configs/final_config.json. Data, items, and search space must be unchanged.
    """
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    problems = integrity_problems(frozen, check_code=False)
    if problems:
        print("Data/search space berbeda dari freeze; tidak bisa diverifikasi ulang:\n  "
              + "\n  ".join(problems), file=sys.stderr)
        return 2
    m = frozen["model"]
    train, _, _, items, protocol = P.load_development_data()
    mf = M.train_mf(train, protocol, m["mf"]["factors"], frozen["seed"], m["mf"]["max_iter"])
    key = (m["gamma"], m["alpha"], m["beta"])
    fn = W.combined_batch_fn(protocol, mf, W.fit_tfidf(train, items, protocol, m["tfidf"]["max_features"]))
    got = W.top10_summary(W.rank_all(protocol, fn, [key])[key], protocol)
    check = compare_to_freeze([{"model": m["name"], **got}], frozen)
    for r in check:
        print(f"{'OK  ' if r['match'] else 'DIFF'} {r['metric']}: frozen={r['frozen']:.8f} rebuilt={r['rebuilt']:.8f}")
    prov = W.provenance()
    record = {"verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "reason": reason,
              "code_sha256_12": {name: W.sha(ROOT / name) for name in FROZEN_CODE},
              "frozen_code_sha256_12": frozen["provenance"]["code_sha256_12"],
              "all_match": all(r["match"] for r in check), "rel_tol": REL_TOL, "metrics": check,
              "python": prov["python"], "numpy": prov["numpy"], "scipy": prov["scipy"]}
    log = (json.loads(REVERIFY.read_text(encoding="utf-8")) if REVERIFY.is_file()
           else {"description": "Code hashes re-verified against the W12 freeze. A record is accepted by "
                                "run_w13_final.py only if all_match is true. final_config.json is unchanged.",
                 "records": []})
    log["records"].append(record)
    REVERIFY.write_text(json.dumps(log, indent=2), encoding="utf-8")
    if not record["all_match"]:
        print("Kode sekarang TIDAK mereproduksi freeze W12. Dicatat, tetapi tidak diterima.", file=sys.stderr)
        return 1
    print(f"Kode sekarang mereproduksi freeze W12; hash dicatat di {REVERIFY.relative_to(ROOT)}.")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearsal", action="store_true", help="dress rehearsal on validation (test stays closed)")
    mode.add_argument("--open-test", action="store_true", help="the one-time W13 test run")
    mode.add_argument("--reverify-code", metavar="REASON",
                      help="accept changed model code if it still reproduces the W12 freeze")
    parser.add_argument("--test-file", type=Path, help="test interactions CSV (user_id,item_id,rating,timestamp)")
    parser.add_argument("--fit-on", choices=FIT_CHOICES, help="data used to fit the frozen models")
    args = parser.parse_args(argv)
    if args.reverify_code is not None:
        if args.fit_on or args.test_file:
            parser.error("--reverify-code takes no --fit-on or --test-file")
    elif args.rehearsal:
        if args.fit_on not in (None, "train"):
            parser.error("--rehearsal always fits on train (validation is its target)")
        args.fit_on = "train"
    else:
        if not args.test_file:
            parser.error("--open-test needs --test-file")
        if not args.fit_on:
            parser.error("--open-test needs an explicit --fit-on (team decision: train or train+validation)")
    return args


if __name__ == "__main__":
    a = parse_args()
    if a.reverify_code is not None:
        sys.exit(reverify_code(a.reverify_code))
    sys.exit(run("rehearsal" if a.rehearsal else "test", a.fit_on, a.test_file))
