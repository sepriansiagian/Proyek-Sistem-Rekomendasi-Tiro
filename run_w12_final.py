"""W12: final validation tuning, ablation, statistics, and model freeze.

    python run_w12_final.py                       # full tuning -> experiments/w12_final/, configs/final_config.json
    python run_w12_final.py --verify-freeze       # rebuild the frozen model only and compare its metrics

Reads configs/w12_search_space.json. Test data is never loaded (cp3_protocol.LOCKED_SPLITS).
W10/W11 logs are not overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

import cp3_models as M
import cp3_protocol as P
from run_experiments import data_fingerprint, git_info

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "w12_search_space.json"
OUT = ROOT / "experiments" / "w12_final"
FREEZE = ROOT / "configs" / "final_config.json"
DEPTH, BATCH, WORKERS = 50, 16, 8
SEGMENTS = [("low_1_5", 1, 5), ("medium_6_10", 6, 10), ("high_gt10", 11, 10**9)]


# ---------------------------------------------------------------- scoring ---

def zscore(scores, seen_rows):
    """Per-user z-score over unseen candidates (same definition as cp3_models.rerank_scores)."""
    out = np.empty(scores.shape, dtype=np.float64)
    for r, seen in enumerate(seen_rows):
        available = np.ones(scores.shape[1], dtype=bool)
        available[list(seen)] = False
        sigma = float(scores[r, available].std()) or 1.0
        out[r] = (scores[r] - float(scores[r, available].mean())) / sigma
    return out


def rank_all(protocol, batch_fn, keys, depth=DEPTH):
    """batch_fn(user_rows) -> function(key) -> scores. Scores are built one key at a time."""
    tie_rank = np.argsort(np.argsort(np.asarray(protocol.item_ids)))
    n = len(protocol.user_ids)
    recs = {key: np.empty((n, depth), dtype=np.int32) for key in keys}

    def work(start):
        idx = np.arange(start, min(start + BATCH, n))
        score = batch_fn(idx)
        for key in keys:
            mat = score(key)
            for r, u in enumerate(idx):
                recs[key][u] = P.top_k(mat[r] if mat.ndim == 2 else mat, protocol.seen[u], depth, tie_rank)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, range(0, n, BATCH)))
    return recs


def combined_batch_fn(protocol, mf, cbf):
    """Scores for keys (gamma, alpha, beta[, mf_weight]); gamma = 0 is exactly the E4 reranker.

    mf_weight is 1 in every tuned model; 0 is used only by the no-MF ablation.
    """
    (U, V), (X, profiles) = mf, cbf
    pn = np.log1p(protocol.popularity) / np.log1p(max(int(protocol.popularity.max()), 1))

    def batch(idx):
        seen = [protocol.seen[u] for u in idx]
        z_mf = zscore(U[idx] @ V.T, seen)
        z_cbf = zscore((profiles[idx] @ X.T).toarray(), seen)
        return lambda k: (k[3] if len(k) > 3 else 1) * z_mf + k[0] * z_cbf - k[1] * pn + k[2] * protocol.tail
    return batch


# ------------------------------------------------------------- evaluation ---

def per_user_at_k(recs, protocol, ks):
    """Recall, precision, NDCG, MRR, and MAP (AP / min(K, |T|)) per user at every cutoff."""
    rows = []
    for u, rec in enumerate(recs):
        target, rec = protocol.targets[u], rec.tolist()
        row = {"user_id": protocol.user_ids[u]}
        for k in ks:
            hits = [rank for rank, i in enumerate(rec[:k], 1) if i in target]
            row[f"recall@{k}"] = P.recall_at_k(rec, target, k)
            row[f"precision@{k}"] = len(hits) / k
            row[f"ndcg@{k}"] = P.ndcg_at_k(rec, target, k)
            row[f"map@{k}"] = sum((n + 1) / r for n, r in enumerate(hits)) / min(k, len(target))
            row[f"mrr@{k}"] = 1.0 / hits[0] if hits else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def top10_summary(recs, protocol):
    return P.evaluate([r[:10] for r in recs], protocol)[0]


def pick_accuracy(rows, simple_key):
    return max(rows, key=lambda r: (r["ndcg@10"], r["recall@10"], -r[simple_key]))


def pick_guardrail(rows, floor):
    ok = [r for r in rows if r["ndcg@10"] >= floor]
    best = max(ok, key=lambda r: (r["long_tail_exposure@10"], r["catalog_coverage@10"],
                                  -(r["gamma"] + r["alpha"] + r["beta"])))
    return best, len(ok)


def paired_stats(a, b, boot):
    """a - b per user: mean difference, paired bootstrap percentile CI, two-sided Wilcoxon test."""
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    rng = np.random.default_rng(boot["seed"])
    means, ratios = [], []
    for _ in range(boot["resamples"]):
        idx = rng.integers(0, len(d), len(d))
        means.append(d[idx].mean())
        ratios.append(a[idx].mean() / b[idx].mean())
    tails = [(1 - boot["confidence"]) / 2, (1 + boot["confidence"]) / 2]
    lo, hi = np.quantile(means, tails)
    ratio_lo, ratio_hi = np.quantile(ratios, tails)
    nonzero = int(np.count_nonzero(d))
    test = wilcoxon(d, zero_method="wilcox") if nonzero else None
    return {"mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_diff": float(d.mean()),
            "relative_diff": float(d.mean() / np.mean(b)), "ci_low": float(lo), "ci_high": float(hi),
            "ratio_ci_low": float(ratio_lo), "ratio_ci_high": float(ratio_hi),
            "share_ratio_ge_0.95": float(np.mean(np.array(ratios) >= 0.95)),
            "n_users": len(d), "n_nonzero": nonzero,
            "wilcoxon_W": float(test.statistic) if test else None,
            "wilcoxon_p": float(test.pvalue) if test else None}


# ------------------------------------------------------------- provenance ---

def sha(path):
    """SHA-256 prefix of a text file, independent of CRLF/LF checkout."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def provenance():
    return {**git_info(), "data_sha256_12": data_fingerprint(),
            "items_sha256_12": sha(P.DATA / P.PROTOCOL["item_file"]),
            "code_sha256_12": {f: sha(ROOT / f) for f in ("run_w12_final.py", "cp3_protocol.py", "cp3_models.py")},
            "search_space_sha256_12": sha(CONFIG),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__}


# ------------------------------------------------------------------- main ---

def fit_tfidf(train, items, protocol, max_features):
    X, _ = M.tfidf_item_matrix(items, protocol.item_ids, max_features, 1, 2)
    return X, M.user_content_profiles(train, protocol, X)


def grid(spec):
    return list(itertools.product(*spec["grid"].values()))


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    exps, seed, ks = cfg["experiments"], cfg["seed"], cfg["cutoffs"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    prov = provenance()  # recorded before the run, so it describes the code that actually ran
    train, valid, item_ids, items, protocol = P.load_development_data()
    P.leakage_report(train, valid, item_ids, items, protocol)
    rows, selected = [], {}

    def add(exp, name, recs, **params):
        row = {"experiment": exp, "name": name, **params, **top10_summary(recs, protocol)}
        rows.append(row)
        return row

    pop = M.popularity_scores(protocol)
    selected["popularity"] = rank_all(protocol, lambda idx: (lambda k: pop), ["x"])["x"]
    add("E1", "popularity", selected["popularity"])

    mf_rows, mf_models, mf_recs = [], {}, {}
    for (f,) in grid(exps["E2"]):
        U, V = mf_models[f] = M.train_mf(train, protocol, f, seed)

        def mf_batch(idx, U=U, V=V):
            scores = U[idx] @ V.T
            return lambda k: scores
        mf_recs[f] = rank_all(protocol, mf_batch, ["x"])["x"]
        mf_rows.append(add("E2", f"mf_f{f}", mf_recs[f], factors=f))
    best_mf = pick_accuracy(mf_rows, "factors")
    factors, floor = best_mf["factors"], 0.95 * best_mf["ndcg@10"]
    selected["mf"] = mf_recs[factors]
    print("E2 selected", factors, best_mf["ndcg@10"], "floor", floor, flush=True)

    tf_rows, tf_models, tf_recs = [], {}, {}
    for (m,) in grid(exps["E3"]):
        X, prof = tf_models[m] = fit_tfidf(train, items, protocol, m)

        def tf_batch(idx, X=X, prof=prof):
            scores = (prof[idx] @ X.T).toarray()
            return lambda k: scores
        tf_recs[m] = rank_all(protocol, tf_batch, ["x"])["x"]
        tf_rows.append(add("E3", f"tfidf_{m}", tf_recs[m], max_features=m, vocabulary_size=X.shape[1]))
    best_tf = pick_accuracy(tf_rows, "max_features")
    features = best_tf["max_features"]
    selected["tfidf"] = tf_recs[features]
    print("E3 selected", features, best_tf["ndcg@10"], flush=True)

    # E4 and E5 share one scorer; only the Top-50 lists are kept.
    e4 = [(0, a, b) for a, b in grid(exps["E4"])]
    e5 = grid(exps["E5"])
    batch_fn = combined_batch_fn(protocol, mf_models[factors], tf_models[features])
    all_recs = rank_all(protocol, batch_fn, e4 + e5)
    e4_rows = [add("E4", f"rerank_a{k[1]}_b{k[2]}", all_recs[k], gamma=k[0], alpha=k[1], beta=k[2]) for k in e4]
    e5_rows = [add("E5", f"hybrid_g{k[0]}_a{k[1]}_b{k[2]}", all_recs[k], gamma=k[0], alpha=k[1], beta=k[2])
               for k in e5]
    best_e4, n_e4 = pick_guardrail(e4_rows, floor)
    best_e5, n_e5 = pick_guardrail(e5_rows, floor)
    final, _ = pick_guardrail([best_e4, best_e5], floor)
    final_name = "rerank" if final is best_e4 else "hybrid"
    key_of = lambda r: (r["gamma"], r["alpha"], r["beta"])
    selected["rerank"] = all_recs[key_of(best_e4)]
    selected["hybrid"] = all_recs[key_of(best_e5)]
    g, a, b = key_of(final)
    print("E4", best_e4["name"], "E5", best_e5["name"], "final", final["name"], flush=True)

    # Component ablation of the final score.
    variants = {"full": (g, a, b, 1), "no_mf": (g, a, b, 0), "no_content": (0, a, b, 1),
                "no_penalty": (g, 0, b, 1), "no_bonus": (g, a, 0, 1), "mf_only": (0, 0, 0, 1)}
    ab_recs = rank_all(protocol, batch_fn, list(dict.fromkeys(variants.values())))
    ablation = [{"variant": n, "gamma": k[0], "alpha": k[1], "beta": k[2], "mf_weight": k[3],
                 **top10_summary(ab_recs[k], protocol)}
                for n, k in variants.items()]

    # The W10 reranker (32 factors, alpha=5, beta=12) is kept to audit the numbers in the W11 manuscript.
    w10_fn = combined_batch_fn(protocol, mf_models[32], tf_models[features])
    selected["rerank_w10"] = rank_all(protocol, w10_fn, [(0, 5, 12)])[(0, 5, 12)]
    selected["mf_w10"] = mf_recs[32]

    per_user = {n: per_user_at_k(r, protocol, ks) for n, r in selected.items()}
    main_table = []
    for n, df in per_user.items():
        extra = {m: v for m, v in top10_summary(selected[n], protocol).items() if m not in df.columns}
        main_table.append({"model": n, **df.drop(columns="user_id").mean().to_dict(), **extra})

    history = train.groupby("user_id").size().reindex(protocol.user_ids).to_numpy()
    segments = []
    for name, lo, hi in SEGMENTS:
        mask = (history >= lo) & (history <= hi)
        segments.append({"segment": name, "users": int(mask.sum()),
                         **{n: float(df.loc[mask, "ndcg@10"].mean()) for n, df in per_user.items()}})

    pairs = [(final_name, other) for other in ("popularity", "mf", "tfidf", "rerank", "hybrid") if other != final_name]
    pairs += [("rerank", "mf"), ("popularity", "mf"), ("rerank_w10", "mf_w10")]
    stats = [{"model_a": x, "model_b": y, "metric": metric,
              **paired_stats(per_user[x][metric], per_user[y][metric], cfg["bootstrap"])}
             for x, y in dict.fromkeys(pairs) for metric in ("ndcg@10", "recall@10")]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "grid_results.csv", index=False)
    pd.DataFrame(ablation).to_csv(OUT / "ablation.csv", index=False)
    pd.DataFrame(main_table).to_csv(OUT / "main_results.csv", index=False)
    pd.DataFrame(segments).to_csv(OUT / "user_segments.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "paired_stats.csv", index=False)
    pd.concat([df.assign(model=n) for n, df in per_user.items()]).to_csv(OUT / "per_user.csv.gz", index=False)
    selection = {"started_at": started, "ndcg_floor": floor, "E2": best_mf, "E3": best_tf, "E4": best_e4,
                 "E5": best_e5, "final": final,
                 "configs_passing_floor": {"E4": f"{n_e4}/{len(e4)}", "E5": f"{n_e5}/{len(e5)}"},
                 "provenance": prov}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    freeze = {
        "version": "w12-final-v1", "frozen_at": started,
        "status": "frozen on validation; test is locked and must be evaluated once, in W13, without retuning",
        "model": {"name": final_name,
                  "score": "z_u(MF) + gamma*z_u(TFIDF) - alpha*pop_norm + beta*1[long tail]",
                  "z_score": "per user over unseen candidates",
                  "pop_norm": "log(1+train_count)/log(1+max_train_count)",
                  "mf": {"algorithm": "truncated SVD (scipy svds) of explicit 1-5 training ratings",
                         "factors": factors, "tol": 1e-4, "max_iter": 7000},
                  "tfidf": {"fields": ["title", "content_text_basic"], "max_features": features, "ngram_max": 1,
                            "min_df": 2, "profile_weight": "max(rating-3, 0.25)"},
                  "gamma": g, "alpha": a, "beta": b},
        "comparison_models": {"popularity": "training interaction count", "mf": {"factors": factors},
                              "tfidf": {"max_features": features, "ngram_max": 1, "min_df": 2},
                              "rerank": {"mf_factors": factors, "alpha": best_e4["alpha"], "beta": best_e4["beta"]}},
        "seed": seed,
        "protocol": {**P.PROTOCOL, "evaluable_users": len(protocol.user_ids), "candidate_items": len(item_ids),
                     "popularity_definition": "all training interactions (any rating)",
                     "tie_break": "ascending item_id", "cutoffs": ks, "primary_metric": "ndcg@10",
                     "test_used": False},
        "search": {"method": "exhaustive grid search on validation", "space": "configs/w12_search_space.json",
                   "rule": cfg["selection_rules"]["E4"], "final_rule": cfg["selection_rules"]["final"],
                   "ndcg_floor": floor},
        "validation_metrics": {k: v for k, v in final.items() if "@" in k},
        "provenance": prov}
    FREEZE.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))


def verify_freeze():
    """Rebuild the frozen model from configs/final_config.json and compare its validation metrics."""
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if data_fingerprint() != frozen["provenance"]["data_sha256_12"]:
        raise SystemExit("Data fingerprint differs from the frozen configuration")
    m = frozen["model"]
    train, _, _, items, protocol = P.load_development_data()
    mf = M.train_mf(train, protocol, m["mf"]["factors"], frozen["seed"], m["mf"]["max_iter"])
    key = (m["gamma"], m["alpha"], m["beta"])
    fn = combined_batch_fn(protocol, mf, fit_tfidf(train, items, protocol, m["tfidf"]["max_features"]))
    got = top10_summary(rank_all(protocol, fn, [key])[key], protocol)
    ok = True
    for name, want in frozen["validation_metrics"].items():
        # Near-ties can swap under another BLAS build, so allow 0.1% relative difference.
        same = abs(got[name] - want) <= 1e-3 * abs(want) + 1e-12
        ok &= same
        print(f"{'OK  ' if same else 'DIFF'} {name}: frozen={want:.8f} rebuilt={got[name]:.8f}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-freeze", action="store_true")
    verify_freeze() if parser.parse_args().verify_freeze else main()
