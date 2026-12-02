"""Eksekusi experiment matrix, logging, dan aturan seleksi E1–E8."""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sisrek import config as C
from sisrek.data import Protocol, top_n
from sisrek import metrics as M
from sisrek import models as mdl
from sisrek import rerank as rr

ROOT = Path(__file__).resolve().parent.parent
PARAM_ABBREV = {
    "factors": "f", "max_features": "mf", "ngram_max": "ng",
    "alpha": "a", "beta": "b", "lam": "l", "l2_reg": "l2",
    "mf_factors": "f", "mf_max_features": "mf",
}
BATCH = 128


# ---------------------------------------------------------------- provenance ---

def git_info() -> dict:
    def _run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    status = _run("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": _run("rev-parse", "--short", "HEAD") or "unknown",
            "git_dirty": bool(status)}


def data_fingerprint() -> str:
    digest = hashlib.sha256()
    for p in (C.TRAIN_FILE, C.VALIDATION_FILE, C.CANDIDATE_FILE):
        digest.update(Path(p).read_bytes())
    return digest.hexdigest()[:12]


def run_id(exp: str, model: str, params: dict, seed: int) -> str:
    parts = [f"{PARAM_ABBREV.get(k, k)}{v}" for k, v in params.items()]
    return "_".join([exp, model, *parts, f"s{seed}"])


def expand(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


# -------------------------------------------------------- ranking helpers ---

def _rank_all(protocol: Protocol, score_fn, keys: list) -> dict:
    """score_fn(idx_array) → {key: 2-D score matrix}; return {key: list of top-k arrays}."""
    k = max(C.CUTOFFS)
    tie_rank = np.argsort(np.argsort(np.asarray(protocol.item_ids)))
    recs = {key: [] for key in keys}
    for start in range(0, len(protocol.user_ids), BATCH):
        idx = np.arange(start, min(start + BATCH, len(protocol.user_ids)))
        batch = score_fn(idx)
        for key in keys:
            mat = batch[key]
            for r, u in enumerate(idx):
                recs[key].append(top_n(mat[r] if mat.ndim == 2 else mat,
                                       protocol.seen[u], k, tie_rank))
    return recs


# ------------------------------------------------------ experiment dispatch ---

def run_experiment(exp: str, spec: dict, cfg: dict, data, selected: dict):
    """Jalankan satu eksperimen, kembalikan list (params, recs, extra)."""
    train, _, _, items, protocol = data
    seed = cfg["seed"]
    model = spec["model"]
    grid = expand(spec.get("grid", {}))

    if model == "popularity":
        pop = mdl.popularity_scores(protocol)
        return [({}, _rank_all(protocol, lambda idx: {None: pop}, [None])[None], {})]

    if model == "mf":
        out = []
        for params in grid:
            U, V = mdl.train_mf(train, protocol, params["factors"], seed,
                                spec["fixed"].get("max_iter", 7000))
            U_cap, V_cap = U, V
            out.append((params,
                        _rank_all(protocol, lambda idx, u=U_cap, v=V_cap: {None: u[idx] @ v.T}, [None])[None],
                        {}))
        return out

    if model == "tfidf":
        out = []
        for params in grid:
            fields = spec["fixed"].get("fields")
            X, vocab = mdl.tfidf_item_matrix(items, protocol.item_ids,
                                             params["max_features"], params["ngram_max"],
                                             spec["fixed"].get("min_df", 2), fields)
            prof = mdl.user_tfidf_profiles(train, protocol, X)
            X_cap, prof_cap = X, prof
            out.append((params,
                        _rank_all(protocol,
                                  lambda idx, p=prof_cap, x=X_cap: {None: (p[idx] @ x.T).toarray()},
                                  [None])[None],
                        {"vocabulary_size": vocab}))
        return out

    if model == "hybrid":
        sel_e2 = selected.get("E2", {})
        sel_e3 = selected.get("E3", {})
        mf_factors = sel_e2.get("params", {}).get("factors",
                                 cfg["experiments"]["E2"]["grid"]["factors"][0])
        mf_max_features = sel_e3.get("params", {}).get("max_features",
                                      cfg["experiments"]["E3"]["grid"]["max_features"][0])
        mf_ngram = sel_e3.get("params", {}).get("ngram_max", 1)
        mf_fields = cfg["experiments"]["E3"]["fixed"].get("fields")

        U, V = mdl.train_mf(train, protocol, mf_factors, seed,
                            cfg["experiments"]["E2"]["fixed"].get("max_iter", 7000))
        X, vocab = mdl.tfidf_item_matrix(items, protocol.item_ids,
                                         mf_max_features, mf_ngram,
                                         cfg["experiments"]["E3"]["fixed"].get("min_df", 2),
                                         mf_fields)
        prof = mdl.user_tfidf_profiles(train, protocol, X)
        mf_all = U @ V.T                                             # (n_eval, n_items)
        tf_all = (prof @ X.T).toarray().astype(np.float32)          # (n_eval, n_items)

        out = []
        for params in grid:
            a = params["alpha"]
            hyb = mdl.hybrid_scores(mf_all, tf_all, a)
            hyb_cap = hyb
            out.append((dict(mf_factors=mf_factors, mf_max_features=mf_max_features,
                             mf_ngram=mf_ngram, **params),
                        _rank_all(protocol, lambda idx, h=hyb_cap: {None: h[idx]}, [None])[None],
                        {"vocabulary_size": vocab}))
        return out

    if model == "hybrid_r1":
        base_scores, base_params = _load_hybrid_base(train, items, protocol, cfg, selected, seed)
        out = []
        for params in grid:
            adj = rr.r1_penalty(base_scores, protocol, params["lam"])
            adj_cap = adj
            out.append(({**base_params, **params},
                        _rank_all(protocol, lambda idx, s=adj_cap: {None: s[idx]}, [None])[None],
                        {}))
        return out

    if model == "hybrid_r2":
        base_scores, base_params = _load_hybrid_base(train, items, protocol, cfg, selected, seed)
        fields = cfg["experiments"]["E3"]["fixed"].get("fields")
        X, _ = mdl.tfidf_item_matrix(items, protocol.item_ids,
                                     base_params["mf_max_features"],
                                     base_params["mf_ngram"],
                                     cfg["experiments"]["E3"]["fixed"].get("min_df", 2),
                                     fields)
        pool_size = spec["fixed"].get("pool", C.POOL)
        out = []
        for params in grid:
            rec_list = rr.r2_xquad(base_scores, protocol, params["lam"], X, pool_size)
            out.append(({**base_params, **params}, rec_list, {}))
        return out

    if model == "rp3b":
        out = []
        for params in grid:
            scores = mdl.train_rp3b(train, protocol, params["alpha"], params["beta"],
                                    spec["fixed"].get("top_k_sim", 100))
            s_cap = scores
            out.append((params,
                        _rank_all(protocol, lambda idx, s=s_cap: {None: s[idx]}, [None])[None],
                        {}))
        return out

    raise ValueError(f"Model tidak dikenal: {model}")


def _load_hybrid_base(train, items, protocol, cfg, selected, seed):
    """Bangun skor hybrid menggunakan parameter E2/E3 terpilih."""
    sel_e2 = selected.get("E2", {})
    sel_e3 = selected.get("E3", {})
    sel_e4 = selected.get("E4", {})
    mf_factors = sel_e4.get("params", sel_e2.get("params", {})).get(
        "factors", cfg["experiments"]["E2"]["grid"]["factors"][0])
    mf_max_features = sel_e4.get("params", sel_e3.get("params", {})).get(
        "max_features", cfg["experiments"]["E3"]["grid"]["max_features"][0])
    mf_ngram = sel_e4.get("params", sel_e3.get("params", {})).get("ngram_max", 1)
    alpha = sel_e4.get("params", {}).get("alpha",
            cfg["experiments"]["E4"]["grid"]["alpha"][0])
    fields = cfg["experiments"]["E3"]["fixed"].get("fields")

    U, V = mdl.train_mf(train, protocol, mf_factors, seed,
                        cfg["experiments"]["E2"]["fixed"].get("max_iter", 7000))
    X, vocab = mdl.tfidf_item_matrix(items, protocol.item_ids, mf_max_features, mf_ngram,
                                     cfg["experiments"]["E3"]["fixed"].get("min_df", 2),
                                     fields)
    prof = mdl.user_tfidf_profiles(train, protocol, X)
    mf_all = U @ V.T
    tf_all = (prof @ X.T).toarray().astype(np.float32)
    base_scores = mdl.hybrid_scores(mf_all, tf_all, alpha).astype(np.float32)
    base_params = {"mf_factors": mf_factors, "mf_max_features": mf_max_features,
                   "mf_ngram": mf_ngram, "alpha": alpha}
    return base_scores, base_params


# ----------------------------------------------------------------- logging ---

def log_run(exp: str, spec: dict, cfg: dict, params: dict, recs,
            extra: dict, protocol: Protocol, provenance: dict,
            started: str, duration: float):
    summary, detail = M.evaluate(recs, protocol)
    rid = run_id(exp, spec["model"], params, cfg["seed"])
    run_dir = C.EXP_DIR / "runs" / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    run_cfg = {"run_id": rid, "experiment": exp, "model": spec["model"],
               "params": params, "fixed": spec.get("fixed", {}), "seed": cfg["seed"],
               "split": "validation", "config_version": cfg["version"],
               **provenance, **extra, "started_at": started}
    (run_dir / "config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    detail.to_csv(run_dir / "per_user.csv.gz", index=False)

    row = {"run_id": rid, "experiment": exp, "model": spec["model"],
           "params": json.dumps(params), "seed": cfg["seed"], "split": "validation",
           "config_version": cfg["version"], **provenance,
           "started_at": started, "duration_s": round(duration, 1), **summary}
    C.EXP_DIR.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(C.EXP_LOG, mode="a",
                               header=not C.EXP_LOG.exists(), index=False)
    print(f"[{rid}] recall@10={summary['recall@10']:.5f} "
          f"ndcg@10={summary['ndcg@10']:.5f} "
          f"coverage={summary['catalog_coverage@10']:.4f} "
          f"lt_share={summary['lt_share@10']:.4f}", flush=True)
    return rid, summary


# --------------------------------------------------------------- selection ---

def latest_runs(exp: str) -> pd.DataFrame:
    if not C.EXP_LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(C.EXP_LOG)
    log = log[log.experiment == exp]
    return log.drop_duplicates("run_id", keep="last")


def select_best(exp: str, cfg: dict, current_selection: dict) -> dict | None:
    runs = latest_runs(exp)
    if runs.empty:
        return None
    runs = runs.assign(params_dict=runs.params.map(json.loads))
    rule = cfg["selection_rules"].get(exp, "")

    if exp == "E1":
        best = runs.iloc[0]
    elif exp in ("E2", "E3", "E7"):
        col = {"E2": "f", "E3": "mf", "E7": "a"}[exp]
        runs = runs.assign(**{col: runs.params_dict.map(
            lambda p, e=exp: p.get({"E2": "factors", "E3": "max_features",
                                    "E7": "alpha"}[e]))})
        best = runs.sort_values(["ndcg@10", "recall@10", col],
                                ascending=[False, False, True]).iloc[0]
    elif exp == "E4":
        runs = runs.assign(a=runs.params_dict.map(lambda p: p.get("alpha", 0)))
        best = runs.sort_values(["ndcg@10", "recall@10", "a"],
                                ascending=[False, False, True]).iloc[0]
    elif exp in ("E5", "E6"):
        # E4 terpilih jadi base; E5/E6 cari trade-off terbaik
        e4 = current_selection.get("E4")
        floor = 0.95 * e4["metrics"]["ndcg@10"] if e4 else 0.0
        ok = runs[runs["ndcg@10"] >= floor]
        if ok.empty:
            ok = runs
        best = ok.sort_values(["lt_share@10", "catalog_coverage@10"],
                              ascending=[False, False]).iloc[0]
    elif exp == "E8":
        runs = runs.assign(l2=runs.params_dict.map(lambda p: p.get("l2_reg", 0)))
        best = runs.sort_values(["ndcg@10", "recall@10", "l2"],
                                ascending=[False, False, True]).iloc[0]
    else:
        best = runs.sort_values("ndcg@10", ascending=False).iloc[0]

    metric_cols = [c for c in runs.columns if "@" in c or c == "users_evaluated"]
    return {"run_id": best.run_id, "params": best.params_dict, "rule": rule,
            "git_commit": best.git_commit,
            "metrics": {c: best[c] for c in metric_cols if c in best}}
