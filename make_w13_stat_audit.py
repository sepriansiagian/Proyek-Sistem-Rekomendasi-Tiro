"""W13 statistics audit of the W12 results (validation only; test stays closed).

    python make_w13_stat_audit.py

1. Applies Holm-Bonferroni to the Wilcoxon p-values in experiments/w12_final/paired_stats.csv,
   both over all 14 comparisons and over the 7 NDCG@10 comparisons (the primary metric).
2. Tests the post-hoc question left open in reports/w12 (limitation 5): is the most accurate
   grid model, Hybrid (gamma=4, alpha=0, beta=0), better than Popularity and MF? The model is
   rebuilt from the frozen MF/TF-IDF settings; nothing is retuned and the freeze is unchanged.

Output: experiments/w13_stat_audit/{holm_w12.csv, posthoc_best_ndcg.csv, run_info.json}
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import cp3_models as M
import cp3_protocol as P
import run_w12_final as W
import run_w13_final as T

ROOT = Path(__file__).resolve().parent
W12 = ROOT / "experiments" / "w12_final"
OUT = ROOT / "experiments" / "w13_stat_audit"


def holm_table(stats: pd.DataFrame) -> pd.DataFrame:
    out = stats.copy()
    out["wilcoxon_p_holm_all"] = T.holm(out["wilcoxon_p"].tolist())
    ndcg = out["metric"] == "ndcg@10"
    out.loc[ndcg, "wilcoxon_p_holm_ndcg"] = T.holm(out.loc[ndcg, "wilcoxon_p"].tolist())
    out["significant_raw"] = out["wilcoxon_p"] < 0.05
    out["significant_holm_all"] = out["wilcoxon_p_holm_all"] < 0.05
    out["conclusion_changes"] = out["significant_raw"] != out["significant_holm_all"]
    return out


def best_accuracy_config(grid: pd.DataFrame) -> dict:
    """Same tie-break as W12 pick_accuracy: NDCG@10, then Recall@10, then smaller weight sum."""
    e5 = grid[grid["experiment"] == "E5"].copy()
    e5["weight_sum"] = e5["gamma"] + e5["alpha"] + e5["beta"]
    best = e5.sort_values(["ndcg@10", "recall@10", "weight_sum"], ascending=[False, False, True]).iloc[0]
    return {k: best[k] for k in ("name", "gamma", "alpha", "beta", "ndcg@10", "recall@10")}


def posthoc(frozen: dict, boot: dict, best: dict) -> tuple[pd.DataFrame, dict]:
    train, _, _, items, protocol = P.load_development_data()
    m = frozen["model"]
    mf = M.train_mf(train, protocol, m["mf"]["factors"], frozen["seed"], m["mf"]["max_iter"])
    tfidf = W.fit_tfidf(train, items, protocol, m["tfidf"]["max_features"])
    key = (int(best["gamma"]), int(best["alpha"]), int(best["beta"]))
    recs = W.rank_all(protocol, W.combined_batch_fn(protocol, mf, tfidf), [key])[key]
    summary = W.top10_summary(recs, protocol)
    if abs(summary["ndcg@10"] - best["ndcg@10"]) > T.REL_TOL * best["ndcg@10"]:
        raise SystemExit(f"Rebuilt {best['name']} NDCG@10 {summary['ndcg@10']} != grid {best['ndcg@10']}")
    mine = W.per_user_at_k(recs, protocol, [10])
    w12 = pd.read_csv(W12 / "per_user.csv.gz")
    rows = []
    for other in ("popularity", "mf", frozen["model"]["name"]):
        ref = w12[w12["model"] == other].set_index("user_id").reindex(mine["user_id"])
        for metric in ("ndcg@10", "recall@10"):
            rows.append({"model_a": best["name"], "model_b": other, "metric": metric,
                         **W.paired_stats(mine[metric].to_numpy(), ref[metric].to_numpy(), boot)})
    table = pd.DataFrame(rows)
    table["wilcoxon_p_holm"] = T.holm(table["wilcoxon_p"].tolist())
    return table, summary


def main():
    frozen = json.loads(T.FREEZE.read_text(encoding="utf-8"))
    problems = T.integrity_problems(frozen)
    if problems:
        raise SystemExit("Kode/data tidak sama dengan freeze W12:\n  " + "\n  ".join(problems))
    boot = json.loads(T.SEARCH_SPACE.read_text(encoding="utf-8"))["bootstrap"]
    OUT.mkdir(parents=True, exist_ok=True)

    holm = holm_table(pd.read_csv(W12 / "paired_stats.csv"))
    holm.to_csv(OUT / "holm_w12.csv", index=False)

    best = best_accuracy_config(pd.read_csv(W12 / "grid_results.csv"))
    table, summary = posthoc(frozen, boot, best)
    table.to_csv(OUT / "posthoc_best_ndcg.csv", index=False)

    info = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "split": "validation", "test_used": False, "bootstrap": boot,
            "posthoc_model": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
            "posthoc_model_top10": summary, "provenance": W.provenance()}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    cols = ["model_a", "model_b", "metric", "relative_diff", "ci_low", "ci_high", "wilcoxon_p"]
    print(holm[cols + ["wilcoxon_p_holm_all", "wilcoxon_p_holm_ndcg", "conclusion_changes"]].round(4).to_string())
    print(table[cols + ["wilcoxon_p_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
