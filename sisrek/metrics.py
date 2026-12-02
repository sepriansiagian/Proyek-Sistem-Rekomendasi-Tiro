"""Metrik evaluasi: Recall, NDCG, HitRate, MRR, Coverage, ARP, LT share, Gini, bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sisrek.config import CUTOFFS, K
from sisrek.data import Protocol


# ------------------------------------------------------------------ per-pair ---

def recall_at_k(rec: np.ndarray, target: set[int], k: int) -> float:
    return len(set(rec[:k]) & target) / len(target) if target else 0.0


def ndcg_at_k(rec: np.ndarray, target: set[int], k: int) -> float:
    dcg = sum(1.0 / np.log2(r + 2) for r, item in enumerate(rec[:k]) if item in target)
    ideal = sum(1.0 / np.log2(r + 2) for r in range(min(k, len(target))))
    return float(dcg / ideal) if ideal else 0.0


def hit_rate_at_k(rec: np.ndarray, target: set[int], k: int) -> float:
    return float(bool(set(rec[:k]) & target))


def mrr_at_k(rec: np.ndarray, target: set[int], k: int) -> float:
    for r, item in enumerate(rec[:k], 1):
        if item in target:
            return 1.0 / r
    return 0.0


def map_at_k(rec: np.ndarray, target: set[int], k: int) -> float:
    if not target:
        return 0.0
    hits, s = 0, 0.0
    for r, item in enumerate(rec[:k], 1):
        if item in target:
            hits += 1
            s += hits / r
    return s / min(k, len(target))


# ------------------------------------------------------------------ catalog ---

def gini(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n, total = len(x), x.sum()
    if n == 0 or total == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * total))


# ------------------------------------------------------------------ main eval ---

def evaluate(recs: list[np.ndarray], protocol: Protocol,
             k: int = K) -> tuple[dict, pd.DataFrame]:
    """Kembalikan (summary_metrics, per_user_DataFrame)."""
    cutoffs = sorted({k, *CUTOFFS})
    per_user = []
    for u, rec in enumerate(recs):
        target = protocol.targets[u]
        row: dict = {"user_id": protocol.user_ids[u]}
        for c in cutoffs:
            row[f"recall@{c}"]    = recall_at_k(rec, target, c)
            row[f"ndcg@{c}"]      = ndcg_at_k(rec, target, c)
            row[f"hit_rate@{c}"]  = hit_rate_at_k(rec, target, c)
            row[f"mrr@{c}"]       = mrr_at_k(rec, target, c)
            row[f"map@{c}"]       = map_at_k(rec, target, c)
        per_user.append(row)

    detail = pd.DataFrame(per_user)
    summary: dict = {}

    for c in cutoffs:
        flat = np.concatenate([r[:c] for r in recs])
        exposure = np.bincount(flat, minlength=len(protocol.item_ids))
        pop_flat = protocol.popularity[flat]
        summary.update({
            f"recall@{c}":    float(detail[f"recall@{c}"].mean()),
            f"ndcg@{c}":      float(detail[f"ndcg@{c}"].mean()),
            f"hit_rate@{c}":  float(detail[f"hit_rate@{c}"].mean()),
            f"mrr@{c}":       float(detail[f"mrr@{c}"].mean()),
            f"map@{c}":       float(detail[f"map@{c}"].mean()),
            f"catalog_coverage@{c}":           float((exposure > 0).mean()),
            f"catalog_items_recommended@{c}":  int((exposure > 0).sum()),
            f"arp@{c}":    float(pop_flat.mean()),          # Average Recommended Popularity
            f"lt_share@{c}": float(protocol.tail[flat].mean()),  # Long-tail share
            f"head_share@{c}": float(protocol.head[flat].mean()),
            f"exposure_gini@{c}": gini(exposure),
        })
        # Long-tail recall
        lt_hits = sum(len(set(r[:c]) & {i for i in protocol.targets[u] if protocol.tail[i]})
                      for u, r in enumerate(recs))
        lt_targets = sum(sum(protocol.tail[i] for i in protocol.targets[u])
                         for u in range(len(recs)))
        summary[f"lt_recall@{c}"] = float(lt_hits / lt_targets) if lt_targets else 0.0
        summary[f"lt_hits@{c}"] = int(lt_hits)

    summary["users_evaluated"] = len(recs)
    summary["users_with_k_recs"] = int(sum(len(r) >= k for r in recs))
    summary["users_with_seen_recommended"] = int(
        sum(bool(set(r[:k].tolist()) & protocol.seen[u]) for u, r in enumerate(recs))
    )
    assert summary["users_with_seen_recommended"] == 0, "item training bocor ke rekomendasi"
    assert summary["users_with_k_recs"] == len(recs), "ada user dengan < k rekomendasi"
    return summary, detail


# ------------------------------------------------------------------ bootstrap ---

def paired_bootstrap(a: np.ndarray, b: np.ndarray,
                     metric: str = "ndcg@10",
                     n_boot: int = 10_000, seed: int = 42) -> dict:
    """Paired bootstrap CI untuk perbedaan metrik dua model (a - b)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = a - b
    obs = float(diffs.mean())
    boot = np.array([rng.choice(diffs, n, replace=True).mean() for _ in range(n_boot)])
    p_value = float((boot <= 0).mean()) if obs >= 0 else float((boot >= 0).mean())
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"metric": metric, "observed_diff": obs,
            "ci_95_lo": ci_lo, "ci_95_hi": ci_hi, "p_value": p_value}
