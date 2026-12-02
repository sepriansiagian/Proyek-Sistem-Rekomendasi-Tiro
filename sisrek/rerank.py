"""Reranker: R1 penalti popularitas, R2 personalised xQuAD."""
from __future__ import annotations

import numpy as np

from sisrek.data import Protocol


# -------------------------------------------------------------------- R1 ---

def r1_penalty(scores: np.ndarray, protocol: Protocol, lam: float) -> np.ndarray:
    """R1: score_r1(u,i) = score(u,i) − λ · log1p(popularity(i)) / log1p(max_pop).

    Mendorong item long-tail dengan mengurangi skor item populer.
    scores: shape (n_users, n_items) — skor dari model base.
    Kembalikan skor yang sudah disesuaikan (shape sama).
    """
    if lam == 0.0:
        return scores
    max_pop = max(int(protocol.popularity.max()), 1)
    pop_norm = np.log1p(protocol.popularity) / np.log1p(max_pop)   # (n_items,)
    return scores - lam * pop_norm[np.newaxis, :]


# -------------------------------------------------------------------- R2 ---

def r2_xquad(scores: np.ndarray, protocol: Protocol, lam: float,
             item_matrix=None, pool: int = 100) -> list[np.ndarray]:
    """R2: personalised xQuAD — greedy diversification dalam pool teratas.

    Algoritma (per user):
      1. Ambil pool item teratas dari skor base (eksklusi seen).
      2. Greedy: pilih item berikutnya yang memaksimalkan
         (1-λ) · rel(u,i) + λ · div(i, S)
         di mana div(i, S) = 1 − max_{j∈S} sim(i, j)
         dan sim = cosine dari item_matrix (TF-IDF vectors).
      3. Jika item_matrix None, gunakan popularity diversity:
         div(i, S) = tail[i]  (lebih suka item long-tail yang belum dipilih).

    scores : (n_users, n_items), lam ∈ [0, 1], pool = ukuran kandidat.
    Kembalikan list of np.ndarray (top-k per user, seen already excluded).
    """
    from sisrek.config import K
    n_users, n_items = scores.shape
    tie_rank = np.argsort(np.argsort(np.arange(n_items)))

    recs = []
    for u in range(n_users):
        seen = protocol.seen[u]
        s = scores[u].copy()
        if seen:
            s[list(seen)] = -np.inf

        # pool teratas
        m = min(n_items, pool)
        pool_idx = np.argpartition(-s, m - 1)[:m]
        pool_idx = pool_idx[s[pool_idx] > -np.inf]
        pool_scores = s[pool_idx]

        # normalisasi rel ke [0,1]
        mn, mx = pool_scores.min(), pool_scores.max()
        rel = (pool_scores - mn) / (mx - mn + 1e-9)

        # greedy xQuAD
        selected: list[int] = []
        selected_set: set[int] = set()

        if item_matrix is not None:
            # div = 1 - max cosine similarity dengan item yang sudah dipilih
            pool_vecs = np.asarray(item_matrix[pool_idx].todense(), dtype=np.float32)
            selected_vecs: list[np.ndarray] = []

        for _ in range(K):
            if len(pool_idx) == 0:
                break
            if lam == 0.0 or not selected:
                # pilih item dengan rel tertinggi
                best_local = int(np.argmax(rel))
            else:
                if item_matrix is not None:
                    if selected_vecs:
                        S_mat = np.vstack(selected_vecs)        # (|S|, dim)
                        sims = pool_vecs @ S_mat.T               # (pool, |S|)
                        max_sim = sims.max(axis=1)               # (pool,)
                    else:
                        max_sim = np.zeros(len(pool_idx))
                    div = 1.0 - max_sim
                else:
                    # diversity proxy: 1 jika long-tail, 0 jika head
                    div = protocol.tail[pool_idx].astype(np.float32)
                    # kurangi jika item sudah dipilih dari kategori sama (approx)
                    div = np.where(np.isin(pool_idx, list(selected_set)), 0.0, div)

                combined = (1 - lam) * rel + lam * div
                best_local = int(np.argmax(combined))

            best_global = int(pool_idx[best_local])
            selected.append(best_global)
            selected_set.add(best_global)

            if item_matrix is not None:
                selected_vecs.append(pool_vecs[best_local])

            # hapus dari pool
            mask = np.ones(len(pool_idx), dtype=bool)
            mask[best_local] = False
            pool_idx = pool_idx[mask]
            rel = rel[mask]
            if item_matrix is not None:
                pool_vecs = pool_vecs[mask]

        recs.append(np.array(selected, dtype=np.int64))

    return recs
