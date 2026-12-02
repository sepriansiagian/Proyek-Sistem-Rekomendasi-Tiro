"""Model rekomendasi: Popularity, PureSVD MF, TF-IDF CBF, Hybrid, RP3β."""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import svds

from sisrek.config import SEED
from sisrek.data import Protocol

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")

# ---------------------------------------------------------------- Popularity ---

def popularity_scores(protocol: Protocol) -> np.ndarray:
    """Skor item = jumlah interaksi training (sama untuk semua user)."""
    return protocol.popularity.astype(np.float64)


# ---------------------------------------------------------------- PureSVD MF ---

def train_mf(train: pd.DataFrame, protocol: Protocol,
             factors: int, seed: int = SEED, max_iter: int = 7000):
    """Truncated SVD pada matriks rating eksplisit 1–5. Kembalikan (U, V)."""
    train_users = sorted(train.user_id.unique())
    u_idx = {u: i for i, u in enumerate(train_users)}
    i_idx = {iid: i for i, iid in enumerate(protocol.item_ids)}
    known = train[train.item_id.isin(i_idx)]
    mat = coo_matrix(
        (known.rating.to_numpy(dtype=np.float32),
         (known.user_id.map(u_idx).to_numpy(), known.item_id.map(i_idx).to_numpy())),
        shape=(len(train_users), len(protocol.item_ids)), dtype=np.float32,
    ).tocsr()
    u, s, vt = svds(mat, k=factors, which="LM", tol=1e-4, maxiter=max_iter,
                    random_state=seed)
    order = np.argsort(s)[::-1]
    user_factors = (u[:, order] * s[order]).astype(np.float32)
    rows = np.fromiter((u_idx[x] for x in protocol.user_ids), dtype=np.int64)
    return user_factors[rows], vt[order, :].T.astype(np.float32)


# ---------------------------------------------------------------- TF-IDF CBF ---

def _flatten(val) -> str:
    if not isinstance(val, str) or not val.strip():
        return ""
    if val.lstrip().startswith("["):
        try:
            parts = json.loads(val)
            return " ".join(str(p) for p in parts if p)
        except (json.JSONDecodeError, TypeError):
            pass
    return val


def _tokens(text: str, ngram_max: int) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    grams = list(words)
    for n in range(2, ngram_max + 1):
        grams += [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return grams


def tfidf_item_matrix(items: pd.DataFrame, item_ids: list[str],
                      max_features: int, ngram_max: int, min_df: int,
                      text_fields: list[str] | None = None):
    """TF-IDF sublinear + L2 norm. text_fields default: title + content_text_basic."""
    if text_fields is None:
        text_fields = ["title", "content_text_basic"]
    meta = items.drop_duplicates("item_id").set_index("item_id").reindex(item_ids)
    present = [f for f in text_fields if f in meta.columns]
    text = meta[present[0]].map(_flatten) if present else pd.Series([""] * len(item_ids))
    for f in present[1:]:
        text = text + " " + meta[f].map(_flatten)

    docs, dfs = [], Counter()
    for doc in text:
        counts = Counter(_tokens(str(doc), ngram_max))
        docs.append(counts)
        dfs.update(counts.keys())

    terms = sorted(((t, df) for t, df in dfs.items() if df >= min_df),
                   key=lambda x: (-x[1], x[0]))
    vocab = {t: j for j, (t, _) in enumerate(terms[:max_features])}
    idf = np.array([np.log((1 + len(docs)) / (1 + dfs[t])) + 1 for t in vocab],
                   dtype=np.float32)

    rows, cols, vals = [], [], []
    for i, counts in enumerate(docs):
        sel = [(vocab[t], np.log1p(c) * idf[vocab[t]])
               for t, c in counts.items() if t in vocab]
        norm = np.sqrt(sum(v * v for _, v in sel))
        if norm:
            for j, v in sel:
                rows.append(i); cols.append(j); vals.append(v / norm)

    matrix = csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(item_ids), len(vocab)), dtype=np.float32,
    )
    return matrix, len(vocab)


def user_tfidf_profiles(train: pd.DataFrame, protocol: Protocol,
                        item_matrix) -> csr_matrix:
    """Rating-weighted mean TF-IDF vector per evaluable user (weight = max(r-3, 0.25))."""
    u_idx = {u: i for i, u in enumerate(protocol.user_ids)}
    i_idx = {iid: j for j, iid in enumerate(protocol.item_ids)}
    known = train[train.user_id.isin(u_idx) & train.item_id.isin(i_idx)]
    weights = np.maximum(known.rating.to_numpy(dtype=np.float32) - 3.0, 0.25)
    ui = csr_matrix(
        (weights, (known.user_id.map(u_idx).to_numpy(),
                   known.item_id.map(i_idx).to_numpy())),
        shape=(len(u_idx), len(i_idx)), dtype=np.float32,
    )
    profiles = (ui @ item_matrix).tocsr()
    norms = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    return profiles.multiply((1.0 / norms)[:, None]).tocsr()


# ------------------------------------------------------------------ Hybrid ---

def hybrid_scores(mf_scores: np.ndarray, tfidf_scores: np.ndarray,
                  alpha: float) -> np.ndarray:
    """Hybrid = (1-α) × MF_norm + α × TF-IDF_norm  (min-max per user, baris)."""
    def _minmax(x: np.ndarray) -> np.ndarray:
        mn, mx = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
        rng = np.where(mx - mn == 0, 1.0, mx - mn)
        return (x - mn) / rng

    return (1 - alpha) * _minmax(mf_scores) + alpha * _minmax(tfidf_scores)


# ------------------------------------------------------------------- RP3β ---

def train_rp3b(train: pd.DataFrame, protocol: Protocol,
               alpha: float, beta: float, top_k_sim: int = 100):
    """RP3β: random-walk item-item model, sangat hemat RAM.

    B[i,j] = Σ_u P(i→u)^α × P(u→j)^β  (threshold + keep top_k_sim per item)
    Skor user = X_u @ B  (cosine-like, sparse)
    """
    i_idx = {iid: i for i, iid in enumerate(protocol.item_ids)}
    n_items = len(protocol.item_ids)

    # Hanya gunakan training user yang punya setidaknya 1 kandidat item
    known = train[train.item_id.isin(i_idx)].copy()
    all_users = sorted(known.user_id.unique())
    u_idx = {u: i for i, u in enumerate(all_users)}
    n_users = len(all_users)

    # Rating → biner (implicit)
    X = csr_matrix(
        (np.ones(len(known), dtype=np.float32),
         (known.user_id.map(u_idx).to_numpy(), known.item_id.map(i_idx).to_numpy())),
        shape=(n_users, n_items), dtype=np.float32,
    )

    # P_ui = X ternormalisasi per baris (user), dipangkat alpha
    row_sum = np.asarray(X.sum(axis=1)).ravel()
    row_sum[row_sum == 0] = 1
    if alpha != 1.0:
        P_ui = X.multiply((row_sum ** (-alpha))[:, None])
    else:
        P_ui = X.multiply((1.0 / row_sum)[:, None])

    # P_iu = X^T ternormalisasi per kolom (item), dipangkat beta
    col_sum = np.asarray(X.sum(axis=0)).ravel()
    col_sum[col_sum == 0] = 1
    if beta != 1.0:
        P_iu = X.T.multiply((col_sum ** (-beta))[None, :])
    else:
        P_iu = X.T.multiply((1.0 / col_sum)[None, :])

    # B = P_iu @ P_ui  (item × item), sparse
    B = (P_iu @ P_ui).tocsr()
    B.setdiag(0)
    B.eliminate_zeros()

    # Sparsifikasi: pertahankan top_k_sim per item
    B = _keep_top_k_sparse(B, top_k_sim)

    # Skor evaluable users
    eval_in_train = [(pos, u_idx[uid]) for pos, uid in enumerate(protocol.user_ids)
                     if uid in u_idx]
    scores = np.zeros((len(protocol.user_ids), n_items), dtype=np.float32)
    if eval_in_train:
        pos_list, train_list = zip(*eval_in_train)
        scores[list(pos_list)] = (X[list(train_list)] @ B).toarray().astype(np.float32)
    return scores


def _keep_top_k_sparse(mat: csr_matrix, k: int) -> csr_matrix:
    """Pertahankan k nilai terbesar per baris, nol-kan sisanya."""
    mat = mat.copy()
    for i in range(mat.shape[0]):
        start, end = mat.indptr[i], mat.indptr[i + 1]
        if end - start > k:
            row_data = mat.data[start:end]
            threshold = np.partition(row_data, -k)[-k]
            mat.data[start:end][row_data < threshold] = 0
    mat.eliminate_zeros()
    return mat
