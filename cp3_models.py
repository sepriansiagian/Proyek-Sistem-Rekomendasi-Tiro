"""Parametrised CP3 models. All parameters are fitted from training data and allowed item metadata only."""
from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import svds

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def popularity_scores(protocol) -> np.ndarray:
    """Fixed definition: number of training interactions per candidate item."""
    return protocol.popularity.astype(np.float64)


def train_mf(train, protocol, factors: int, seed: int, max_iter: int = 7000):
    """Truncated SVD of the explicit 1-5 training rating matrix (all training users)."""
    train_users = sorted(train.user_id.unique())
    user_index = {u: i for i, u in enumerate(train_users)}
    item_index = {item: i for i, item in enumerate(protocol.item_ids)}
    known = train[train.item_id.isin(item_index)]
    matrix = coo_matrix((known.rating.to_numpy(dtype=np.float32),
                         (known.user_id.map(user_index).to_numpy(), known.item_id.map(item_index).to_numpy())),
                        shape=(len(train_users), len(protocol.item_ids)), dtype=np.float32).tocsr()
    u, s, vt = svds(matrix, k=factors, which="LM", tol=1e-4, maxiter=max_iter, random_state=seed)
    order = np.argsort(s)[::-1]
    user_factors = (u[:, order] * s[order]).astype(np.float32)
    rows = np.fromiter((user_index[x] for x in protocol.user_ids), dtype=np.int64)
    return user_factors[rows], vt[order, :].T.astype(np.float32)


def _tokens(text: str, ngram_max: int) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    grams = list(words)
    for n in range(2, ngram_max + 1):
        grams += [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return grams


def _flatten_field(val) -> str:
    """Convert a field value to plain text: parse JSON arrays, return strings as-is."""
    if not isinstance(val, str) or not val.strip():
        return ""
    if val.lstrip().startswith("["):
        try:
            parts = json.loads(val)
            return " ".join(str(p) for p in parts if p)
        except (json.JSONDecodeError, TypeError):
            pass
    return val


def tfidf_item_matrix(items: pd.DataFrame, item_ids, max_features: int, ngram_max: int, min_df: int,
                      text_fields: list[str] | None = None):
    """Word TF-IDF (sublinear tf, smoothed idf, L2 rows) over configurable text fields.

    text_fields defaults to ["title", "content_text_basic"] (original E3 behaviour).
    Fields containing JSON arrays (e.g. features, description) are flattened automatically.
    """
    if text_fields is None:
        text_fields = ["title", "content_text_basic"]
    meta = items.drop_duplicates("item_id").set_index("item_id").reindex(item_ids)
    present = [f for f in text_fields if f in meta.columns]
    text = meta[present[0]].map(_flatten_field) if present else pd.Series([""] * len(item_ids))
    for f in present[1:]:
        text = text + " " + meta[f].map(_flatten_field)
    docs, dfs = [], Counter()
    for doc in text:
        counts = Counter(_tokens(doc, ngram_max))
        docs.append(counts)
        dfs.update(counts.keys())
    terms = sorted(((t, df) for t, df in dfs.items() if df >= min_df), key=lambda x: (-x[1], x[0]))
    vocab = {t: j for j, (t, _) in enumerate(terms[:max_features])}
    idf = np.array([np.log((1 + len(docs)) / (1 + dfs[t])) + 1 for t in vocab], dtype=np.float32)
    rows, cols, vals = [], [], []
    for i, counts in enumerate(docs):
        sel = [(vocab[t], np.log1p(c) * idf[vocab[t]]) for t, c in counts.items() if t in vocab]
        norm = np.sqrt(sum(v * v for _, v in sel))
        if norm:
            for j, v in sel:
                rows.append(i); cols.append(j); vals.append(v / norm)
    matrix = csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)),
                        shape=(len(item_ids), len(vocab)), dtype=np.float32)
    return matrix, len(vocab)


def user_content_profiles(train, protocol, item_matrix):
    """Rating-weighted mean of training-item TF-IDF vectors (weight = max(rating-3, 0.25))."""
    users = {u: i for i, u in enumerate(protocol.user_ids)}
    items = {iid: j for j, iid in enumerate(protocol.item_ids)}
    known = train[train.user_id.isin(users) & train.item_id.isin(items)]
    weights = np.maximum(known.rating.to_numpy(dtype=np.float32) - 3.0, 0.25)
    user_item = csr_matrix((weights, (known.user_id.map(users).to_numpy(), known.item_id.map(items).to_numpy())),
                           shape=(len(users), len(items)), dtype=np.float32)
    profiles = (user_item @ item_matrix).tocsr()
    norms = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    return profiles.multiply((1.0 / norms)[:, None]).tocsr()


LLM_RERANK_PROMPT = """\
Kamu adalah sistem reranking rekomendasi produk.

## Profil User
User ini memiliki riwayat interaksi berikut (item yang pernah dilihat/dibeli):
{user_history}
Format: [title | main_category | frekuensi_interaksi]

## Pola yang perlu diidentifikasi:
- Kategori yang paling sering diinteraksi user
- Brand/store yang disukai
- Jenis produk (dari features/description) yang sering muncul

## Kandidat Item untuk Direrank
{candidate_items}
Format per item: [item_id | title | main_category | store | fitur singkat]

## Tugasmu
Rerank kandidat berdasarkan relevansi dengan profil user.

ATURAN WAJIB:
1. KEMBALIKAN SEMUA {n_candidates} item — jangan ada yang dihapus
2. Urutan pertama = paling relevan dengan preferensi user
3. Prioritaskan kesamaan kategori, lalu kesamaan store/brand
4. Jika tidak ada sinyal jelas, pertahankan urutan asli dari model MF

## Output
Kembalikan HANYA daftar item_id terurut, satu per baris, tanpa penjelasan:
item_id_1
item_id_2
...
item_id_{n_candidates}"""


def _build_user_history_text(user_id: str, train: pd.DataFrame, items_meta: pd.DataFrame) -> str:
    user_rows = train[train.user_id == user_id]
    freq = user_rows.groupby("item_id").size().reset_index(name="freq")
    merged = freq.merge(items_meta[["item_id", "title", "main_category"]].drop_duplicates("item_id"),
                        on="item_id", how="left")
    lines = []
    for _, row in merged.iterrows():
        title = str(row.get("title", ""))[:60]
        cat = str(row.get("main_category", ""))
        lines.append(f"[{title} | {cat} | {int(row['freq'])}]")
    return "\n".join(lines) if lines else "[tidak ada riwayat]"


def _build_candidate_text(candidate_ids: list[str], items_meta: pd.DataFrame) -> str:
    meta = items_meta.drop_duplicates("item_id").set_index("item_id")
    lines = []
    for iid in candidate_ids:
        row = meta.loc[iid] if iid in meta.index else None
        title = str(row["title"])[:50] if row is not None else ""
        cat = str(row.get("main_category", "")) if row is not None else ""
        store = str(row.get("store", "")) if row is not None else ""
        feat_raw = str(row.get("features", "")) if row is not None else ""
        feat = _flatten_field(feat_raw)[:60]
        lines.append(f"[{iid} | {title} | {cat} | {store} | {feat}]")
    return "\n".join(lines)


def _parse_llm_rerank(response_text: str, candidate_ids: list[str]) -> list[str]:
    """Parse ordered item_ids from LLM output; fall back to original order for missing/unknown ids."""
    seen_ids = set(candidate_ids)
    ordered = []
    for line in response_text.strip().splitlines():
        iid = line.strip()
        if iid in seen_ids and iid not in ordered:
            ordered.append(iid)
    # append any that LLM omitted to preserve completeness
    for iid in candidate_ids:
        if iid not in ordered:
            ordered.append(iid)
    return ordered


async def _llm_rerank_one(client, semaphore, user_id, train, items_meta, candidate_ids, llm_model, cache):
    if user_id in cache:
        return user_id, cache[user_id]
    history_text = _build_user_history_text(user_id, train, items_meta)
    candidate_text = _build_candidate_text(candidate_ids, items_meta)
    prompt = LLM_RERANK_PROMPT.format(
        user_history=history_text,
        candidate_items=candidate_text,
        n_candidates=len(candidate_ids),
    )
    async with semaphore:
        response = await client.messages.create(
            model=llm_model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
    result = _parse_llm_rerank(response.content[0].text, candidate_ids)
    cache[user_id] = result
    return user_id, result


async def _run_llm_rerank_all(user_ids, train, items_meta, candidates_per_user, llm_model, cache,
                               concurrency=20):
    try:
        import anthropic
    except ImportError as e:
        raise ImportError("anthropic SDK required for LLM reranking: pip install anthropic") from e
    client = anthropic.AsyncAnthropic()
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        _llm_rerank_one(client, semaphore, uid, train, items_meta, candidates_per_user[uid], llm_model, cache)
        for uid in user_ids
    ]
    results = {}
    done = 0
    for coro in asyncio.as_completed(tasks):
        uid, ordered = await coro
        results[uid] = ordered
        done += 1
        if done % 100 == 0:
            print(f"  LLM rerank: {done}/{len(user_ids)} users done", flush=True)
    return results


def llm_rerank(train: pd.DataFrame, protocol, U: np.ndarray, V: np.ndarray, items_meta: pd.DataFrame,
               n_candidates: int, llm_model: str, cache_file: str | None = None) -> list[np.ndarray]:
    """Rerank top-n_candidates from MF using an LLM, return top-k arrays for all evaluable users."""
    import cp3_protocol as P
    k = max(P.PROTOCOL["cutoffs"])
    item_ids = protocol.item_ids
    item_index = {iid: i for i, iid in enumerate(item_ids)}
    tie_rank = np.argsort(np.argsort(np.asarray(item_ids)))

    # load cache
    cache: dict = {}
    cache_path = Path(cache_file) if cache_file else None
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    # build MF candidate lists (top-n_candidates per user, excluding seen)
    mf_scores = U @ V.T
    candidates_per_user: dict[str, list[str]] = {}
    for u_idx, uid in enumerate(protocol.user_ids):
        scores = mf_scores[u_idx].copy()
        seen = protocol.seen[u_idx]
        if seen:
            scores[list(seen)] = -np.inf
        top_n = int(np.argpartition(-scores, min(n_candidates, len(scores) - 1))[:n_candidates])
        ordered_n = top_n[np.argsort(-scores[top_n])]
        candidates_per_user[uid] = [item_ids[i] for i in ordered_n]

    # run LLM for users not in cache
    missing = [uid for uid in protocol.user_ids if uid not in cache]
    if missing:
        print(f"Calling LLM for {len(missing)} users (model={llm_model})...", flush=True)
        loop = asyncio.new_event_loop()
        new_results = loop.run_until_complete(
            _run_llm_rerank_all(missing, train, items_meta, candidates_per_user, llm_model, cache)
        )
        loop.close()
        cache.update(new_results)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"Cache saved to {cache_path}", flush=True)

    # convert ordered item_id lists to top-k index arrays (seen items excluded, exactly k items)
    recs = []
    for u_idx, uid in enumerate(protocol.user_ids):
        ordered_ids = cache.get(uid, candidates_per_user[uid])
        seen = protocol.seen[u_idx]
        # assign descending scores by LLM rank position, then fall back to unseen items not in list
        scores = np.full(len(item_ids), -1e9, dtype=np.float64)
        for rank, iid in enumerate(ordered_ids):
            if iid in item_index:
                scores[item_index[iid]] = len(ordered_ids) - rank
        recs.append(P.top_k(scores, seen, k, tie_rank))
    return recs


def train_ease(train, protocol, l2_reg: float, dtype=np.float32):
    """EASE: closed-form item-item model (Steck 2019).

    B = (X^T X + λI)^{-1},  diag(B) ← 0,  B[i,j] /= -B[i,i]
    Scores for evaluable users: X_eval @ B  (shape: n_eval_users × n_items)

    dtype=float32 halves peak memory vs float64; precision loss is negligible at this scale.
    Peak RAM: 2 × n_items² × itemsize  (one copy for Gram, one for inverse).
    For n_items=22 753 and float32 that is ≈ 4.1 GB — make sure enough RAM is free.
    """
    item_index = {iid: i for i, iid in enumerate(protocol.item_ids)}
    n_items = len(protocol.item_ids)

    # --- build training interaction matrix (all training users × candidate items) ---
    known = train[train.item_id.isin(item_index)].copy()
    all_train_users = sorted(known.user_id.unique())
    u_idx = {u: i for i, u in enumerate(all_train_users)}
    X = csr_matrix(
        (known.rating.to_numpy(dtype=np.float32),
         (known.user_id.map(u_idx).to_numpy(), known.item_id.map(item_index).to_numpy())),
        shape=(len(all_train_users), n_items), dtype=np.float32,
    )

    # --- Gram matrix G = X^T X + λI ---
    mem_gb = 2 * n_items ** 2 * np.dtype(dtype).itemsize / 1e9
    print(f"[EASE] n_items={n_items}, λ={l2_reg}, dtype={dtype.__name__}, "
          f"peak RAM ≈ {mem_gb:.1f} GB", flush=True)
    G = (X.T @ X).toarray().astype(dtype)
    G[np.diag_indices_from(G)] += dtype(l2_reg)

    # --- closed-form inversion ---
    print("[EASE] inverting Gram matrix...", flush=True)
    P_inv = np.linalg.inv(G.astype(np.float64)).astype(dtype)
    del G

    # --- B = P^{-1} / (-diag(P^{-1})),  diag(B) = 0 ---
    d = np.diag(P_inv).copy()
    d[d == 0] = 1e-10          # avoid divide-by-zero for items never seen together
    B = P_inv / (-d[np.newaxis, :])
    np.fill_diagonal(B, 0.0)
    del P_inv
    print("[EASE] done.", flush=True)

    # --- scores for evaluable users ---
    eval_user_rows, eval_user_pos = [], []
    for pos, uid in enumerate(protocol.user_ids):
        if uid in u_idx:
            eval_user_rows.append(u_idx[uid])
            eval_user_pos.append(pos)
    scores = np.zeros((len(protocol.user_ids), n_items), dtype=np.float32)
    if eval_user_rows:
        scores[eval_user_pos] = (X[eval_user_rows] @ B).astype(np.float32)
    return scores


def rerank_scores(mf_batch: np.ndarray, seen_batch, protocol, alpha: float, beta: float) -> np.ndarray:
    """Track C: zscore_u(MF) - alpha * normalised log popularity + beta * 1[long tail].

    The z-score uses the mean/std of MF scores over the user's available (unseen) candidates.
    """
    pop = protocol.popularity
    pop_norm = np.log1p(pop) / np.log1p(max(int(pop.max()), 1))
    out = np.empty_like(mf_batch, dtype=np.float64)
    for r, (scores, seen) in enumerate(zip(mf_batch, seen_batch)):
        available = np.ones(len(scores), dtype=bool)
        if seen:
            available[list(seen)] = False
        sigma = float(scores[available].std()) or 1.0
        out[r] = (scores - float(scores[available].mean())) / sigma - alpha * pop_norm + beta * protocol.tail
    return out
