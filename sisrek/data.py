"""Data loader + warm-start protocol untuk Sistem Rekomendasi Track C."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sisrek.config import (
    ALLOWED_ITEM_FIELDS, CANDIDATE_FILE, FORBIDDEN_ITEM_FIELDS,
    HEAD_SHARE, ITEM_FILE, LONG_TAIL_MAX, RELEVANCE_MIN,
    TRAIN_FILE, VALIDATION_FILE,
)

_LOCKED = {"test"}


@dataclass
class Protocol:
    user_ids: list[str]       # evaluable users, sorted
    item_ids: list[str]       # warm candidate universe, file order
    targets: list[set[int]]   # relevant validation item indices per user
    seen: list[set[int]]      # training item indices per user (excluded from ranking)
    popularity: np.ndarray    # training interaction count per candidate item
    tail: np.ndarray          # bool — long-tail item (popularity <= LONG_TAIL_MAX)
    head: np.ndarray          # bool — top HEAD_SHARE most popular items
    relevant_rows: int        # total relevant (user, item) pairs


def load_interactions(split: str) -> pd.DataFrame:
    if split in _LOCKED:
        raise PermissionError(f"Split '{split}' terkunci sampai W13.")
    paths = {"train": TRAIN_FILE, "validation": VALIDATION_FILE}
    if split not in paths:
        raise ValueError(f"Split tidak dikenal: {split}")
    return pd.read_csv(paths[split], dtype={"user_id": str, "item_id": str})


def load_candidates() -> list[str]:
    return pd.read_csv(CANDIDATE_FILE, dtype={"item_id": str})["item_id"].tolist()


def load_items(fields: list[str] | None = None) -> pd.DataFrame:
    if fields is None:
        fields = ALLOWED_ITEM_FIELDS
    blocked = FORBIDDEN_ITEM_FIELDS & set(fields)
    if blocked:
        raise ValueError(f"Field tidak diizinkan (crawl-time aggregate): {sorted(blocked)}")
    return pd.read_csv(ITEM_FILE, usecols=list(fields), dtype={"item_id": str})


def build_protocol(train: pd.DataFrame, valid: pd.DataFrame,
                   item_ids: list[str]) -> Protocol:
    item_index = {iid: i for i, iid in enumerate(item_ids)}
    relevant = valid[
        (valid.rating >= RELEVANCE_MIN) & valid.item_id.isin(item_index)
    ]
    user_ids = sorted(set(train.user_id) & set(relevant.user_id))
    u_idx = {u: i for i, u in enumerate(user_ids)}

    targets: list[set[int]] = [set() for _ in user_ids]
    for u, i in zip(relevant[relevant.user_id.isin(u_idx)].user_id,
                    relevant[relevant.user_id.isin(u_idx)].item_id):
        targets[u_idx[u]].add(item_index[i])

    seen: list[set[int]] = [set() for _ in user_ids]
    known = train[train.user_id.isin(u_idx) & train.item_id.isin(item_index)]
    for u, i in zip(known.user_id, known.item_id):
        seen[u_idx[u]].add(item_index[i])

    popularity = (train.groupby("item_id").size()
                  .reindex(item_ids).fillna(0).to_numpy(dtype=np.int64))
    tail = popularity <= LONG_TAIL_MAX
    n_head = int(np.ceil(HEAD_SHARE * len(item_ids)))
    order = np.lexsort((np.asarray(item_ids), -popularity))
    head = np.zeros(len(item_ids), dtype=bool)
    head[order[:n_head]] = True

    relevant_rows = int(sum(len(t) for t in targets))
    return Protocol(user_ids, item_ids, targets, seen, popularity, tail, head, relevant_rows)


def load_warm() -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame, Protocol]:
    """Memuat train + validation + kandidat + metadata item. Test tidak pernah dimuat."""
    train = load_interactions("train")
    valid = load_interactions("validation")
    item_ids = load_candidates()
    items = load_items()
    protocol = build_protocol(train, valid, item_ids)
    return train, valid, item_ids, items, protocol


def top_n(scores: np.ndarray, seen: set[int], n: int,
          tie_rank: np.ndarray) -> np.ndarray:
    """Top-n item indices by descending score, excluding seen; ties broken by item_id order."""
    scores = scores.astype(np.float64, copy=True)
    if seen:
        scores[np.fromiter(seen, dtype=np.int64)] = -np.inf
    m = min(len(scores), n * 4)
    pool = np.argpartition(-scores, m - 1)[:m]
    thr = scores[pool].min()
    pool = np.union1d(pool, np.flatnonzero(scores >= thr))
    return pool[np.lexsort((tie_rank[pool], -scores[pool]))][:n]
