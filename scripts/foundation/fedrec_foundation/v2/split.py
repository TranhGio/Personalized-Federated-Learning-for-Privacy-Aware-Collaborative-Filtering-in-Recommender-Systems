"""Leave-one-out split with a validation item (protocol v2).

For every user the interactions are ordered as in the original split (stable
sort by ``user_idx, timestamp, item_idx``); the latest one is the test item,
the second-latest the validation item, the rest is the training set.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from fedrec_foundation.mapping import CanonicalMapping
from fedrec_foundation.split import PerUserStats, _compute_genre_entropy
from fedrec_foundation.user_groups import classify_user_group

SPLIT_V2_SCHEMA_VERSION: int = 1


@dataclass
class SplitV2:
    """Train / validation / test split of protocol v2.

    Attributes
    ----------
    schema_version : int
    raw_data_hash, mapping_sha256 : str
        Fingerprints of the raw data and of the id mapping the split was built from.
    split_hash : str
        sha256 over the fingerprints and the sorted train, validation and test keys.
    num_users, num_items, num_train : int
    test_item, valid_item : numpy.ndarray
        int32, shape ``(num_users,)``: the latest and the second-latest item of each user.
    train_items : numpy.ndarray
        int32, flat; the training items of user ``u`` are
        ``train_items[train_indptr[u]:train_indptr[u + 1]]``, ascending. Holds
        neither the validation nor the test item.
    train_indptr : numpy.ndarray
        int64, shape ``(num_users + 1,)``.
    user_group : List[str]
        ``"sparse" | "medium" | "dense"`` per user, from the number of
        interactions WITHOUT the test item. This is the definition of the
        original split, kept so that the groups contain the same users.
    train_user_stats : Dict[int, PerUserStats]
        Statistics of the v2 training rows only (the validation item is not in
        them). ``user_group`` repeats the value above.
    """

    schema_version: int
    raw_data_hash: str
    mapping_sha256: str
    split_hash: str
    num_users: int
    num_items: int
    num_train: int
    test_item: np.ndarray
    valid_item: np.ndarray
    train_items: np.ndarray
    train_indptr: np.ndarray
    user_group: List[str]
    train_user_stats: Dict[int, PerUserStats]

    def train_items_of(self, user_idx: int) -> np.ndarray:
        """Return the ascending training items of one user (a view)."""
        start, stop = int(self.train_indptr[user_idx]), int(self.train_indptr[user_idx + 1])
        return self.train_items[start:stop]


def compute_split_hash_v2(
    train_keys: Iterable[Tuple[int, int]],
    valid_keys: Iterable[Tuple[int, int]],
    test_keys: Iterable[Tuple[int, int]],
    mapping_sha256: str,
    raw_data_hash: str,
) -> str:
    """sha256 of the fingerprints and the three sorted ``(user_idx, item_idx)`` key lists.

    Parameters
    ----------
    train_keys, valid_keys, test_keys : iterable of (user_idx, item_idx)
        Sorted inside.
    mapping_sha256, raw_data_hash : str
        Fingerprints folded into the hash.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    digest.update(b"v2;")
    digest.update(b"mapping:" + mapping_sha256.encode("ascii") + b";")
    digest.update(b"raw:" + raw_data_hash.encode("ascii") + b";")
    for label, keys in ((b"train:", train_keys), (b"valid:", valid_keys), (b"test:", test_keys)):
        digest.update(label)
        for user_idx, item_idx in sorted(keys):
            digest.update(f"{int(user_idx)},{int(item_idx)};".encode("ascii"))
    return digest.hexdigest()


def _keys(frame: pd.DataFrame) -> List[Tuple[int, int]]:
    return list(zip(frame["user_idx"].astype(int).tolist(), frame["item_idx"].astype(int).tolist()))


def build_split_v2(
    ratings_df: pd.DataFrame,
    mapping: CanonicalMapping,
    movies_df: pd.DataFrame,
    mapping_sha256: str,
    raw_data_hash: str,
) -> SplitV2:
    """Build the protocol v2 split.

    Parameters
    ----------
    ratings_df : pandas.DataFrame
        Raw ratings with ``user_id``, ``movie_id``, ``rating``, ``timestamp``.
    mapping : CanonicalMapping
        Raw ids to ``user_idx`` / ``item_idx``.
    movies_df : pandas.DataFrame
        Catalogue with ``movie_id`` and ``genres`` (``|``-separated).
    mapping_sha256, raw_data_hash : str
        Fingerprints stored in the result and folded into ``split_hash``.

    Returns
    -------
    SplitV2

    Raises
    ------
    ValueError
        If a user has fewer than 3 interactions, a user of the mapping has no
        row, or a user's validation or test item also occurs in the user's
        training rows.
    """
    df = ratings_df.copy()
    df["user_idx"] = df["user_id"].map(mapping.user2idx)
    df["item_idx"] = df["movie_id"].map(mapping.item2idx)
    ordered = df.sort_values(by=["user_idx", "timestamp", "item_idx"], kind="mergesort")

    counts = ordered.groupby("user_idx").size()
    if len(counts) != mapping.num_users:
        raise ValueError(
            f"{mapping.num_users - len(counts)} user(s) of the mapping have no interaction"
        )
    too_few = counts[counts < 3]
    if len(too_few) > 0:
        raise ValueError(
            f"user_idx {int(too_few.index[0])} has fewer than 3 interactions "
            f"({int(too_few.iloc[0])}); protocol v2 needs a train, a validation and a test item"
        )

    from_end = ordered.groupby("user_idx").cumcount(ascending=False)
    test_df = ordered[from_end == 0]
    valid_df = ordered[from_end == 1]
    train_df = ordered[from_end >= 2]

    users = np.arange(mapping.num_users)
    assert np.array_equal(test_df["user_idx"].to_numpy(), users)
    assert np.array_equal(valid_df["user_idx"].to_numpy(), users)
    test_item = test_df["item_idx"].to_numpy().astype(np.int32)
    valid_item = valid_df["item_idx"].to_numpy().astype(np.int32)

    train_pairs = (
        train_df[["user_idx", "item_idx"]]
        .drop_duplicates()
        .sort_values(by=["user_idx", "item_idx"], kind="mergesort")
    )
    train_users = train_pairs["user_idx"].to_numpy()
    train_items = train_pairs["item_idx"].to_numpy().astype(np.int32)
    train_indptr = np.zeros(mapping.num_users + 1, dtype=np.int64)
    np.cumsum(np.bincount(train_users, minlength=mapping.num_users), out=train_indptr[1:])

    held_out_in_train = (train_items == test_item[train_users]) | (train_items == valid_item[train_users])
    if bool(held_out_in_train.any()):
        raise ValueError(
            f"user_idx {int(train_users[np.argmax(held_out_in_train)])} has its validation "
            "or test item among its training rows (repeated interaction)"
        )

    user_group = [classify_user_group(int(counts.loc[u]) - 1) for u in users]

    train_user_stats: Dict[int, PerUserStats] = {}
    for user_idx, user_train in train_df.groupby("user_idx"):
        rating_std = float(user_train["rating"].std(ddof=0))
        train_user_stats[int(user_idx)] = PerUserStats(
            n_interactions=int(len(user_train)),
            genre_entropy=_compute_genre_entropy(user_train, movies_df),
            n_unique_items=int(user_train["item_idx"].nunique()),
            rating_std=0.0 if np.isnan(rating_std) else rating_std,
            user_group=user_group[int(user_idx)],
        )

    split_hash = compute_split_hash_v2(
        _keys(train_pairs), _keys(valid_df), _keys(test_df), mapping_sha256, raw_data_hash
    )
    return SplitV2(
        schema_version=SPLIT_V2_SCHEMA_VERSION,
        raw_data_hash=raw_data_hash,
        mapping_sha256=mapping_sha256,
        split_hash=split_hash,
        num_users=int(mapping.num_users),
        num_items=int(mapping.num_items),
        num_train=int(len(train_items)),
        test_item=test_item,
        valid_item=valid_item,
        train_items=train_items,
        train_indptr=train_indptr,
        user_group=user_group,
        train_user_stats=train_user_stats,
    )
