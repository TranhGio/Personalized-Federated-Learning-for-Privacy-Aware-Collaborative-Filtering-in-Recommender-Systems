"""Protocol v2 split: test = latest, validation = second-latest, train = the rest."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

from fedrec_foundation.mapping import build_mapping
from fedrec_foundation.v2.split import SplitV2, build_split_v2

Row = Tuple[int, int, int, int]  # user_id, movie_id, rating, timestamp

USER_A, USER_B, USER_C = 1, 2, 3
BASE_ROWS: List[Row] = [
    (USER_A, 10, 5, 1), (USER_A, 20, 4, 2), (USER_A, 30, 3, 3), (USER_A, 40, 5, 4),
    (USER_B, 40, 2, 5), (USER_B, 10, 4, 5), (USER_B, 30, 4, 5),  # file order differs from item order
    (USER_C, 20, 5, 9), (USER_C, 10, 3, 8), (USER_C, 40, 4, 7), (USER_C, 30, 2, 6), (USER_C, 50, 1, 5),
]


def _frame(rows: List[Row]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])


def _movies(frame: pd.DataFrame) -> pd.DataFrame:
    ids = sorted(frame["movie_id"].unique().tolist())
    return pd.DataFrame({
        "movie_id": ids,
        "title": [f"m{i}" for i in ids],
        "genres": ["Drama|Comedy" if i % 2 else "Action" for i in ids],
    })


def _build(rows: List[Row]):
    frame = _frame(rows)
    mapping = build_mapping(frame)
    split = build_split_v2(frame, mapping, _movies(frame), mapping_sha256="m" * 64, raw_data_hash="r" * 64)
    return split, mapping


def _items(mapping, raw_ids) -> List[int]:
    return sorted(mapping.item2idx[i] for i in raw_ids)


def test_latest_is_test_and_second_latest_is_validation() -> None:
    split, mapping = _build(BASE_ROWS)
    a, c = mapping.user2idx[USER_A], mapping.user2idx[USER_C]
    assert isinstance(split, SplitV2)
    assert split.test_item[a] == mapping.item2idx[40]
    assert split.valid_item[a] == mapping.item2idx[30]
    assert split.train_items_of(a).tolist() == _items(mapping, [10, 20])
    assert split.test_item[c] == mapping.item2idx[20]
    assert split.valid_item[c] == mapping.item2idx[10]
    assert split.train_items_of(c).tolist() == _items(mapping, [30, 40, 50])


def test_equal_timestamps_break_ties_by_item_index() -> None:
    split, mapping = _build(BASE_ROWS)
    b = mapping.user2idx[USER_B]
    assert split.test_item[b] == mapping.item2idx[40]
    assert split.valid_item[b] == mapping.item2idx[30]
    assert split.train_items_of(b).tolist() == _items(mapping, [10])


def test_train_table_holds_neither_validation_nor_test_item() -> None:
    split, _ = _build(BASE_ROWS)
    assert split.num_users == 3
    assert split.num_train == 6
    assert int(split.train_indptr[-1]) == 6
    assert split.train_items.dtype == np.int32 and split.train_indptr.dtype == np.int64
    for u in range(split.num_users):
        train = split.train_items_of(u)
        assert train.tolist() == sorted(train.tolist())
        assert int(split.valid_item[u]) not in set(train.tolist())
        assert int(split.test_item[u]) not in set(train.tolist())


def test_hash_changes_when_validation_item_changes() -> None:
    split, _ = _build(BASE_ROWS)
    again, _ = _build(BASE_ROWS)
    assert split.split_hash == again.split_hash
    swapped = list(BASE_ROWS)
    swapped[1] = (USER_A, 20, 4, 3)  # item 20 becomes the second-latest of user A
    swapped[2] = (USER_A, 30, 3, 2)
    other, mapping = _build(swapped)
    assert other.valid_item[mapping.user2idx[USER_A]] == mapping.item2idx[20]
    assert other.split_hash != split.split_hash


def test_user_with_two_interactions_raises() -> None:
    rows = BASE_ROWS + [(4, 10, 5, 1), (4, 20, 5, 2)]
    with pytest.raises(ValueError, match="fewer than 3"):
        _build(rows)


def test_groups_use_the_count_without_the_test_item() -> None:
    rows: List[Row] = [(1, item, 4, item) for item in range(1, 32)]   # 31 interactions
    rows += [(2, item, 4, item) for item in range(1, 31)]             # 30 interactions
    split, mapping = _build(rows)
    assert split.user_group[mapping.user2idx[1]] == "medium"
    assert split.user_group[mapping.user2idx[2]] == "sparse"
    assert split.train_user_stats[mapping.user2idx[1]].user_group == "medium"


def test_stats_come_from_train_rows() -> None:
    split, mapping = _build(BASE_ROWS)
    stats = split.train_user_stats[mapping.user2idx[USER_A]]
    assert stats.n_interactions == 2
    assert stats.n_unique_items == 2
