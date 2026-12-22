"""Protocol v2 evaluation lists: fixed per user and target, never a seen item but the target."""
from __future__ import annotations

from typing import List, Set, Tuple

import numpy as np
import pandas as pd
import pytest

from fedrec_foundation.mapping import build_mapping
from fedrec_foundation.v2.candidates import EVAL_LIST_SEED, NUM_EVAL_NEGATIVES, build_eval_lists
from fedrec_foundation.v2.split import SplitV2, build_split_v2

NUM_NEG = 9
# Users 1-3 cover all 30 items, so dropping user 4 leaves the item universe unchanged.
RATED = {1: range(1, 9), 2: range(9, 17), 3: range(17, 31), 4: range(3, 11)}


def _split(users: Tuple[int, ...] = (1, 2, 3, 4)) -> SplitV2:
    rows: List[Tuple[int, int, int, int]] = [
        (user, item, 4, item) for user in users for item in RATED[user]
    ]
    frame = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movie_id": list(range(1, 31)),
        "title": [f"m{i}" for i in range(1, 31)],
        "genres": ["Drama"] * 30,
    })
    return build_split_v2(frame, build_mapping(frame), movies, "m" * 64, "r" * 64)


def _seen(split: SplitV2, user: int) -> Set[int]:
    return set(split.train_items_of(user).tolist()) | {int(split.valid_item[user]), int(split.test_item[user])}


def test_defaults_are_the_protocol_constants() -> None:
    assert EVAL_LIST_SEED == 20261215
    assert NUM_EVAL_NEGATIVES == 99


def test_target_sits_at_its_recorded_position() -> None:
    split = _split()
    lists = build_eval_lists(split, num_negatives=NUM_NEG)
    assert lists.test_candidates.shape == (4, NUM_NEG + 1)
    assert lists.test_candidates.dtype == np.int32 and lists.test_pos_index.dtype == np.int16
    for user in range(split.num_users):
        assert lists.test_candidates[user, lists.test_pos_index[user]] == split.test_item[user]
        assert lists.valid_candidates[user, lists.valid_pos_index[user]] == split.valid_item[user]


def test_target_positions_vary_across_users() -> None:
    """A fixed position (0 in the old evaluators) would turn the tie rule into 'target first'."""
    rows = [(user, (user + k) % 40 + 1, 4, k) for user in range(1, 61) for k in range(5)]
    frame = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movie_id": list(range(1, 41)), "title": ["t"] * 40, "genres": ["Drama"] * 40,
    })
    split = build_split_v2(frame, build_mapping(frame), movies, "m" * 64, "r" * 64)
    lists = build_eval_lists(split, num_negatives=NUM_NEG)
    for positions in (lists.test_pos_index, lists.valid_pos_index):
        assert int(positions.min()) >= 0 and int(positions.max()) <= NUM_NEG
        assert len(set(positions.tolist())) > 1


def test_rows_hold_distinct_items_and_no_seen_item_but_the_target() -> None:
    split = _split()
    lists = build_eval_lists(split, num_negatives=NUM_NEG)
    for user in range(split.num_users):
        for row, target in (
            (lists.test_candidates[user], int(split.test_item[user])),
            (lists.valid_candidates[user], int(split.valid_item[user])),
        ):
            items = row.tolist()
            assert len(set(items)) == NUM_NEG + 1
            assert set(items) & _seen(split, user) == {target}


def test_lists_are_reproducible_and_depend_on_the_seed() -> None:
    split = _split()
    first = build_eval_lists(split, num_negatives=NUM_NEG)
    second = build_eval_lists(split, num_negatives=NUM_NEG)
    assert np.array_equal(first.test_candidates, second.test_candidates)
    assert np.array_equal(first.valid_candidates, second.valid_candidates)
    assert first.seed == EVAL_LIST_SEED
    other = build_eval_lists(split, seed=EVAL_LIST_SEED + 1, num_negatives=NUM_NEG)
    assert not np.array_equal(first.test_candidates, other.test_candidates)


def test_lists_of_one_user_do_not_depend_on_other_users() -> None:
    full = build_eval_lists(_split(), num_negatives=NUM_NEG)
    fewer = build_eval_lists(_split(users=(1, 2, 3)), num_negatives=NUM_NEG)
    assert np.array_equal(full.test_candidates[:3], fewer.test_candidates)
    assert np.array_equal(full.valid_candidates[:3], fewer.valid_candidates)


def test_too_small_pool_raises_with_the_user_index() -> None:
    with pytest.raises(ValueError, match="user_idx 2"):
        build_eval_lists(_split(), num_negatives=17)  # user 3 (index 2) has 16 unseen items
