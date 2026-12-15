"""Protocol v2 ranking rule: one rule for every method, ties broken by list position."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fedrec_foundation.v2.ranking import (
    PER_USER_COLUMNS,
    VALID_ONLY_COLUMNS,
    hit_at_k,
    ndcg_at_k,
    per_user_frame,
    rank_of_target,
    read_per_user_csv,
    summarise,
    write_per_user_csv,
)


def test_rank_counts_higher_scores() -> None:
    assert rank_of_target(np.array([0.1, 0.9, 0.5, 0.7]), 2) == 3


def test_ties_are_broken_by_list_position() -> None:
    equal = np.zeros(4)
    assert rank_of_target(equal, 0) == 1
    assert rank_of_target(equal, 3) == 4
    assert rank_of_target(np.array([1.0, 1.0, 0.0, 1.0]), 1) == 2


def test_constant_model_scores_one_tenth() -> None:
    constant = np.full(100, 0.3)
    hits = [hit_at_k(rank_of_target(constant, pos)) for pos in range(100)]
    assert sum(hits) / len(hits) == 0.10


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_raise(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        rank_of_target(np.array([0.1, bad, 0.3]), 0)


def test_scores_must_be_one_dimensional() -> None:
    with pytest.raises(ValueError):
        rank_of_target(np.zeros((2, 2)), 0)


def test_metrics_at_the_cutoff() -> None:
    assert (hit_at_k(1), ndcg_at_k(1)) == (1.0, 1.0)
    assert hit_at_k(10) == 1.0 and ndcg_at_k(10) == pytest.approx(1 / math.log2(11))
    assert (hit_at_k(11), ndcg_at_k(11)) == (0.0, 0.0)


GROUPS = ["sparse", "sparse", "dense", "dense"]


def test_per_user_frame_sorts_by_user_and_looks_up_the_group() -> None:
    """Flower returns client replies in arbitrary order; the table must not depend on it."""
    frame = per_user_frame(
        user_idx=[2, 0, 3, 1],
        user_group_by_user=GROUPS,
        valid_rank=[3, 1, 50, 11],
        test_rank=[20, 2, 10, 1],
        num_users=4,
    )
    assert frame["user_idx"].tolist() == [0, 1, 2, 3]
    assert frame["user_group"].tolist() == GROUPS
    assert frame["valid_rank"].tolist() == [1, 11, 3, 50]
    assert frame["test_rank"].tolist() == [2, 1, 20, 10]


@pytest.mark.parametrize("user_idx", [[0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 4]])
def test_per_user_frame_requires_every_user_exactly_once(user_idx) -> None:
    ranks = [1] * len(user_idx)
    with pytest.raises(ValueError, match="every user exactly once"):
        per_user_frame(user_idx, GROUPS, ranks, ranks, num_users=4)


def test_per_user_csv_carries_its_bundle(tmp_path: Path) -> None:
    frame = per_user_frame([0, 1, 2, 3], GROUPS, [1, 11, 3, 50], [2, 1, 20, 10], num_users=4)
    path = write_per_user_csv(tmp_path / "scores.csv", frame, bundle_contract="c" * 64)
    assert (tmp_path / "scores.csv.meta.json").exists()
    loaded, contract = read_per_user_csv(path)
    assert contract == "c" * 64
    assert tuple(loaded.columns) == PER_USER_COLUMNS
    assert loaded["test_rank"].tolist() == [2, 1, 20, 10]
    (tmp_path / "scores.csv.meta.json").unlink()
    with pytest.raises(RuntimeError, match="meta.json"):
        read_per_user_csv(path)


def test_a_validation_only_table_has_no_test_column(tmp_path: Path) -> None:
    frame = per_user_frame([1, 0, 3, 2], GROUPS, [11, 1, 50, 3], None, num_users=4)
    assert tuple(frame.columns) == VALID_ONLY_COLUMNS == ("user_idx", "user_group", "valid_rank", "valid_hr10", "valid_ndcg10")
    assert frame["valid_rank"].tolist() == [1, 11, 3, 50]
    assert set(summarise(frame)["overall"]) == {"n", "valid_hr10", "valid_ndcg10"}
    path = write_per_user_csv(tmp_path / "valid.csv", frame, "c" * 64, extra={"method": "toy", "run_seed": 7})
    loaded, contract = read_per_user_csv(path)
    assert tuple(loaded.columns) == VALID_ONLY_COLUMNS and contract == "c" * 64
    import json
    with open(str(path) + ".meta.json") as handle:
        meta = json.load(handle)
    assert meta["method"] == "toy" and meta["run_seed"] == 7 and meta["columns"] == list(VALID_ONLY_COLUMNS)


def test_per_user_frame_and_summary() -> None:
    frame = per_user_frame(
        user_idx=[0, 1, 2, 3],
        user_group_by_user=GROUPS,
        valid_rank=[1, 11, 3, 50],
        test_rank=[2, 1, 20, 10],
        num_users=4,
    )
    assert tuple(frame.columns) == PER_USER_COLUMNS
    assert frame["user_idx"].tolist() == [0, 1, 2, 3]
    assert frame["test_hr10"].tolist() == [1.0, 1.0, 0.0, 1.0]

    summary = summarise(frame)
    assert set(summary) == {"overall", "sparse", "medium", "dense"}
    assert summary["overall"]["n"] == 4 and summary["medium"]["n"] == 0
    assert summary["sparse"]["valid_hr10"] == 0.5
    assert summary["sparse"]["test_ndcg10"] == pytest.approx((1 / math.log2(3) + 1.0) / 2)
    assert summary["dense"]["test_hr10"] == 0.5
    assert summary["overall"]["test_hr10"] == 0.75
    assert math.isnan(summary["medium"]["test_hr10"])
