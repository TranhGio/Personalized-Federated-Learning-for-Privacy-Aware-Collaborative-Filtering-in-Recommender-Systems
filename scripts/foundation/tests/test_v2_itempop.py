"""Item-popularity reference under protocol v2."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import json

import numpy as np
import pandas as pd
import pytest

from fedrec_foundation.hashing import sha256_file
from fedrec_foundation.mapping import build_mapping, save_mapping
from fedrec_foundation.v2.bundle import publish_bundle_v2
from fedrec_foundation.v2.candidates import EvalLists, build_eval_lists
from fedrec_foundation.v2.itempop import item_popularity, itempop_ranks, main
from fedrec_foundation.v2.ranking import PER_USER_COLUMNS
from fedrec_foundation.v2.split import SplitV2, build_split_v2

RATED = {1: range(1, 9), 2: range(9, 17), 3: range(17, 31), 4: range(3, 11)}


def _synthetic(tmp_path: Path) -> Tuple[Path, SplitV2, EvalLists, object]:
    rows: List[Tuple[int, int, int, int]] = [
        (user, item, 4, item) for user in RATED for item in RATED[user]
    ]
    frame = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movie_id": list(range(1, 31)), "title": ["t"] * 30, "genres": ["Drama"] * 30,
    })
    mapping = build_mapping(frame)
    mapping_path = tmp_path / "source_mapping.json"
    save_mapping(mapping, str(mapping_path))
    split = build_split_v2(frame, mapping, movies, sha256_file(mapping_path), "r" * 64)
    return mapping_path, split, build_eval_lists(split, num_negatives=9), mapping


def _hand_made() -> Tuple[SplitV2, EvalLists]:
    """Three users, six items; training counts per item are [3, 2, 1, 1, 0, 0]."""
    split = SplitV2(
        schema_version=1, raw_data_hash="r", mapping_sha256="m", split_hash="s",
        num_users=3, num_items=6, num_train=7,
        test_item=np.array([2, 2, 4], dtype=np.int32),
        valid_item=np.array([2, 5, 5], dtype=np.int32),
        train_items=np.array([0, 1, 2, 0, 1, 0, 3], dtype=np.int32),
        train_indptr=np.array([0, 3, 5, 7], dtype=np.int64),
        user_group=["sparse", "sparse", "dense"],
        train_user_stats={},
    )
    lists = EvalLists(
        test_candidates=np.array([[0, 1, 2, 4], [2, 3, 5, 4], [0, 4, 5, 1]], dtype=np.int32),
        test_pos_index=np.array([2, 0, 1], dtype=np.int16),
        valid_candidates=np.array([[3, 2, 5, 4], [0, 1, 3, 5], [5, 4, 0, 1]], dtype=np.int32),
        valid_pos_index=np.array([1, 3, 0], dtype=np.int16),
        seed=0,
    )
    return split, lists


def test_popularity_counts_train_rows_only(tmp_path: Path) -> None:
    _, split, _, mapping = _synthetic(tmp_path)
    popularity = item_popularity(split)
    assert popularity.shape == (30,) and popularity.dtype == np.int64
    assert int(popularity.sum()) == split.num_train
    # Items 29 and 30 are only ever the validation and the test item of user 3.
    assert popularity[mapping.item2idx[29]] == 0 and popularity[mapping.item2idx[30]] == 0
    # Item 9 is user 4's validation item and a training item of user 2.
    assert popularity[mapping.item2idx[9]] == 1


def test_ranks_follow_popularity() -> None:
    split, lists = _hand_made()
    assert item_popularity(split).tolist() == [3, 2, 1, 1, 0, 0]
    valid_ranks, test_ranks = itempop_ranks(split, lists)
    # user 0, test: target item 2 (count 1) behind items 0 (3) and 1 (2).
    # user 1, test: target item 2 ties with item 3, which stands later in the list.
    # user 2, test: target item 4 (count 0) behind items 0 and 1; item 5 (count 0) stands later.
    assert test_ranks.tolist() == [3, 1, 3]
    # user 0, validation: target item 2 ties with item 3, which stands earlier.
    # user 1, validation: target item 5 (count 0) is last.
    # user 2, validation: target item 5 ties with item 4 (later); items 0 and 1 are above.
    assert valid_ranks.tolist() == [2, 4, 3]


def test_cli_writes_the_per_user_table(tmp_path: Path, capsys) -> None:
    mapping_path, split, lists, _ = _synthetic(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_bundle_v2(bundle_dir, mapping_path, split, lists)
    out_csv = tmp_path / "itempop_per_user.csv"

    index = publish_bundle_v2(bundle_dir, mapping_path, split, lists)
    with pytest.raises(RuntimeError, match="pinned"):
        main(["--bundle", str(bundle_dir)])
    assert main(["--bundle", str(bundle_dir), "--unpinned", "--out", str(out_csv)]) == 0
    printed = capsys.readouterr().out
    with open(str(out_csv) + ".meta.json") as handle:
        assert json.load(handle)["bundle_contract"] == index["contract_sha256"]
    assert "overall" in printed and "test_ndcg10" in printed

    table = pd.read_csv(out_csv)
    assert tuple(table.columns) == PER_USER_COLUMNS
    assert table["user_idx"].tolist() == [0, 1, 2, 3]
    valid_ranks, test_ranks = itempop_ranks(split, lists)
    assert table["test_rank"].tolist() == test_ranks.tolist()
    assert table["valid_rank"].tolist() == valid_ranks.tolist()


def test_cli_without_out_writes_nothing(tmp_path: Path, capsys) -> None:
    mapping_path, split, lists, _ = _synthetic(tmp_path)
    bundle_dir = tmp_path / "bundle"
    publish_bundle_v2(bundle_dir, mapping_path, split, lists)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert main(["--bundle", str(bundle_dir), "--unpinned"]) == 0
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
