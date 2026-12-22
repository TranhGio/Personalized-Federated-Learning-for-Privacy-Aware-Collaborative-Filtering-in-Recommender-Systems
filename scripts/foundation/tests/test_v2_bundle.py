"""Protocol v2 bundle on disk: round trip, lock, verification at load, real-data facts."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

from fedrec_foundation.hashing import sha256_file
from fedrec_foundation.mapping import build_mapping, save_mapping
from fedrec_foundation.v2.bundle import (
    EXPECTED_CONTRACT_SHA256,
    array_sha256,
    derived_v2_dir,
    load_bundle_v2,
    publish_bundle_v2,
)
from fedrec_foundation.v2.candidates import EvalLists, build_eval_lists
from fedrec_foundation.v2.split import SplitV2, build_split_v2

_REPO_ROOT = Path(__file__).resolve().parents[3]
RATED = {1: range(1, 9), 2: range(9, 17), 3: range(17, 31), 4: range(3, 11)}


def _synthetic(tmp_path: Path, seed_shift: int = 0) -> Tuple[Path, SplitV2, EvalLists]:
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
    lists = build_eval_lists(split, seed=20261215 + seed_shift, num_negatives=9)
    return mapping_path, split, lists


def test_publish_then_load_round_trips(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    index = publish_bundle_v2(out, mapping_path, split, lists)
    assert sorted(p.name for p in out.iterdir()) == [
        "eval_lists.npz", "index_v2.json", "mapping.json", "split_v2.json", "split_v2.npz",
    ]
    for key in ("schema_version", "split_hash", "raw_data_hash", "mapping_sha256",
                "eval_list_seed", "num_eval_negatives", "arrays", "split_meta_sha256",
                "contract_sha256"):
        assert key in index
    assert index["arrays"]["test_candidates"] == array_sha256(lists.test_candidates)

    with open(out / "split_v2.json") as handle:
        meta = json.load(handle)
    assert "without_test_item" in meta["user_group_basis"]
    assert meta["bucket_boundaries"] == [30, 100] and meta["bucket_semantics"] == "half_open"

    loaded = load_bundle_v2(out, expected_contract=None)
    assert loaded.index == index
    assert np.array_equal(loaded.split.train_items, split.train_items)
    assert np.array_equal(loaded.split.train_indptr, split.train_indptr)
    assert np.array_equal(loaded.split.test_item, split.test_item)
    assert np.array_equal(loaded.split.valid_item, split.valid_item)
    assert loaded.split.user_group == split.user_group
    assert loaded.split.train_user_stats == split.train_user_stats
    assert loaded.split.split_hash == split.split_hash and loaded.split.num_train == split.num_train
    assert np.array_equal(loaded.lists.test_candidates, lists.test_candidates)
    assert np.array_equal(loaded.lists.valid_pos_index, lists.valid_pos_index)
    assert loaded.lists.seed == lists.seed
    assert loaded.lists.test_candidates.dtype == np.int32


def test_publishing_the_same_bundle_twice_is_a_no_op(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    first = publish_bundle_v2(out, mapping_path, split, lists)
    stamp = (out / "index_v2.json").stat().st_mtime_ns
    assert publish_bundle_v2(out, mapping_path, split, lists) == first
    assert (out / "index_v2.json").stat().st_mtime_ns == stamp


def test_publishing_a_different_bundle_is_refused(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    publish_bundle_v2(out, mapping_path, split, lists)
    _, _, other_lists = _synthetic(tmp_path, seed_shift=1)
    with pytest.raises(ValueError, match="different bundle"):
        publish_bundle_v2(out, mapping_path, split, other_lists)


def test_load_detects_a_changed_array(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    publish_bundle_v2(out, mapping_path, split, lists)
    with np.load(out / "eval_lists.npz") as stored:
        arrays = {name: stored[name].copy() for name in stored.files}
    arrays["test_candidates"][0, 0] += 1
    np.savez(out / "eval_lists.npz", **arrays)
    with pytest.raises(RuntimeError, match="test_candidates"):
        load_bundle_v2(out, expected_contract=None)
    unverified = load_bundle_v2(out, verify=False, expected_contract=None)
    assert unverified.lists.test_candidates[0, 0] == arrays["test_candidates"][0, 0]


def test_load_detects_changed_metadata_and_mapping(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    publish_bundle_v2(out, mapping_path, split, lists)

    meta_path = out / "split_v2.json"
    original = meta_path.read_text()
    meta = json.loads(original)
    meta["user_group"][0] = "dense" if meta["user_group"][0] != "dense" else "sparse"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="split_v2.json"):
        load_bundle_v2(out, expected_contract=None)
    meta_path.write_text(original)
    load_bundle_v2(out, expected_contract=None)

    with open(out / "mapping.json", "a") as handle:
        handle.write("\n")
    with pytest.raises(RuntimeError, match="mapping.json"):
        load_bundle_v2(out, expected_contract=None)


def test_load_refuses_a_bundle_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    index = publish_bundle_v2(out, mapping_path, split, lists)
    assert len(EXPECTED_CONTRACT_SHA256) == 64 and index["contract_sha256"] != EXPECTED_CONTRACT_SHA256
    with pytest.raises(RuntimeError, match="pinned"):
        load_bundle_v2(out)
    assert load_bundle_v2(out, expected_contract=index["contract_sha256"]).index == index


def test_load_reports_a_missing_file(tmp_path: Path) -> None:
    mapping_path, split, lists = _synthetic(tmp_path)
    out = tmp_path / "bundle"
    publish_bundle_v2(out, mapping_path, split, lists)
    (out / "split_v2.npz").unlink()
    with pytest.raises(RuntimeError, match="split_v2.npz"):
        load_bundle_v2(out, expected_contract=None)
    with pytest.raises(RuntimeError, match="index_v2.json"):
        load_bundle_v2(tmp_path / "nowhere", expected_contract=None)


def test_env_override_selects_the_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FEDREC_FOUNDATION_V2_DATA_DIR", raising=False)
    assert derived_v2_dir() == _REPO_ROOT / "data" / "derived_v2"
    monkeypatch.setenv("FEDREC_FOUNDATION_V2_DATA_DIR", str(tmp_path / "elsewhere"))
    assert derived_v2_dir() == tmp_path / "elsewhere"


@pytest.mark.skipif(
    os.environ.get("FEDREC_SKIP_SLOW") == "1"
    or not (_REPO_ROOT / "data" / "ml-1m" / "ratings.dat").exists()
    or not (_REPO_ROOT / "data" / "derived" / "split_manifest.json").exists(),
    reason="needs ML-1M and the original bundle; about a minute (skipped with FEDREC_SKIP_SLOW=1)",
)
def test_real_bundle_matches_the_thesis_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fedrec_foundation.v2.build import main

    monkeypatch.setenv("FEDREC_FOUNDATION_V2_DATA_DIR", str(tmp_path / "derived_v2"))
    assert main([]) == 0
    bundle = load_bundle_v2()
    split, lists = bundle.split, bundle.lists
    assert (split.num_users, split.num_items, split.num_train) == (6040, 3706, 988129)

    with open(_REPO_ROOT / "data" / "derived" / "split_manifest.json") as handle:
        original = json.load(handle)["test_item_per_user"]
    assert all(int(original[str(u)]) == int(split.test_item[u]) for u in range(6040))

    sizes = Counter(split.user_group)
    assert (sizes["sparse"], sizes["medium"], sizes["dense"]) == (809, 2322, 2909)

    assert lists.test_candidates.shape == (6040, 100) and lists.valid_candidates.shape == (6040, 100)
    assert bundle.index["contract_sha256"] == EXPECTED_CONTRACT_SHA256
    for candidates, positions, target in (
        (lists.test_candidates, lists.test_pos_index, split.test_item),
        (lists.valid_candidates, lists.valid_pos_index, split.valid_item),
    ):
        assert bool((np.diff(np.sort(candidates, axis=1), axis=1) > 0).all())  # 100 distinct items
        assert np.unique(positions).size >= 90                                 # the position varies
        assert np.array_equal(candidates[np.arange(6040), positions], target)
    for user in range(6040):
        seen = np.concatenate([split.train_items_of(user), [split.valid_item[user], split.test_item[user]]])
        assert np.isin(lists.test_candidates[user], seen).sum() == 1
        assert np.isin(lists.valid_candidates[user], seen).sum() == 1

    # Reference values of the pinned bundle (first and last user).
    assert (int(split.test_item[0]), int(split.valid_item[0])) == (47, 1727)
    assert lists.test_candidates[0][:6].tolist() == [1185, 1842, 2243, 622, 1418, 2239]
    assert (int(lists.test_pos_index[0]), int(lists.valid_pos_index[0])) == (47, 23)
    assert (int(split.test_item[6039]), int(split.valid_item[6039])) == (1131, 155)
    assert lists.valid_candidates[6039][:6].tolist() == [1223, 616, 3196, 312, 2987, 1126]
    assert (int(lists.test_pos_index[6039]), int(lists.valid_pos_index[6039])) == (3, 96)
    assert main([]) == 0  # a second build is a no-op, not an error
