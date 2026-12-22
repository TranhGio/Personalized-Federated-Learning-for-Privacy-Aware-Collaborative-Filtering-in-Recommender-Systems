"""The protocol v2 bundle on disk.

Files of a bundle directory:

- ``mapping.json``    byte copy of the id mapping the split was built from
- ``split_v2.npz``    ``test_item``, ``valid_item``, ``train_items``, ``train_indptr``
- ``split_v2.json``   scalars, fingerprints, user groups, per-user training statistics
- ``eval_lists.npz``  ``test_candidates``, ``test_pos_index``, ``valid_candidates``, ``valid_pos_index``
- ``index_v2.json``   written last: content hashes and the contract hash

Hashes are taken over array contents and over the canonical JSON of the
metadata, not over file bytes, so they do not depend on archive metadata.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from fedrec_foundation.atomic import atomic_write_json
from fedrec_foundation.hashing import sha256_file
from fedrec_foundation.paths import repo_root
from fedrec_foundation.split import PerUserStats
from fedrec_foundation.user_groups import BUCKET_SEMANTICS, USER_GROUP_BOUNDARIES
from fedrec_foundation.v2.candidates import EvalLists
from fedrec_foundation.v2.split import SplitV2

BUNDLE_V2_SCHEMA_VERSION: int = 1
# The bundle of the campaign (built from data/ml-1m on 2026-12-15). Tuning runs and final
# runs must rank the same lists, so a directory holding any other bundle is refused.
EXPECTED_CONTRACT_SHA256: str = "84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd"
_ENV_OVERRIDE = "FEDREC_FOUNDATION_V2_DATA_DIR"
_INDEX = "index_v2.json"
_SPLIT_ARRAYS = ("test_item", "valid_item", "train_items", "train_indptr")
_LIST_ARRAYS = ("test_candidates", "test_pos_index", "valid_candidates", "valid_pos_index")
_FILES = ("mapping.json", "split_v2.npz", "split_v2.json", "eval_lists.npz")


@dataclass
class BundleV2:
    """A loaded protocol v2 bundle.

    Attributes
    ----------
    split : SplitV2
    lists : EvalLists
    index : Dict[str, Any]
        Content of ``index_v2.json`` (hashes, seed, schema version).
    """

    split: SplitV2
    lists: EvalLists
    index: Dict[str, Any]


def derived_v2_dir() -> Path:
    """Return the bundle directory: ``$FEDREC_FOUNDATION_V2_DATA_DIR`` or ``<repo>/data/derived_v2``."""
    override = os.environ.get(_ENV_OVERRIDE, "")
    if override:
        return Path(override)
    return repo_root() / "data" / "derived_v2"


def array_sha256(array: np.ndarray) -> str:
    """sha256 over the dtype, the shape and the C-order bytes of an array."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii") + b";")
    digest.update(",".join(str(n) for n in contiguous.shape).encode("ascii") + b";")
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_meta(split: SplitV2) -> Dict[str, Any]:
    return {
        "schema_version": int(split.schema_version),
        "raw_data_hash": split.raw_data_hash,
        "mapping_sha256": split.mapping_sha256,
        "split_hash": split.split_hash,
        "num_users": int(split.num_users),
        "num_items": int(split.num_items),
        "num_train": int(split.num_train),
        "user_group": list(split.user_group),
        "user_group_basis": (
            "interactions_without_test_item (= number of training items + 1); the definition of "
            "the original split, so the groups hold the same users"
        ),
        "bucket_boundaries": list(USER_GROUP_BOUNDARIES),
        "bucket_semantics": BUCKET_SEMANTICS,
        "train_user_stats": {
            str(user): asdict(stats) for user, stats in sorted(split.train_user_stats.items())
        },
    }


def _build_index(split: SplitV2, lists: EvalLists, split_meta: Dict[str, Any]) -> Dict[str, Any]:
    arrays = {name: array_sha256(getattr(split, name)) for name in _SPLIT_ARRAYS}
    arrays.update({name: array_sha256(getattr(lists, name)) for name in _LIST_ARRAYS})
    index: Dict[str, Any] = {
        "schema_version": BUNDLE_V2_SCHEMA_VERSION,
        "split_hash": split.split_hash,
        "raw_data_hash": split.raw_data_hash,
        "mapping_sha256": split.mapping_sha256,
        "eval_list_seed": int(lists.seed),
        "num_eval_negatives": int(lists.test_candidates.shape[1] - 1),
        "arrays": arrays,
        "split_meta_sha256": _canonical_sha256(split_meta),
    }
    index["contract_sha256"] = _canonical_sha256(index)
    return index


def _save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def publish_bundle_v2(
    out_dir: Path,
    mapping_path: Path,
    split: SplitV2,
    lists: EvalLists,
) -> Dict[str, Any]:
    """Write a bundle; the index is written last.

    Parameters
    ----------
    out_dir : Path
        Bundle directory (created if absent).
    mapping_path : Path
        The ``mapping.json`` the split was built from; copied byte for byte.
    split : SplitV2
    lists : EvalLists

    Returns
    -------
    Dict[str, Any]
        The index. If ``out_dir`` already holds the same bundle, nothing is
        written and the existing index is returned.

    Raises
    ------
    ValueError
        If ``mapping_path`` does not hash to ``split.mapping_sha256``, or
        ``out_dir`` holds a different bundle (it is never overwritten).
    """
    out_dir = Path(out_dir)
    mapping_path = Path(mapping_path)
    if sha256_file(mapping_path) != split.mapping_sha256:
        raise ValueError(f"{mapping_path} is not the mapping the split was built from")

    split_meta = _split_meta(split)
    index = _build_index(split, lists, split_meta)
    index_path = out_dir / _INDEX
    if index_path.exists():
        with open(index_path, "r") as handle:
            existing = json.load(handle)
        if existing.get("contract_sha256") == index["contract_sha256"]:
            return existing
        raise ValueError(
            f"{out_dir} holds a different bundle (contract "
            f"{str(existing.get('contract_sha256'))[:12]} against {index['contract_sha256'][:12]}); "
            "results computed with it would no longer be reproducible. Publish to another directory."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(mapping_path, out_dir / "mapping.json")
    _save_npz(out_dir / "split_v2.npz", {name: getattr(split, name) for name in _SPLIT_ARRAYS})
    atomic_write_json(str(out_dir / "split_v2.json"), split_meta)
    _save_npz(out_dir / "eval_lists.npz", {name: getattr(lists, name) for name in _LIST_ARRAYS})
    atomic_write_json(str(index_path), index)
    return index


def load_bundle_v2(
    out_dir: Optional[Path] = None,
    verify: bool = True,
    expected_contract: Optional[str] = EXPECTED_CONTRACT_SHA256,
) -> BundleV2:
    """Load a bundle and, by default, check it against its index and against the pinned contract.

    Parameters
    ----------
    out_dir : Optional[Path]
        Bundle directory; :func:`derived_v2_dir` if None.
    verify : bool
        Recompute the content hashes and compare them with the index.
    expected_contract : Optional[str]
        Contract hash the bundle must have; the campaign's pinned bundle by
        default. Pass None only for a bundle that is deliberately another one
        (tests, a future protocol version).

    Returns
    -------
    BundleV2

    Raises
    ------
    RuntimeError
        If a file is missing, the contract is not the expected one, or (with
        ``verify``) a hash differs from the index.
    """
    out_dir = Path(out_dir) if out_dir is not None else derived_v2_dir()
    index_path = out_dir / _INDEX
    if not index_path.exists():
        raise RuntimeError(f"bundle incomplete: {index_path} is missing (index_v2.json is written last)")
    for name in _FILES:
        if not (out_dir / name).exists():
            raise RuntimeError(f"bundle incomplete: {out_dir / name} is missing")
    with open(index_path, "r") as handle:
        index = json.load(handle)
    if expected_contract is not None and index.get("contract_sha256") != expected_contract:
        raise RuntimeError(
            f"{out_dir} is not the pinned protocol bundle: contract "
            f"{str(index.get('contract_sha256'))[:12]} against {expected_contract[:12]}"
        )
    with open(out_dir / "split_v2.json", "r") as handle:
        meta = json.load(handle)
    with np.load(out_dir / "split_v2.npz", allow_pickle=False) as stored:
        split_arrays = {name: stored[name] for name in _SPLIT_ARRAYS}
    with np.load(out_dir / "eval_lists.npz", allow_pickle=False) as stored:
        list_arrays = {name: stored[name] for name in _LIST_ARRAYS}

    if verify:
        for name, array in list(split_arrays.items()) + list(list_arrays.items()):
            if array_sha256(array) != index["arrays"].get(name):
                raise RuntimeError(f"bundle corrupted: array {name} does not match index_v2.json")
        if _canonical_sha256(meta) != index["split_meta_sha256"]:
            raise RuntimeError("bundle corrupted: split_v2.json does not match index_v2.json")
        if sha256_file(out_dir / "mapping.json") != index["mapping_sha256"]:
            raise RuntimeError("bundle corrupted: mapping.json does not match index_v2.json")
        body = {key: value for key, value in index.items() if key != "contract_sha256"}
        if _canonical_sha256(body) != index["contract_sha256"]:
            raise RuntimeError("bundle corrupted: contract hash does not match index_v2.json")

    split = SplitV2(
        schema_version=int(meta["schema_version"]),
        raw_data_hash=meta["raw_data_hash"],
        mapping_sha256=meta["mapping_sha256"],
        split_hash=meta["split_hash"],
        num_users=int(meta["num_users"]),
        num_items=int(meta["num_items"]),
        num_train=int(meta["num_train"]),
        user_group=list(meta["user_group"]),
        train_user_stats={
            int(user): PerUserStats(**stats) for user, stats in meta["train_user_stats"].items()
        },
        **split_arrays,
    )
    lists = EvalLists(seed=int(index["eval_list_seed"]), **list_arrays)
    return BundleV2(split=split, lists=lists, index=index)
