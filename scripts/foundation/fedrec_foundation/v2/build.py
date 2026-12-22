"""Build the protocol v2 bundle: ``python -m fedrec_foundation.v2.build``.

Reads ``data/ml-1m`` and the id mapping of the original bundle
(``data/derived/mapping.json``), checks that every user's test item is the one
of the original split, and writes the bundle to :func:`derived_v2_dir`.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence, Tuple

import pandas as pd

from fedrec_foundation.hashing import compute_raw_data_hash, sha256_file
from fedrec_foundation.mapping import load_mapping
from fedrec_foundation.paths import data_derived, ml1m_dir
from fedrec_foundation.v2.bundle import (
    EXPECTED_CONTRACT_SHA256,
    _INDEX,
    _build_index,
    _split_meta,
    derived_v2_dir,
    publish_bundle_v2,
)
from fedrec_foundation.v2.candidates import build_eval_lists
from fedrec_foundation.v2.split import build_split_v2


def _load_ml1m(ml1m: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        ml1m / "ratings.dat", sep="::", engine="python", encoding="latin-1",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        ml1m / "movies.dat", sep="::", engine="python", encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )
    return ratings, movies


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Build and publish the bundle; return the process exit code.

    Raises
    ------
    RuntimeError
        If the original mapping or split manifest is missing, a test item
        differs from the original split, or the built bundle is not the pinned
        one (unless ``--allow-unpinned``).
    """
    parser = argparse.ArgumentParser(description="Build the protocol v2 bundle.")
    parser.add_argument(
        "--allow-unpinned", action="store_true",
        help="publish even if the contract differs from the pinned one (a new protocol version)",
    )
    args = parser.parse_args(argv)
    original = data_derived()
    mapping_path = original / "mapping.json"
    manifest_path = original / "split_manifest.json"
    for required in (mapping_path, manifest_path):
        if not required.exists():
            raise RuntimeError(f"{required} is missing; the original bundle must exist first")

    ml1m = ml1m_dir()
    ratings, movies = _load_ml1m(ml1m)
    mapping = load_mapping(str(mapping_path))
    split = build_split_v2(
        ratings, mapping, movies,
        mapping_sha256=sha256_file(mapping_path),
        raw_data_hash=compute_raw_data_hash(ml1m),
    )

    with open(manifest_path, "r") as handle:
        original_test = json.load(handle)["test_item_per_user"]
    differing = [
        user for user in range(split.num_users)
        if int(original_test.get(str(user), -1)) != int(split.test_item[user])
    ]
    if differing:
        raise RuntimeError(
            f"{len(differing)} user(s) have another test item than the original split "
            f"(first: user_idx {differing[0]})"
        )

    lists = build_eval_lists(split)
    contract = _build_index(split, lists, _split_meta(split))["contract_sha256"]
    if contract != EXPECTED_CONTRACT_SHA256 and not args.allow_unpinned:
        raise RuntimeError(
            f"the built bundle has contract {contract}, not the pinned {EXPECTED_CONTRACT_SHA256}; "
            "data, library versions or the builder changed. Nothing was written."
        )
    out_dir = derived_v2_dir()
    existed = (out_dir / _INDEX).exists()
    index = publish_bundle_v2(out_dir, mapping_path, split, lists)

    sizes = Counter(split.user_group)
    print(f"[build v2] {'unchanged' if existed else 'written'}: {out_dir}")
    print(f"[build v2] users {split.num_users}, items {split.num_items}, train rows {split.num_train}")
    print(f"[build v2] groups sparse/medium/dense = {sizes['sparse']}/{sizes['medium']}/{sizes['dense']}")
    print(f"[build v2] split_hash    = {index['split_hash']}")
    print(f"[build v2] contract_hash = {index['contract_sha256']}")
    print(f"[build v2] eval lists: seed {index['eval_list_seed']}, {index['num_eval_negatives']} negatives")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
