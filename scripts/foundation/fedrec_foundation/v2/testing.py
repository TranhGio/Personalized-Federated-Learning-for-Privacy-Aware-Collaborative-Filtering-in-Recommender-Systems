"""Small synthetic bundles for tests and smoke runs (never for results)."""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from fedrec_foundation.mapping import CanonicalMapping
from fedrec_foundation.v2.bundle import BundleV2
from fedrec_foundation.v2.candidates import build_eval_lists
from fedrec_foundation.v2.split import build_split_v2

SYNTHETIC_CONTRACT = "synthetic"


def synthetic_frames(num_users: int, num_items: int, per_user: int) -> Tuple[pd.DataFrame, pd.DataFrame, CanonicalMapping]:
    """Ratings, movies and mapping of a deterministic toy population.

    User ``u`` (raw id ``u + 1``) rates ``per_user`` distinct items
    ``(7 * u + 3 * j) % num_items + 1`` at times ``j``.
    """
    if 3 * per_user > num_items:
        raise ValueError("need 3 * per_user <= num_items for distinct items per user")
    rows: List[Tuple[int, int, int, int]] = [
        (u + 1, (7 * u + 3 * j) % num_items + 1, 3 + (u + j) % 3, j)
        for u in range(num_users) for j in range(per_user)
    ]
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({
        "movie_id": list(range(1, num_items + 1)),
        "title": [f"m{i}" for i in range(1, num_items + 1)],
        "genres": ["Drama|Comedy" if i % 2 else "Action" for i in range(1, num_items + 1)],
    })
    mapping = CanonicalMapping(
        user2idx={u + 1: u for u in range(num_users)},
        item2idx={i + 1: i for i in range(num_items)},
        num_users=num_users,
        num_items=num_items,
    )
    return ratings, movies, mapping


def synthetic_bundle(num_users: int = 40, num_items: int = 60, per_user: int = 6, num_negatives: int = 9) -> BundleV2:
    """Build an in-memory bundle of a toy population (contract ``"synthetic"``)."""
    ratings, movies, mapping = synthetic_frames(num_users, num_items, per_user)
    split = build_split_v2(ratings, mapping, movies, mapping_sha256="synthetic", raw_data_hash="synthetic")
    lists = build_eval_lists(split, num_negatives=num_negatives)
    return BundleV2(split=split, lists=lists, index={"contract_sha256": SYNTHETIC_CONTRACT})


def publish_synthetic_bundle(
    out_dir, num_users: int = 40, num_items: int = 60, per_user: int = 6, num_negatives: int = 9
):
    """Write a toy bundle to ``out_dir`` and return its index (load it with ``expected_contract=None``)."""
    from pathlib import Path

    from fedrec_foundation.hashing import sha256_file
    from fedrec_foundation.mapping import save_mapping
    from fedrec_foundation.v2.bundle import publish_bundle_v2

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ratings, movies, mapping = synthetic_frames(num_users, num_items, per_user)
    source = out_dir / "_source_mapping.json"
    save_mapping(mapping, str(source))
    split = build_split_v2(ratings, mapping, movies, mapping_sha256=sha256_file(source), raw_data_hash="synthetic")
    lists = build_eval_lists(split, num_negatives=num_negatives)
    index = publish_bundle_v2(out_dir, source, split, lists)
    source.unlink()
    return index
