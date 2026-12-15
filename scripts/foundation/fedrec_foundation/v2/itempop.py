"""Item-popularity reference under protocol v2: ``python -m fedrec_foundation.v2.itempop``.

Every candidate is scored by the number of users who have it among their
training items (validation and test items are not counted). The reference has
no parameters and no seed; it is the floor every trained method is compared to.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, load_bundle_v2
from fedrec_foundation.v2.candidates import EvalLists
from fedrec_foundation.v2.ranking import (
    per_user_frame,
    rank_of_target,
    summarise,
    write_per_user_csv,
)
from fedrec_foundation.v2.split import SplitV2


def item_popularity(split: SplitV2) -> np.ndarray:
    """Count, for every item, the users who have it among their training items.

    Parameters
    ----------
    split : SplitV2

    Returns
    -------
    numpy.ndarray
        int64, shape ``(num_items,)``.
    """
    return np.bincount(split.train_items, minlength=split.num_items).astype(np.int64)


def itempop_ranks(split: SplitV2, lists: EvalLists) -> Tuple[np.ndarray, np.ndarray]:
    """Rank every user's validation and test item by training popularity.

    Parameters
    ----------
    split : SplitV2
    lists : EvalLists

    Returns
    -------
    Tuple[numpy.ndarray, numpy.ndarray]
        Validation ranks and test ranks, int64, shape ``(num_users,)``.
    """
    popularity = item_popularity(split).astype(np.float64)
    valid_ranks = np.empty(split.num_users, dtype=np.int64)
    test_ranks = np.empty(split.num_users, dtype=np.int64)
    for user in range(split.num_users):
        valid_ranks[user] = rank_of_target(
            popularity[lists.valid_candidates[user]], int(lists.valid_pos_index[user])
        )
        test_ranks[user] = rank_of_target(
            popularity[lists.test_candidates[user]], int(lists.test_pos_index[user])
        )
    return valid_ranks, test_ranks


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the reference's scores; with ``--out`` also write the per-user table."""
    parser = argparse.ArgumentParser(description="Item-popularity reference under protocol v2.")
    parser.add_argument("--bundle", type=Path, default=None, help="bundle directory (default: data/derived_v2)")
    parser.add_argument("--out", type=Path, default=None, help="write the per-user table to this CSV")
    parser.add_argument(
        "--unpinned", action="store_true",
        help="accept a bundle other than the campaign's pinned one (tests, another protocol version)",
    )
    args = parser.parse_args(argv)

    bundle = load_bundle_v2(
        args.bundle, expected_contract=None if args.unpinned else EXPECTED_CONTRACT_SHA256
    )
    split = bundle.split
    valid_ranks, test_ranks = itempop_ranks(split, bundle.lists)
    frame = per_user_frame(
        np.arange(split.num_users), split.user_group, valid_ranks, test_ranks, split.num_users
    )

    print(f"# ItemPop, bundle contract {bundle.index['contract_sha256'][:12]}")
    print(f"{'group':8s} {'n':>5s} {'valid_hr10':>11s} {'valid_ndcg10':>13s} {'test_hr10':>10s} {'test_ndcg10':>12s}")
    for group, row in summarise(frame).items():
        print(
            f"{group:8s} {int(row['n']):5d} {row['valid_hr10']:11.4f} {row['valid_ndcg10']:13.4f} "
            f"{row['test_hr10']:10.4f} {row['test_ndcg10']:12.4f}"
        )
    if args.out is not None:
        write_per_user_csv(args.out, frame, bundle.index["contract_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
