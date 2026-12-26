"""Fixed evaluation lists of protocol v2.

Every user gets one list for the test item and one for the validation item:
the target plus ``num_negatives`` items the user never interacted with. The
lists are drawn once from a constant seed, so every method, run seed and round
ranks the same candidates and per-user scores can be paired.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fedrec_foundation.rng import np_rng
from fedrec_foundation.v2.split import SplitV2

EVAL_LIST_SEED: int = 20261215
NUM_EVAL_NEGATIVES: int = 99


@dataclass
class EvalLists:
    """Candidate lists for the test and the validation item of every user.

    Attributes
    ----------
    test_candidates, valid_candidates : numpy.ndarray
        int32, shape ``(num_users, num_negatives + 1)``: the negatives with the
        target inserted at a random position.
    test_pos_index, valid_pos_index : numpy.ndarray
        int16, shape ``(num_users,)``: the position of the target in its row.
        Because the position is random, breaking score ties by list position
        is a (fixed) random tie-break.
    seed : int
        The seed the lists were drawn from.
    """

    test_candidates: np.ndarray
    test_pos_index: np.ndarray
    valid_candidates: np.ndarray
    valid_pos_index: np.ndarray
    seed: int


def build_eval_lists(
    split: SplitV2,
    seed: int = EVAL_LIST_SEED,
    num_negatives: int = NUM_EVAL_NEGATIVES,
) -> EvalLists:
    """Draw the evaluation lists of every user.

    For user ``u`` one generator ``np_rng(seed, u, 0, "eval_neg")`` is used in
    this order: the test negatives, the validation negatives, the position of
    the test item, the position of the validation item. Negatives are drawn
    without replacement from the ascending array of items that are neither
    training items of ``u`` nor its validation or test item, so the lists of
    one user do not depend on any other user.

    Parameters
    ----------
    split : SplitV2
    seed : int
        Constant of the protocol; not a run seed.
    num_negatives : int
        Negatives per list.

    Returns
    -------
    EvalLists

    Raises
    ------
    ValueError
        If a user has fewer than ``num_negatives`` unseen items.
    """
    width = num_negatives + 1
    test_candidates = np.empty((split.num_users, width), dtype=np.int32)
    valid_candidates = np.empty((split.num_users, width), dtype=np.int32)
    test_pos_index = np.empty(split.num_users, dtype=np.int16)
    valid_pos_index = np.empty(split.num_users, dtype=np.int16)
    all_items = np.arange(split.num_items, dtype=np.int32)

    for user in range(split.num_users):
        unseen = np.ones(split.num_items, dtype=bool)
        unseen[split.train_items_of(user)] = False
        unseen[int(split.valid_item[user])] = False
        unseen[int(split.test_item[user])] = False
        pool = all_items[unseen]
        if len(pool) < num_negatives:
            raise ValueError(
                f"user_idx {user} has only {len(pool)} unseen items; "
                f"{num_negatives} negatives are needed"
            )
        rng = np_rng(seed, user, 0, "eval_neg")
        test_negatives = rng.choice(pool, size=num_negatives, replace=False)
        valid_negatives = rng.choice(pool, size=num_negatives, replace=False)
        test_pos = int(rng.integers(0, width))
        valid_pos = int(rng.integers(0, width))
        test_candidates[user] = np.insert(test_negatives, test_pos, split.test_item[user])
        valid_candidates[user] = np.insert(valid_negatives, valid_pos, split.valid_item[user])
        test_pos_index[user] = test_pos
        valid_pos_index[user] = valid_pos

    return EvalLists(
        test_candidates=test_candidates,
        test_pos_index=test_pos_index,
        valid_candidates=valid_candidates,
        valid_pos_index=valid_pos_index,
        seed=int(seed),
    )
