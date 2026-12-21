"""The ranking rule of protocol v2 and the per-user result table.

One rule for every method: the rank of the target among its candidate list is
one plus the number of candidates with a higher score, plus the number of
candidates with an equal score that stand earlier in the list. The target's
list position is random (``fedrec_foundation.v2.candidates``), so equal scores
are resolved by a fixed random tie-break: a model that gives every candidate
the same score reaches HR@10 of about 0.10, not 1.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PER_USER_COLUMNS: Tuple[str, ...] = (
    "user_idx",
    "user_group",
    "valid_rank",
    "valid_hr10",
    "valid_ndcg10",
    "test_rank",
    "test_hr10",
    "test_ndcg10",
)
VALID_ONLY_COLUMNS: Tuple[str, ...] = PER_USER_COLUMNS[:5]
_METRIC_COLUMNS: Tuple[str, ...] = ("valid_hr10", "valid_ndcg10", "test_hr10", "test_ndcg10")
_GROUPS: Tuple[str, ...] = ("sparse", "medium", "dense")


def rank_of_target(scores: np.ndarray, pos_index: int) -> int:
    """Return the 1-based rank of the target among its candidates.

    Parameters
    ----------
    scores : numpy.ndarray
        One score per candidate, in list order (1-D). Pass the score BEFORE any
        squashing (a logit, not a sigmoid output): a float32 sigmoid is exactly
        1.0 for logits above about 17, which would create ties that the model
        does not have.
    pos_index : int
        Position of the target in the list.

    Returns
    -------
    int
        ``1 + #(score > target) + #(score == target at an earlier position)``.

    Raises
    ------
    ValueError
        If ``scores`` is not 1-D, ``pos_index`` is out of range, or any score
        is NaN or infinite (a comparison with NaN is false and would rank the
        target first).
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {values.shape}")
    if not 0 <= int(pos_index) < len(values):
        raise ValueError(f"pos_index {pos_index} out of range for {len(values)} candidates")
    if not bool(np.isfinite(values).all()):
        raise ValueError("scores must be finite; found NaN or infinity")
    target = values[int(pos_index)]
    higher = int((values > target).sum())
    tied_before = int((values[: int(pos_index)] == target).sum())
    return 1 + higher + tied_before


def hit_at_k(rank: int, k: int = 10) -> float:
    """Return 1.0 if ``rank <= k`` else 0.0."""
    return 1.0 if rank <= k else 0.0


def ndcg_at_k(rank: int, k: int = 10) -> float:
    """Return ``1 / log2(rank + 1)`` if ``rank <= k`` else 0.0 (one relevant item)."""
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def per_user_frame(
    user_idx: Sequence[int],
    user_group_by_user: Sequence[str],
    valid_rank: Sequence[int],
    test_rank: Optional[Sequence[int]],
    num_users: int,
) -> pd.DataFrame:
    """Build the per-user result table of a model or reference.

    The rows may arrive in any order (client replies do); the table is sorted
    by user and must cover every user exactly once, so that tables of different
    methods and seeds pair row by row.

    Parameters
    ----------
    user_idx : Sequence[int]
        The user of each input row.
    user_group_by_user : Sequence[str]
        Group of user ``u`` at position ``u`` (length ``num_users``).
    valid_rank : Sequence[int]
        Rank of the validation item, aligned with ``user_idx``.
    test_rank : Optional[Sequence[int]]
        Rank of the test item, aligned with ``user_idx``; None for a
        validation-only table (tuning must never see the test item).
    num_users : int
        Number of users of the bundle.

    Returns
    -------
    pandas.DataFrame
        Columns ``PER_USER_COLUMNS`` (``VALID_ONLY_COLUMNS`` without test
        ranks), one row per user, ascending ``user_idx``.

    Raises
    ------
    ValueError
        If the inputs differ in length or ``user_idx`` does not hold every
        user exactly once.
    """
    users = np.asarray(list(user_idx), dtype=np.int64)
    if len(users) != len(valid_rank) or (test_rank is not None and len(users) != len(test_rank)):
        raise ValueError("user_idx, valid_rank and test_rank must have the same length")
    if len(user_group_by_user) != num_users:
        raise ValueError(f"user_group_by_user must have {num_users} entries, got {len(user_group_by_user)}")
    if len(users) != num_users or not np.array_equal(np.sort(users), np.arange(num_users)):
        raise ValueError(
            f"the table needs every user exactly once: got {len(users)} rows, "
            f"{len(np.unique(users))} distinct users, for {num_users} users"
        )
    order = np.argsort(users, kind="stable")
    valid = [int(valid_rank[i]) for i in order]
    columns: Dict[str, Any] = {
        "user_idx": np.arange(num_users, dtype=np.int64),
        "user_group": [user_group_by_user[u] for u in range(num_users)],
        "valid_rank": valid,
        "valid_hr10": [hit_at_k(r) for r in valid],
        "valid_ndcg10": [ndcg_at_k(r) for r in valid],
    }
    if test_rank is None:
        return pd.DataFrame(columns)[list(VALID_ONLY_COLUMNS)]
    test = [int(test_rank[i]) for i in order]
    columns.update({
        "test_rank": test,
        "test_hr10": [hit_at_k(r) for r in test],
        "test_ndcg10": [ndcg_at_k(r) for r in test],
    })
    return pd.DataFrame(columns)[list(PER_USER_COLUMNS)]


def write_per_user_csv(
    path: Union[str, Path],
    frame: pd.DataFrame,
    bundle_contract: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a per-user table and, next to it, the bundle it was scored on.

    Parameters
    ----------
    path : str or Path
        CSV path. A sidecar ``<path>.meta.json`` is written with the contract
        hash of the bundle, the number of users and the columns.
    frame : pandas.DataFrame
        Output of :func:`per_user_frame`.
    bundle_contract : str
        ``contract_sha256`` of the bundle whose lists were ranked.
    extra : Optional[Dict[str, Any]]
        Identity of what produced the table (method, seed, configuration,
        code hash), stored in the sidecar so that a copied table stays traceable.

    Returns
    -------
    Path
        The CSV path.
    """
    path = Path(path)
    if tuple(frame.columns) not in (PER_USER_COLUMNS, VALID_ONLY_COLUMNS):
        raise ValueError(f"unexpected columns {list(frame.columns)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    meta: Dict[str, Any] = dict(extra or {})
    meta.update({"bundle_contract": bundle_contract, "num_users": int(len(frame)), "columns": list(frame.columns)})
    with open(str(path) + ".meta.json", "w") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    return path


def read_per_user_csv(path: Union[str, Path]) -> Tuple[pd.DataFrame, str]:
    """Read a per-user table together with the contract of its bundle.

    Tables scored on different bundles must not be paired; callers compare the
    returned contracts.

    Raises
    ------
    RuntimeError
        If the sidecar ``<path>.meta.json`` is missing.
    """
    path = Path(path)
    meta_path = Path(str(path) + ".meta.json")
    if not meta_path.exists():
        raise RuntimeError(f"{meta_path.name} is missing: the bundle of {path} is unknown")
    with open(meta_path, "r") as handle:
        meta = json.load(handle)
    return pd.read_csv(path), str(meta["bundle_contract"])


def summarise(frame: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Average the per-user table overall and by user group.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`per_user_frame`.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Keys ``overall``, ``sparse``, ``medium``, ``dense``; each holds ``n``
        and the mean of the metric columns the table has (``valid_*`` and, if
        present, ``test_*``; NaN for an empty group).
    """
    summary: Dict[str, Dict[str, float]] = {}
    parts = [("overall", frame)] + [(g, frame[frame["user_group"] == g]) for g in _GROUPS]
    for name, part in parts:
        row: Dict[str, float] = {"n": int(len(part))}
        for column in (c for c in _METRIC_COLUMNS if c in frame.columns):
            row[column] = float(part[column].mean()) if len(part) > 0 else float("nan")
        summary[name] = row
    return summary
