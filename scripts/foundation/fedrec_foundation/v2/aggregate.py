"""Aggregation rules of protocol v2.

All functions take the client updates in a fixed order (the caller passes them
in ascending user index) and accumulate in float64, so the result does not
depend on the order in which replies arrived.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch

WEIGHT_POLICIES: Tuple[str, ...] = ("uniform", "num_positives")


def client_weights(num_examples: Sequence[int], policy: str) -> np.ndarray:
    """Normalised aggregation weights of the sampled clients.

    Parameters
    ----------
    num_examples : Sequence[int]
        Number of training interactions of each client.
    policy : str
        ``"uniform"`` or ``"num_positives"`` (proportional to ``num_examples``).

    Returns
    -------
    numpy.ndarray
        float64, sums to 1.

    Raises
    ------
    ValueError
        On an unknown policy, no client, or a non-positive total.
    """
    if policy not in WEIGHT_POLICIES:
        raise ValueError(f"unknown weight policy {policy!r}; expected one of {WEIGHT_POLICIES}")
    if len(num_examples) == 0:
        raise ValueError("no client to weight")
    if policy == "uniform":
        raw = np.ones(len(num_examples), dtype=np.float64)
    else:
        raw = np.asarray(num_examples, dtype=np.float64)
    total = float(raw.sum())
    if total <= 0 or bool((raw < 0).any()):
        raise ValueError(f"client weights must be non-negative with a positive total, got {raw.tolist()}")
    return raw / total


def aggregate_mean(updates: Sequence[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
    """Weighted mean of the clients' tensors (plain FedAvg)."""
    total = torch.zeros_like(updates[0], dtype=torch.float64)
    for update, weight in zip(updates, weights):
        total += float(weight) * update.to(torch.float64)
    return total.to(updates[0].dtype)


def aggregate_rowwise(old: torch.Tensor, updates: Sequence[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
    """Average every row over the clients that changed it; keep the other rows.

    Plain averaging divides the update of a row by the number of sampled
    clients although only a few of them touched it. Here a row is the weighted
    mean of the copies that differ from ``old`` (weights renormalised over
    those clients); a row no client changed is returned bit-identical.

    Parameters
    ----------
    old : torch.Tensor
        The table that was sent to the clients.
    updates : Sequence[torch.Tensor]
        The clients' tables.
    weights : numpy.ndarray
        Client weights aligned with ``updates``.

    Returns
    -------
    torch.Tensor
        Same shape and dtype as ``old``.
    """
    rows = old.shape[0] if old.dim() > 0 else 1
    old_flat = old.to(torch.float64).reshape(rows, -1)
    numerator = torch.zeros_like(old_flat)
    denominator = torch.zeros(rows, dtype=torch.float64)
    for update, weight in zip(updates, weights):
        flat = update.to(torch.float64).reshape(rows, -1)
        changed = (flat != old_flat).any(dim=1)
        numerator[changed] += float(weight) * flat[changed]
        denominator[changed] += float(weight)
    out = old.clone().reshape(rows, -1)
    touched = denominator > 0
    out[touched] = (numerator[touched] / denominator[touched].unsqueeze(1)).to(old.dtype)
    return out.reshape(old.shape)


def aggregate_own_rows(
    old: torch.Tensor,
    rows: Sequence[Tuple[int, torch.Tensor]],
    weights: np.ndarray,
) -> torch.Tensor:
    """Plain weighted mean of full tables in which each client changed one row.

    Equivalent to :func:`aggregate_mean` over tables that equal ``old`` except
    for client ``k``'s row ``rows[k][0]``, without shipping the tables:
    ``new[u] = old[u] + w_k * (row_k - old[u])``.

    Parameters
    ----------
    old : torch.Tensor
        The table that was sent to the clients.
    rows : Sequence[Tuple[int, torch.Tensor]]
        ``(row index, the client's row)`` per client.
    weights : numpy.ndarray
        Client weights over ALL sampled clients, aligned with ``rows``.

    Returns
    -------
    torch.Tensor
        Same shape and dtype as ``old``.
    """
    old64 = old.to(torch.float64)
    out = old64.clone()
    for (index, row), weight in zip(rows, weights):
        out[index] += float(weight) * (row.to(torch.float64).reshape(old64[index].shape) - old64[index])
    return out.to(old.dtype)
