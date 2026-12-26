"""Seeded draws of protocol v2.

Every random quantity of a run derives from ``(run_seed, user, round)`` through
``fedrec_foundation.rng``. The three BPR-based methods start from the SAME
initial user vectors and item tables for a given run seed, so that a difference
between them cannot come from the initialisation.
"""
from __future__ import annotations

import math
from typing import Dict, Iterator, Tuple

import numpy as np
import torch

from fedrec_foundation.rng import np_rng, torch_gen

_BIAS_STD: float = 0.01


def initial_user_vector(run_seed: int, user: int, dim: int, num_users: int) -> torch.Tensor:
    """Initial vector of one user: uniform in ``[-b, b]``, ``b = sqrt(6 / (num_users + dim))``.

    ``b`` is the Xavier-uniform bound of a ``(num_users, dim)`` user table, so a
    private user vector starts at the scale of a row of a shared table.

    Parameters
    ----------
    run_seed : int
    user : int
        User index; the draw depends on ``(run_seed, user)`` only.
    dim : int
        Embedding dimension.
    num_users : int
        Number of users of the population (enters the bound only).

    Returns
    -------
    torch.Tensor
        float32, shape ``(dim,)``.
    """
    bound = math.sqrt(6.0 / (num_users + dim))
    generator = torch_gen(run_seed, user, -1, "model_init")
    return (torch.rand(dim, generator=generator) * 2.0 - 1.0) * bound


def initial_user_bias(run_seed: int, user: int) -> torch.Tensor:
    """Initial bias of one user: normal with standard deviation 0.01, shape ``(1,)``."""
    generator = torch_gen(run_seed, user, -2, "model_init")
    return torch.randn(1, generator=generator) * _BIAS_STD


def initial_item_tables(run_seed: int, num_items: int, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Initial item table and item bias of a run.

    Parameters
    ----------
    run_seed : int
    num_items : int
    dim : int

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Table ``(num_items, dim)``, uniform within the Xavier bound
        ``sqrt(6 / (num_items + dim))``, and bias ``(num_items, 1)``, normal
        with standard deviation 0.01. The table is drawn first.
    """
    bound = math.sqrt(6.0 / (num_items + dim))
    generator = torch_gen(run_seed, -1, -1, "model_init")
    table = (torch.rand(num_items, dim, generator=generator) * 2.0 - 1.0) * bound
    bias = torch.randn(num_items, 1, generator=generator) * _BIAS_STD
    return table, bias


def seed_torch(run_seed: int, user: int, round_num: int) -> int:
    """Seed torch's global generators for one client step and return the seed.

    Dropout and the default initialisation of ``torch.nn`` layers read the
    global generator and cannot be given one. Call this before building a
    private network (``round_num = -1``) and before a client's training.

    Parameters
    ----------
    run_seed : int
    user : int
        User index, ``-1`` for the server.
    round_num : int
        Round, ``-1`` for an initialisation.

    Returns
    -------
    int
        The seed passed to ``torch.manual_seed``.
    """
    seed = int(np_rng(run_seed, user, round_num, "model_init").integers(0, 2**63 - 1))
    torch.manual_seed(seed)
    return seed


class SeededBatches:
    """Batches of one user's training items, reshuffled at every pass.

    Stands in for a ``DataLoader(shuffle=True)`` whose order would otherwise
    come from the global generator. Every iteration draws a new permutation
    from ``rng``; the modules' training functions iterate once to collect the
    items and then once per local epoch.

    Parameters
    ----------
    user : int
        User index written into every batch.
    items : numpy.ndarray
        Training items of the user.
    batch_size : int
    rng : numpy.random.Generator
        Source of the permutations (``np_rng(run_seed, user, round, "dataloader")``).
    """

    def __init__(self, user: int, items: np.ndarray, batch_size: int, rng: np.random.Generator) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.user = int(user)
        self.items = np.asarray(items, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.rng = rng
        self.dataset_size = int(len(self.items))

    def __len__(self) -> int:
        return math.ceil(self.dataset_size / self.batch_size)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        order = self.rng.permutation(self.dataset_size)
        for start in range(0, self.dataset_size, self.batch_size):
            chunk = torch.from_numpy(self.items[order[start:start + self.batch_size]])
            yield {"user": torch.full((len(chunk),), self.user, dtype=torch.long), "item": chunk}
