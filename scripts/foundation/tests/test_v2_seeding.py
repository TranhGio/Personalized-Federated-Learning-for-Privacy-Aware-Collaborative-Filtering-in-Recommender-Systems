"""Protocol v2 seeding: every random draw of a run derives from (run seed, user, round)."""
from __future__ import annotations

import math

import numpy as np
import torch

from fedrec_foundation.rng import np_rng
from fedrec_foundation.v2.seeding import (
    SeededBatches,
    initial_item_tables,
    initial_user_bias,
    initial_user_vector,
    seed_torch,
)


def test_user_vector_depends_on_seed_and_user_only() -> None:
    first = initial_user_vector(42, 7, 64, 6040)
    assert first.shape == (64,) and first.dtype == torch.float32
    assert torch.equal(first, initial_user_vector(42, 7, 64, 6040))
    assert not torch.equal(first, initial_user_vector(42, 8, 64, 6040))
    assert not torch.equal(first, initial_user_vector(43, 7, 64, 6040))


def test_user_vector_has_the_scale_of_the_full_user_table() -> None:
    bound = math.sqrt(6.0 / (6040 + 64))
    stacked = torch.stack([initial_user_vector(42, u, 64, 6040) for u in range(300)])
    assert float(stacked.abs().max()) <= bound
    assert 0.45 * bound < float(stacked.abs().mean()) < 0.55 * bound  # uniform: mean abs = bound / 2


def test_user_bias_is_small_and_reproducible() -> None:
    biases = torch.cat([initial_user_bias(42, u) for u in range(2000)])
    assert biases.shape == (2000,)
    assert 0.008 < float(biases.std()) < 0.012
    assert torch.equal(initial_user_bias(42, 3), initial_user_bias(42, 3))


def test_item_tables_are_reproducible_per_seed() -> None:
    table, bias = initial_item_tables(42, 3706, 64)
    assert table.shape == (3706, 64) and bias.shape == (3706, 1)
    assert float(table.abs().max()) <= math.sqrt(6.0 / (3706 + 64))
    assert 0.008 < float(bias.std()) < 0.012
    again, bias_again = initial_item_tables(42, 3706, 64)
    assert torch.equal(table, again) and torch.equal(bias, bias_again)
    assert not torch.equal(table, initial_item_tables(43, 3706, 64)[0])


def test_seed_torch_makes_global_draws_reproducible() -> None:
    seed = seed_torch(42, 5, 3)
    first = torch.rand(3)
    assert seed_torch(42, 5, 3) == seed
    assert torch.equal(first, torch.rand(3))
    seed_torch(42, 5, 4)
    assert not torch.equal(first, torch.rand(3))


def test_torch_seeds_use_the_full_range() -> None:
    """A 31-bit seed makes two of 60,400 participations of a run share their dropout stream."""
    seeds = [seed_torch(42, user, 1) for user in range(50)]
    assert all(0 <= seed < 2**63 for seed in seeds)
    assert max(seeds) > 2**31


def test_batches_cover_every_item_once_per_epoch_and_reshuffle() -> None:
    items = np.arange(100, 110)
    batches = SeededBatches(user=4, items=items, batch_size=4, rng=np_rng(42, 4, 1, "dataloader"))
    assert len(batches) == 3 and batches.dataset_size == 10
    epochs = []
    for _ in range(2):
        seen = []
        for batch in batches:
            assert batch["user"].dtype == torch.long and batch["item"].dtype == torch.long
            assert set(batch["user"].tolist()) == {4}
            seen.extend(batch["item"].tolist())
        assert sorted(seen) == items.tolist()
        epochs.append(seen)
    assert epochs[0] != epochs[1]

    same = SeededBatches(user=4, items=items, batch_size=4, rng=np_rng(42, 4, 1, "dataloader"))
    assert [b["item"].tolist() for b in same] == [epochs[0][0:4], epochs[0][4:8], epochs[0][8:10]]


def test_batches_of_a_user_without_items_are_empty() -> None:
    batches = SeededBatches(user=1, items=np.array([], dtype=np.int64), batch_size=4, rng=np_rng(1, 1, 1, "dataloader"))
    assert len(batches) == 0 and list(batches) == []
