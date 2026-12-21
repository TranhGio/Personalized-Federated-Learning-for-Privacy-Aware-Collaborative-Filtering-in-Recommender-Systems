"""Protocol v2 aggregation rules."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fedrec_foundation.v2.aggregate import (
    aggregate_mean,
    aggregate_own_rows,
    aggregate_rowwise,
    client_weights,
)


def test_client_weights_for_both_policies() -> None:
    assert client_weights([10, 30, 60], "uniform").tolist() == pytest.approx([1 / 3] * 3)
    assert client_weights([10, 30, 60], "num_positives").tolist() == pytest.approx([0.1, 0.3, 0.6])
    assert client_weights([10, 30, 60], "num_positives").dtype == np.float64


def test_client_weights_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="policy"):
        client_weights([1, 2], "num_training_examples")
    with pytest.raises(ValueError):
        client_weights([0, 0], "num_positives")
    with pytest.raises(ValueError):
        client_weights([], "uniform")


def test_mean_is_the_weighted_average() -> None:
    a, b = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 6.0]])
    out = aggregate_mean([a, b], np.array([0.25, 0.75]))
    assert out.dtype == torch.float32
    assert torch.allclose(out, torch.tensor([[2.5, 5.0]]))


def test_rowwise_averages_only_the_clients_that_changed_a_row() -> None:
    torch.manual_seed(0)
    old = torch.randn(5, 3)
    one, two, three = old.clone(), old.clone(), old.clone()
    one[0] += 1.0                    # row 0: client one only
    two[1] += 2.0; three[1] -= 4.0   # row 1: clients two and three
    weights = np.array([0.2, 0.3, 0.5])
    out = aggregate_rowwise(old, [one, two, three], weights)
    assert torch.equal(out[0], one[0])
    assert torch.allclose(out[1], (0.3 * two[1] + 0.5 * three[1]) / 0.8)
    assert torch.equal(out[2:], old[2:])       # untouched rows: bit-identical


def test_rowwise_detects_the_smallest_change() -> None:
    """Change detection is exact inequality: a tolerance would drop small but real updates."""
    old = torch.ones(3, 2)
    client = old.clone()
    client[1, 0] = torch.nextafter(old[1, 0], torch.tensor(2.0))   # one ulp
    out = aggregate_rowwise(old, [client, old.clone()], np.array([0.1, 0.9]))
    assert torch.equal(out[1], client[1]) and torch.equal(out[0], old[0])


def test_own_rows_equal_the_mean_of_full_tables() -> None:
    torch.manual_seed(1)
    old = torch.randn(12, 4)
    users = [3, 7, 7, 0, 11]                    # two clients share row 7
    weights = client_weights([5, 10, 20, 40, 25], "num_positives")
    rows, full = [], []
    for user in users:
        table = old.clone()
        table[user] = table[user] + torch.randn(4)
        rows.append((user, table[user].clone()))
        full.append(table)
    assert torch.allclose(aggregate_own_rows(old, rows, weights), aggregate_mean(full, weights), atol=1e-7)


def test_results_do_not_depend_on_the_client_order() -> None:
    torch.manual_seed(2)
    old = torch.randn(6, 3)
    updates = []
    for k in range(4):
        table = old.clone(); table[k] += torch.randn(3); table[5] += torch.randn(3)
        updates.append(table)
    weights = client_weights([3, 1, 4, 1], "num_positives")
    order = [2, 0, 3, 1]
    shuffled, shuffled_w = [updates[i] for i in order], weights[order]
    assert torch.equal(aggregate_mean(updates, weights), aggregate_mean(shuffled, shuffled_w)) or torch.allclose(
        aggregate_mean(updates, weights), aggregate_mean(shuffled, shuffled_w), atol=1e-7)
    assert torch.allclose(aggregate_rowwise(old, updates, weights), aggregate_rowwise(old, shuffled, shuffled_w), atol=1e-7)
    rows = [(k, updates[k][k]) for k in range(4)]
    assert torch.allclose(
        aggregate_own_rows(old, rows, weights), aggregate_own_rows(old, [rows[i] for i in order], shuffled_w), atol=1e-7)


def test_one_dimensional_and_scalar_tensors_are_supported() -> None:
    old = torch.tensor([1.0])
    out = aggregate_mean([torch.tensor([2.0]), torch.tensor([4.0])], np.array([0.5, 0.5]))
    assert torch.allclose(out, torch.tensor([3.0]))
    unchanged = aggregate_rowwise(old, [old.clone(), old.clone()], np.array([0.5, 0.5]))
    assert torch.equal(unchanged, old)
