"""Row-sparse weight decay: only what received a task gradient is decayed.

The defect these tests guard against: ``optim.Adam(..., weight_decay=wd)`` adds
``wd * w`` to the gradient of every row of an embedding table, and Adam's first
step normalises it, so a row the client never used moves by about one learning
rate toward zero.
"""
from __future__ import annotations

from typing import Dict

import pytest
import torch
from torch import nn

from fedrec_foundation.sparse_decay import (
    apply_row_sparse_weight_decay,
    read_legacy_dense_weight_decay,
)

USED = [1, 4]
UNUSED = [0, 2, 3, 5]
DECAY = 0.5


class _Toy(nn.Module):
    """One embedding table, one dense layer, one parameter with a zero gradient."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.table = nn.Embedding(6, 3)
        self.dense = nn.Linear(3, 1)
        self.unused = nn.Parameter(torch.ones(1))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.dense(self.table(idx)).sum() + 0.0 * self.unused.sum()


def _backward(model: _Toy) -> Dict[str, torch.Tensor]:
    """Backpropagate a loss that uses rows ``USED`` only; return copies of the gradients."""
    model.zero_grad()
    model(torch.tensor(USED)).backward()
    return {
        name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None
    }


def test_only_rows_with_gradient_receive_decay() -> None:
    model = _Toy()
    grads = _backward(model)
    apply_row_sparse_weight_decay(model, DECAY)
    w = model.table.weight.detach()
    assert torch.equal(model.table.weight.grad[UNUSED], torch.zeros(len(UNUSED), 3))
    assert torch.allclose(
        model.table.weight.grad[USED], grads["table.weight"][USED] + DECAY * w[USED]
    )


def test_dense_parameters_receive_full_decay() -> None:
    model = _Toy()
    grads = _backward(model)
    apply_row_sparse_weight_decay(model, DECAY)
    assert torch.allclose(
        model.dense.weight.grad, grads["dense.weight"] + DECAY * model.dense.weight.detach()
    )
    assert torch.allclose(
        model.dense.bias.grad, grads["dense.bias"] + DECAY * model.dense.bias.detach()
    )


def test_parameter_with_zero_gradient_is_not_decayed() -> None:
    model = _Toy()
    _backward(model)
    apply_row_sparse_weight_decay(model, DECAY)
    assert torch.equal(model.unused.grad, torch.zeros(1))


def test_parameter_without_gradient_is_skipped() -> None:
    model = _Toy()
    model.unused.requires_grad_(False)
    _backward(model)
    apply_row_sparse_weight_decay(model, DECAY)
    assert model.unused.grad is None


def test_zero_weight_decay_changes_nothing() -> None:
    model = _Toy()
    grads = _backward(model)
    apply_row_sparse_weight_decay(model, 0.0)
    for name, p in model.named_parameters():
        assert torch.equal(p.grad, grads[name]), name


def test_negative_weight_decay_raises() -> None:
    model = _Toy()
    _backward(model)
    with pytest.raises(ValueError):
        apply_row_sparse_weight_decay(model, -1e-5)


def test_fresh_adam_step_leaves_unused_rows_identical() -> None:
    model = _Toy()
    before = model.table.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1, weight_decay=0.0)
    _backward(model)
    apply_row_sparse_weight_decay(model, DECAY)
    optimizer.step()
    after = model.table.weight.detach()
    assert torch.equal(after[UNUSED], before[UNUSED])
    assert not torch.equal(after[USED], before[USED])


def test_dense_adam_weight_decay_moves_every_row() -> None:
    """The behaviour the helper replaces, kept as a record of the defect."""
    model = _Toy()
    before = model.table.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1, weight_decay=DECAY)
    _backward(model)
    optimizer.step()
    moved = (model.table.weight.detach() != before).any(dim=1)
    assert bool(moved.all())


def test_flag_reader_defaults_to_false_and_returns_booleans() -> None:
    assert read_legacy_dense_weight_decay({}) is False
    assert read_legacy_dense_weight_decay({"legacy-dense-weight-decay": True}) is True
    assert read_legacy_dense_weight_decay({"legacy-dense-weight-decay": False}) is False


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_flag_reader_rejects_everything_but_booleans(value) -> None:
    """bool("false") is True: a quoted value must not switch the old behaviour back on."""
    with pytest.raises(TypeError, match="legacy-dense-weight-decay"):
        read_legacy_dense_weight_decay({"legacy-dense-weight-decay": value})
