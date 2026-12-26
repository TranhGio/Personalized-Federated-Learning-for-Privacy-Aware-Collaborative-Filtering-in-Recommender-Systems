"""Weight decay that touches only what a training step used.

``torch.optim.Adam(params, weight_decay=wd)`` adds ``wd * w`` to the gradient of
every entry of every parameter. For an embedding table this includes the rows
that do not occur in the batch, and Adam's first step normalises that gradient,
so each such row moves by about one learning rate toward zero. In the federated
modules a fresh optimizer is built at every client participation, so every
participation pulled the whole item table toward zero.

The function below is used instead: the optimizer is built with
``weight_decay=0`` and the L2 gradient is added by hand, only where the task
gradient is non-zero.
"""
from __future__ import annotations

from typing import Mapping, Set

import torch

LEGACY_DENSE_WEIGHT_DECAY_KEY: str = "legacy-dense-weight-decay"


def read_legacy_dense_weight_decay(run_config: Mapping[str, object]) -> bool:
    """Read the ``legacy-dense-weight-decay`` flag of a run configuration.

    Parameters
    ----------
    run_config : Mapping[str, object]
        Flower run configuration (``context.run_config``).

    Returns
    -------
    bool
        The flag; False if the key is absent.

    Raises
    ------
    TypeError
        If the value is not a boolean. ``bool("false")`` is True, so a quoted
        value would silently switch the old optimizer-level decay back on.
    """
    value = run_config.get(LEGACY_DENSE_WEIGHT_DECAY_KEY, False)
    if not isinstance(value, bool):
        raise TypeError(
            f"run-config {LEGACY_DENSE_WEIGHT_DECAY_KEY} must be a TOML boolean "
            f"(true / false without quotes), got {value!r}"
        )
    return value


def apply_row_sparse_weight_decay(model: torch.nn.Module, weight_decay: float) -> None:
    """Add the L2 gradient ``weight_decay * w`` only where the task gradient is non-zero.

    Call after ``loss.backward()`` (and after any gradient mask) and before
    ``optimizer.step()``, with an optimizer whose own ``weight_decay`` is 0.

    - Weight of a ``torch.nn.Embedding``: a row receives ``weight_decay * row``
      if its gradient has at least one non-zero entry; the other rows receive
      nothing. A row that does not occur in the step never has a gradient, so
      it is never decayed. The converse is not exact: a row in the batch whose
      task gradient is exactly zero (a saturated pair) is not decayed either,
      and with a proximal term a row used earlier in the participation has a
      gradient, and is decayed, in later steps.
    - Any other parameter: the whole tensor receives ``weight_decay * w`` if its
      gradient has at least one non-zero entry, as with ordinary weight decay. A
      parameter with an all-zero gradient (for instance a global bias that
      cancels in a pairwise loss) receives nothing.
    - Parameters without a gradient are skipped.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose parameters hold the gradients of the current step.
    weight_decay : float
        L2 strength, non-negative. ``0`` leaves every gradient unchanged.

    Raises
    ------
    ValueError
        If ``weight_decay`` is negative.
    """
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
    if weight_decay == 0:
        return

    table_ids: Set[int] = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }

    with torch.no_grad():
        for param in model.parameters():
            grad = param.grad
            if grad is None:
                continue
            if id(param) in table_ids:
                rows = (grad != 0).reshape(grad.shape[0], -1).any(dim=1)
                if bool(rows.any()):
                    grad[rows] += weight_decay * param[rows]
            elif bool((grad != 0).any()):
                grad.add_(param, alpha=weight_decay)
