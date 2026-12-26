"""Regression: one client participation must not move embedding rows it did not use.

Before 2026-12-15 the train functions built ``optim.Adam(..., weight_decay=wd)`` at
every participation. Adam normalises the L2 gradient, so every item row moved by
about one learning rate toward zero at every participation, used or not, and the
averaged item table collapsed. Weight decay now acts only on the rows in the
client's batches and, as before, on the private dense layers
(``fedrec_foundation.sparse_decay``).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest
import torch

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9 / 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from federated_adaptive_personalized_cf.models.basic_mf import BasicMF
from federated_adaptive_personalized_cf.models.dual_personalized_bpr_mf import (
    DualPersonalizedBPRMF,
)
from federated_adaptive_personalized_cf.task import (
    train,
    train_basic_mf,
    train_dual_personalized,
)

NUM_USERS, NUM_ITEMS, DIM = 5, 40, 8
USER = 2
POSITIVES = [3, 7, 11, 19, 23, 31]
STRONG_DECAY = 5.0

State = Dict[str, torch.Tensor]


def _loader(batch_size: int = 4) -> List[Dict[str, torch.Tensor]]:
    """Batches of one client's positives, in the dict layout the train functions read."""
    items = torch.tensor(POSITIVES, dtype=torch.long)
    batches = []
    for start in range(0, len(POSITIVES), batch_size):
        chunk = items[start:start + batch_size]
        batches.append({
            "user": torch.full((len(chunk),), USER, dtype=torch.long),
            "item": chunk,
            "rating": torch.full((len(chunk),), 4.0),
        })
    return batches


def _dual_model() -> DualPersonalizedBPRMF:
    torch.manual_seed(0)
    model = DualPersonalizedBPRMF(
        num_users=NUM_USERS, num_items=NUM_ITEMS, embedding_dim=DIM,
        mlp_hidden_dims=[8, 4], dropout=0.0, fusion_type="concat",
    )
    model.set_alpha(0.7)
    model.set_global_prototype(torch.zeros(DIM))
    return model


def _snapshot(model: torch.nn.Module) -> State:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _train_dual(
    weight_decay: float, *, legacy: bool = False, epochs: int = 1, batch_size: int = 4
) -> Tuple[State, State]:
    model = _dual_model()
    before = _snapshot(model)
    extra = {"legacy_dense_weight_decay": True} if legacy else {}
    train_dual_personalized(
        model, _loader(batch_size), epochs, 0.05, "cpu",
        weight_decay=weight_decay, num_negatives=1,
        run_seed=42, user_idx=USER, round_num=1,
        exclude_items=POSITIVES, **extra,
    )
    return before, _snapshot(model)


def _changed_rows(before: State, after: State, key: str) -> Set[int]:
    diff = (before[key] != after[key]).reshape(before[key].shape[0], -1).any(dim=1)
    return set(torch.nonzero(diff).flatten().tolist())


@pytest.mark.parametrize("key", ["item_embeddings.weight", "item_bias.weight"])
def test_weight_decay_moves_only_item_rows_in_the_batches(key: str) -> None:
    used = _changed_rows(*_train_dual(0.0), key)
    assert set(POSITIVES) <= used
    assert len(used) <= 2 * len(POSITIVES)
    assert _changed_rows(*_train_dual(STRONG_DECAY), key) == used


def test_other_users_rows_do_not_move() -> None:
    before, after = _train_dual(STRONG_DECAY)
    assert _changed_rows(before, after, "user_embeddings.weight") == {USER}
    assert _changed_rows(before, after, "user_bias.weight") <= {USER}


def test_weight_decay_still_acts_on_the_rows_in_the_batches() -> None:
    _, plain = _train_dual(0.0)
    _, decayed = _train_dual(STRONG_DECAY)
    key = "item_embeddings.weight"
    assert not torch.equal(plain[key][POSITIVES], decayed[key][POSITIVES])


def test_private_dense_layers_still_receive_weight_decay() -> None:
    # One batch = one optimizer step: with two steps the layers would also differ
    # because the decayed embedding rows feed them, whether or not they are decayed.
    _, plain = _train_dual(0.0, batch_size=len(POSITIVES))
    _, decayed = _train_dual(STRONG_DECAY, batch_size=len(POSITIVES))
    mlp_weights = [k for k in plain if k.startswith("personal_mlp.") and plain[k].dim() == 2]
    assert mlp_weights, "the dual model exposes no personal_mlp weight"
    assert any(not torch.equal(plain[k], decayed[k]) for k in mlp_weights)


def test_unused_rows_stay_identical_over_several_epochs() -> None:
    key = "item_embeddings.weight"
    used = _changed_rows(*_train_dual(0.0, epochs=3), key)
    assert len(used) <= 4 * len(POSITIVES)
    assert _changed_rows(*_train_dual(STRONG_DECAY, epochs=3), key) == used


def test_legacy_flag_keeps_the_dense_decay() -> None:
    before, after = _train_dual(STRONG_DECAY, legacy=True)
    assert len(_changed_rows(before, after, "item_embeddings.weight")) == NUM_ITEMS


def test_basic_mf_moves_only_the_rows_in_the_batches() -> None:
    torch.manual_seed(0)
    model = BasicMF(num_users=NUM_USERS, num_items=NUM_ITEMS, embedding_dim=DIM)
    before = _snapshot(model)
    train_basic_mf(
        model, _loader(), epochs=1, lr=0.05, device="cpu", weight_decay=STRONG_DECAY,
    )
    after = _snapshot(model)
    assert _changed_rows(before, after, "item_embeddings.weight") == set(POSITIVES)
    assert _changed_rows(before, after, "user_embeddings.weight") == {USER}


def _item_rows_changed_through_dispatcher(**extra: bool) -> int:
    model = _dual_model()
    before = _snapshot(model)
    train(
        model, _loader(), 1, 0.05, "cpu", model_type="dual",
        weight_decay=STRONG_DECAY, run_seed=42, user_idx=USER, round_num=1,
        exclude_items=POSITIVES, **extra,
    )
    return len(_changed_rows(before, _snapshot(model), "item_embeddings.weight"))


def test_train_dispatcher_defaults_to_row_sparse_decay_and_forwards_the_flag() -> None:
    assert _item_rows_changed_through_dispatcher() <= 2 * len(POSITIVES)
    assert _item_rows_changed_through_dispatcher(legacy_dense_weight_decay=True) == NUM_ITEMS


def test_run_config_declares_the_flag() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with open(pyproject, "rb") as handle:
        config = tomllib.load(handle)["tool"]["flwr"]["app"]["config"]
    assert config["legacy-dense-weight-decay"] is False


def test_legacy_mode_gives_the_decay_to_the_optimizer_and_never_calls_the_helper(monkeypatch) -> None:
    """The flag must be exactly the old code path: runs made before the fix are reproduced with it."""
    import federated_adaptive_personalized_cf.task as task

    adam_decay = []
    real_adam = task.optim.Adam

    def recording_adam(params, **kwargs):
        adam_decay.append(kwargs.get("weight_decay"))
        return real_adam(params, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("row-sparse decay ran in legacy mode")

    monkeypatch.setattr(task.optim, "Adam", recording_adam)
    monkeypatch.setattr(task, "apply_row_sparse_weight_decay", forbidden)
    _train_dual(STRONG_DECAY, legacy=True)
    assert adam_decay == [STRONG_DECAY]


def test_default_mode_gives_the_optimizer_no_decay_and_calls_the_helper(monkeypatch) -> None:
    import federated_adaptive_personalized_cf.task as task

    adam_decay, helper_decay = [], []
    real_adam, real_helper = task.optim.Adam, task.apply_row_sparse_weight_decay

    def recording_adam(params, **kwargs):
        adam_decay.append(kwargs.get("weight_decay"))
        return real_adam(params, **kwargs)

    def recording_helper(model, weight_decay):
        helper_decay.append(weight_decay)
        return real_helper(model, weight_decay)

    monkeypatch.setattr(task.optim, "Adam", recording_adam)
    monkeypatch.setattr(task, "apply_row_sparse_weight_decay", recording_helper)
    _train_dual(STRONG_DECAY)
    assert adam_decay == [0.0]
    assert helper_decay and set(helper_decay) == {STRONG_DECAY}


def test_results_file_and_client_carry_the_weight_decay_provenance() -> None:
    """reeval.py treats a results.json without the flag as a run made before the fix."""
    package = Path(__file__).resolve().parents[1] / "federated_adaptive_personalized_cf"
    server = (package / "server_app.py").read_text()
    start = server.index('"federated_config": {')
    block = server[start:server.index('"timestamp"', start)]
    assert '"weight_decay": float(context.run_config.get("weight-decay", 1e-5))' in block
    assert '"legacy_dense_weight_decay": read_legacy_dense_weight_decay(context.run_config)' in block
    client = (package / "client_app.py").read_text()
    assert "legacy_dense_weight_decay=read_legacy_dense_weight_decay(context.run_config)" in client
