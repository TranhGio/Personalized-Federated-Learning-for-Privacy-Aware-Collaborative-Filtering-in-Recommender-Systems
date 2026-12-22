"""Personalized (private user vector) under protocol v2."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fedrec_foundation.rng import np_rng
from fedrec_foundation.v2.seeding import (
    SeededBatches,
    initial_item_tables,
    initial_user_bias,
    initial_user_vector,
    seed_torch,
)
from fedrec_foundation.v2.testing import synthetic_bundle
from federated_personalized_cf.models.bpr_mf import BPRMF
from federated_personalized_cf.task import train_bpr_mf
from federated_personalized_cf.v2_method import PersonalizedMethod

SEED, USER, ROUND, DIM = 42, 3, 5, 8
BUNDLE = synthetic_bundle(num_users=12, num_items=30)
N_USERS, N_ITEMS = BUNDLE.split.num_users, BUNDLE.split.num_items


def _method(**kwargs) -> PersonalizedMethod:
    return PersonalizedMethod(N_USERS, N_ITEMS, embedding_dim=DIM, **kwargs)


def test_initial_states_come_from_the_shared_seeding() -> None:
    method = _method()
    private = method.initial_private(SEED, USER)
    assert set(private) == {"local_user_row", "local_user_bias"}
    assert torch.equal(private["local_user_row"], initial_user_vector(SEED, USER, DIM, N_USERS))
    assert torch.equal(private["local_user_bias"], initial_user_bias(SEED, USER))
    table, bias = initial_item_tables(SEED, N_ITEMS, DIM)
    state = method.initial_global(SEED)
    assert set(state) == {"item_embeddings.weight", "item_bias.weight", "global_bias"}
    assert torch.equal(state["item_embeddings.weight"], table)
    assert torch.equal(state["item_bias.weight"], bias)
    assert torch.equal(state["global_bias"], torch.zeros(1))
    assert method.own_row_keys == () and method.item_side_keys == ("item_embeddings.weight", "item_bias.weight")


DEFAULTS = dict(local_epochs=1, lr=0.005, batch_size=256, num_negatives=1, dropout=0.1)
OTHER = dict(local_epochs=2, lr=0.02, batch_size=3, num_negatives=2, dropout=0.3)


@pytest.mark.parametrize("hparams", [{}, OTHER])
@pytest.mark.parametrize("later_participation", [False, True])
def test_fit_is_the_modules_own_training_on_the_same_draws(hparams, later_participation: bool) -> None:
    """Also with other hyper-parameters and from a stored private state: they must reach the training."""
    method, cfg = _method(**hparams), {**DEFAULTS, **hparams}
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    train_items = BUNDLE.split.train_items_of(USER)
    if later_participation:
        earlier = method.client_fit(global_state, private, {}, USER, train_items, SEED, ROUND - 1, True)
        global_state, private = dict(earlier.global_update), earlier.private_state
    result = method.client_fit(global_state, private, {}, USER, train_items, SEED, ROUND, not later_participation)

    seed_torch(SEED, USER, ROUND)
    model = BPRMF(num_users=N_USERS, num_items=N_ITEMS, embedding_dim=DIM, dropout=cfg["dropout"], use_bias=True)
    model.set_global_parameters({k: v.clone() for k, v in global_state.items()})
    model.set_local_parameters({k: v.clone() for k, v in private.items()}, strict=True)
    loss = train_bpr_mf(
        model, SeededBatches(USER, train_items, cfg["batch_size"], np_rng(SEED, USER, ROUND, "dataloader")),
        cfg["local_epochs"], cfg["lr"], "cpu", weight_decay=0.0, num_negatives=cfg["num_negatives"], proximal_mu=0.0,
        run_seed=SEED, user_idx=USER, round_num=ROUND, exclude_items=train_items,
        rng=np_rng(SEED, USER, ROUND, "train_neg"),
    )
    expected = model.state_dict()
    for key in ("item_embeddings.weight", "item_bias.weight", "global_bias"):
        assert torch.equal(result.global_update[key], expected[key]), key
    for key in ("local_user_row", "local_user_bias"):
        assert torch.equal(result.private_state[key], expected[key]), key
    assert result.train_loss == loss
    assert result.num_examples == len(train_items) and result.user == USER
    assert result.own_rows == {}


def test_fit_does_not_modify_the_states_it_is_given() -> None:
    method = _method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    before_g = {k: v.clone() for k, v in global_state.items()}
    before_p = {k: v.clone() for k, v in private.items()}
    method.client_fit(global_state, private, {}, USER, BUNDLE.split.train_items_of(USER), SEED, ROUND, True)
    assert all(torch.equal(global_state[k], before_g[k]) for k in before_g)
    assert all(torch.equal(private[k], before_p[k]) for k in before_p)


def test_only_the_rows_of_a_few_items_change() -> None:
    method = _method()
    global_state = method.initial_global(SEED)
    train_items = BUNDLE.split.train_items_of(USER)
    result = method.client_fit(global_state, method.initial_private(SEED, USER), {}, USER, train_items, SEED, ROUND, True)
    changed = (result.global_update["item_embeddings.weight"] != global_state["item_embeddings.weight"]).any(dim=1)
    assert set(train_items.tolist()) <= set(torch.nonzero(changed).flatten().tolist())
    assert int(changed.sum()) <= 2 * len(train_items)


def test_validation_and_test_items_can_be_drawn_as_training_negatives() -> None:
    """The clean pool: only training items are excluded (the old code also excluded the test item)."""
    method = _method()
    global_state = method.initial_global(SEED)
    private = method.initial_private(SEED, USER)
    train_items = BUNDLE.split.train_items_of(USER)
    held_out = [int(BUNDLE.split.valid_item[USER]), int(BUNDLE.split.test_item[USER])]
    hit = False
    for round_num in range(1, 81):
        update = method.client_fit(global_state, private, {}, USER, train_items, SEED, round_num, True).global_update
        changed = (update["item_embeddings.weight"] != global_state["item_embeddings.weight"]).any(dim=1)
        if bool(changed[held_out].any()):
            hit = True
            break
    assert hit


def test_scores_are_the_models_predictions_and_use_the_private_row() -> None:
    method = _method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    candidates = BUNDLE.lists.test_candidates[USER]
    scores = method.client_scores(global_state, private, {}, USER, candidates)
    assert scores.shape == (len(candidates),) and scores.dtype == np.float64

    model = BPRMF(num_users=N_USERS, num_items=N_ITEMS, embedding_dim=DIM, dropout=0.1, use_bias=True)
    model.set_global_parameters(global_state)
    model.set_local_parameters(private, strict=True)
    expected = model.predict(torch.as_tensor(candidates, dtype=torch.long)).numpy()
    assert np.allclose(scores, expected, atol=1e-7)

    other = dict(private, local_user_row=private["local_user_row"] + 1.0)
    assert not np.allclose(method.client_scores(global_state, other, {}, USER, candidates), scores)


def test_scoring_follows_a_new_global_state_and_a_new_user() -> None:
    """The scoring model is reused between calls; it must never serve stale parameters."""
    method = _method()
    global_state = method.initial_global(SEED)
    candidates = BUNDLE.lists.test_candidates[USER]
    first = method.client_scores(global_state, method.initial_private(SEED, USER), {}, USER, candidates)
    other_user = method.client_scores(global_state, method.initial_private(SEED, USER + 1), {}, USER + 1, candidates)
    assert not np.allclose(first, other_user)
    moved = dict(global_state)
    moved["item_embeddings.weight"] = global_state["item_embeddings.weight"] + 0.5
    after = method.client_scores(moved, method.initial_private(SEED, USER), {}, USER, candidates)
    assert not np.allclose(first, after)
    again = method.client_scores(global_state, method.initial_private(SEED, USER), {}, USER, candidates)
    assert np.array_equal(first, again)
    same_table = dict(global_state)   # another bias next to the SAME item-table object
    same_table["item_bias.weight"] = global_state["item_bias.weight"] + 0.5 * torch.arange(N_ITEMS).reshape(-1, 1)
    assert not np.allclose(method.client_scores(same_table, method.initial_private(SEED, USER), {}, USER, candidates), first)


def test_hyper_parameters_are_validated() -> None:
    with pytest.raises(ValueError):
        _method(local_epochs=0)
    with pytest.raises(ValueError):
        _method(lr=0.0)
