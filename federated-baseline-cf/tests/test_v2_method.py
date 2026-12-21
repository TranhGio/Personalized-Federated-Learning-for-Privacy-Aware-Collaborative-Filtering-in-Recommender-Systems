"""Baseline (everything shared, user table averaged) under protocol v2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fedrec_foundation.rng import np_rng
from fedrec_foundation.v2.aggregate import aggregate_mean, aggregate_own_rows, client_weights
from fedrec_foundation.v2.seeding import SeededBatches, initial_item_tables, seed_torch
from fedrec_foundation.v2.testing import synthetic_bundle
from federated_baseline_cf.models.bpr_mf import BPRMF
from federated_baseline_cf.task import train_bpr_mf
from federated_baseline_cf.v2_method import BaselineMethod

SEED, USER, ROUND, DIM = 42, 3, 5, 8
BUNDLE = synthetic_bundle(num_users=12, num_items=30)
N_USERS, N_ITEMS = BUNDLE.split.num_users, BUNDLE.split.num_items
USER_KEYS = ("user_embeddings.weight", "user_bias.weight")
SHARED_KEYS = ("item_embeddings.weight", "item_bias.weight", "global_bias")


def _method(**kwargs) -> BaselineMethod:
    return BaselineMethod(N_USERS, N_ITEMS, embedding_dim=DIM, **kwargs)


DEFAULTS = dict(local_epochs=1, lr=0.005, batch_size=256, num_negatives=1, dropout=0.1)
OTHER = dict(local_epochs=2, lr=0.02, batch_size=3, num_negatives=2, dropout=0.3)


def _direct(global_state, user: int, round_num: int, **hparams) -> BPRMF:
    """The module's own training on a hand-prepared model, with the method's draws."""
    cfg = {**DEFAULTS, **hparams}
    train_items = BUNDLE.split.train_items_of(user)
    seed_torch(SEED, user, round_num)
    model = BPRMF(num_users=N_USERS, num_items=N_ITEMS, embedding_dim=DIM, dropout=cfg["dropout"], use_bias=True)
    model.load_state_dict({k: v.clone() for k, v in global_state.items()}, strict=True)
    model.last_loss = train_bpr_mf(
        model, SeededBatches(user, train_items, cfg["batch_size"], np_rng(SEED, user, round_num, "dataloader")),
        cfg["local_epochs"], cfg["lr"], "cpu", weight_decay=0.0, num_negatives=cfg["num_negatives"], proximal_mu=0.0,
        run_seed=SEED, user_idx=user, round_num=round_num, exclude_items=train_items,
        rng=np_rng(SEED, user, round_num, "train_neg"),
    )
    return model


def test_the_three_bpr_methods_start_from_the_same_vectors() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "federated-personalized-cf"))
    from federated_personalized_cf.v2_method import PersonalizedMethod

    state = _method().initial_global(SEED)
    other = PersonalizedMethod(N_USERS, N_ITEMS, embedding_dim=DIM)
    for user in range(N_USERS):
        private = other.initial_private(SEED, user)
        assert torch.equal(state["user_embeddings.weight"][user], private["local_user_row"])
        assert torch.equal(state["user_bias.weight"][user], private["local_user_bias"])
    table, bias = initial_item_tables(SEED, N_ITEMS, DIM)
    assert torch.equal(state["item_embeddings.weight"], table) and torch.equal(state["item_bias.weight"], bias)
    assert torch.equal(state["global_bias"], torch.zeros(1))
    assert state["user_embeddings.weight"].shape == (N_USERS, DIM) and state["user_bias.weight"].shape == (N_USERS, 1)


def test_there_is_no_private_state_and_the_user_tables_are_own_row_tables() -> None:
    method = _method()
    assert method.initial_private(SEED, USER) == {}
    assert method.own_row_keys == USER_KEYS
    assert method.item_side_keys == ("item_embeddings.weight", "item_bias.weight")


@pytest.mark.parametrize("hparams", [{}, OTHER])
@pytest.mark.parametrize("trained_state", [False, True])
def test_fit_is_the_modules_own_training_on_the_same_draws(hparams, trained_state: bool) -> None:
    """Also with other hyper-parameters and from an already trained state: they must reach the training."""
    method = _method(**hparams)
    global_state = method.initial_global(SEED)
    if trained_state:
        global_state = _direct(global_state, USER, ROUND - 1, **hparams).state_dict()
        global_state = {k: v.detach().clone() for k, v in global_state.items()}
    before = {k: v.clone() for k, v in global_state.items()}
    result = method.client_fit(global_state, {}, {}, USER, BUNDLE.split.train_items_of(USER), SEED, ROUND, True)
    expected_model = _direct(global_state, USER, ROUND, **hparams)
    expected = expected_model.state_dict()

    assert set(result.global_update) == set(SHARED_KEYS) and set(result.own_rows) == set(USER_KEYS)
    for key in SHARED_KEYS:
        assert torch.equal(result.global_update[key], expected[key]), key
    for key in USER_KEYS:
        assert torch.equal(result.own_rows[key], expected[key][USER]), key
        others = [u for u in range(N_USERS) if u != USER]
        assert torch.equal(expected[key][others], global_state[key][others])   # no other user's row moved
    assert not torch.equal(result.own_rows["user_embeddings.weight"], global_state["user_embeddings.weight"][USER])
    assert result.train_loss == expected_model.last_loss
    assert result.private_state == {} and result.num_examples == len(BUNDLE.split.train_items_of(USER))
    assert all(torch.equal(global_state[k], before[k]) for k in before)       # inputs untouched


def test_own_row_uploads_aggregate_to_the_average_of_full_user_tables() -> None:
    method = _method()
    global_state = method.initial_global(SEED)
    users = [1, 6, 9]
    results = [method.client_fit(global_state, {}, {}, u, BUNDLE.split.train_items_of(u), SEED, ROUND, True) for u in users]
    full = [_direct(global_state, u, ROUND).state_dict() for u in users]
    weights = client_weights([r.num_examples for r in results], "num_positives")
    for key in USER_KEYS:
        sparse = aggregate_own_rows(global_state[key], [(r.user, r.own_rows[key]) for r in results], weights)
        dense = aggregate_mean([state[key] for state in full], weights)
        assert torch.allclose(sparse, dense, atol=1e-7), key


def test_scores_are_the_models_scores_and_follow_a_new_global_state() -> None:
    method = _method()
    global_state = method.initial_global(SEED)
    candidates = BUNDLE.lists.test_candidates[USER]
    scores = method.client_scores(global_state, {}, {}, USER, candidates)
    assert scores.shape == (len(candidates),) and scores.dtype == np.float64

    model = BPRMF(num_users=N_USERS, num_items=N_ITEMS, embedding_dim=DIM, dropout=0.1, use_bias=True)
    model.load_state_dict(global_state, strict=True)
    model.eval()
    with torch.no_grad():
        items = torch.as_tensor(candidates, dtype=torch.long)
        expected = model(torch.full_like(items, USER), items, neg_item_ids=None).numpy()
    assert np.allclose(scores, expected, atol=1e-7)
    assert not np.allclose(method.client_scores(global_state, {}, {}, USER + 1, candidates), scores)

    moved = dict(global_state)
    moved["user_embeddings.weight"] = global_state["user_embeddings.weight"] + 0.5
    assert not np.allclose(method.client_scores(moved, {}, {}, USER, candidates), scores)
    assert np.array_equal(method.client_scores(global_state, {}, {}, USER, candidates), scores)
    same_tables = dict(global_state)   # another bias next to the SAME table objects
    same_tables["item_bias.weight"] = global_state["item_bias.weight"] + 0.5 * torch.arange(N_ITEMS).reshape(-1, 1)
    assert not np.allclose(method.client_scores(same_tables, {}, {}, USER, candidates), scores)


def test_hyper_parameters_are_validated() -> None:
    with pytest.raises(ValueError):
        _method(local_epochs=0)
