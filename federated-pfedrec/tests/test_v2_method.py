"""PFedRec (private scoring head, shared item table) under protocol v2."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fedrec_foundation.v2.seeding import seed_torch
from fedrec_foundation.v2.testing import synthetic_bundle
from federated_pfedrec.models.pfedrec_mlp import PFedRecMLP
from federated_pfedrec.task import prepare_user_train_data, train_pfedrec_single_user
from federated_pfedrec.v2_method import PFedRecMethod

SEED, USER, ROUND, DIM = 42, 3, 5, 8
BUNDLE = synthetic_bundle(num_users=12, num_items=30)
N_USERS, N_ITEMS = BUNDLE.split.num_users, BUNDLE.split.num_items


def _method(**kwargs) -> PFedRecMethod:
    return PFedRecMethod(N_USERS, N_ITEMS, latent_dim=DIM, **kwargs)


def test_initial_states_are_reproducible_and_private_heads_differ_between_users() -> None:
    method = _method()
    state = method.initial_global(SEED)
    assert set(state) == {"embedding_item.weight", "affine_output.bias"}
    assert state["embedding_item.weight"].shape == (N_ITEMS, DIM)
    again = method.initial_global(SEED)
    assert all(torch.equal(state[k], again[k]) for k in state)
    assert not torch.equal(state["embedding_item.weight"], method.initial_global(SEED + 1)["embedding_item.weight"])

    head = method.initial_private(SEED, USER)
    assert set(head) == {"affine_output.weight"} and head["affine_output.weight"].shape == (1, DIM)
    assert torch.equal(head["affine_output.weight"], method.initial_private(SEED, USER)["affine_output.weight"])
    assert not torch.equal(head["affine_output.weight"], method.initial_private(SEED, USER + 1)["affine_output.weight"])
    assert method.item_side_keys == ("embedding_item.weight",) and method.own_row_keys == ()


DEFAULTS = dict(local_epochs=1, lr=0.1, lr_eta=80.0, batch_size=256, num_negatives=4)
OTHER = dict(local_epochs=2, lr=0.05, lr_eta=20.0, batch_size=5, num_negatives=2)


@pytest.mark.parametrize("hparams", [{}, OTHER])
@pytest.mark.parametrize("later_participation", [False, True])
def test_fit_is_the_modules_own_training_on_the_same_draws(hparams, later_participation: bool) -> None:
    """Also with other hyper-parameters and from a stored head: they must reach the training."""
    method, cfg = _method(**hparams), {**DEFAULTS, **hparams}
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    train_items = BUNDLE.split.train_items_of(USER)
    if later_participation:
        earlier = method.client_fit(global_state, private, {}, USER, train_items, SEED, ROUND - 1, True)
        global_state, private = dict(earlier.global_update), earlier.private_state
    before = {k: v.clone() for k, v in {**global_state, **private}.items()}
    result = method.client_fit(global_state, private, {}, USER, train_items, SEED, ROUND, not later_participation)

    seed_torch(SEED, USER, ROUND)
    model = PFedRecMLP(num_items=N_ITEMS, latent_dim=DIM)
    model.set_global_parameters({k: v.clone() for k, v in global_state.items()})
    model.set_local_parameters({k: v.clone() for k, v in private.items()}, strict=True)
    items, ratings = prepare_user_train_data(
        USER, [int(i) for i in train_items], num_items=N_ITEMS, num_negatives=cfg["num_negatives"],
        run_seed=SEED, round_num=ROUND, exclude_items=train_items,
    )
    loss = train_pfedrec_single_user(
        model, items, ratings, cfg["lr"], cfg["lr_eta"], N_ITEMS, cfg["local_epochs"], cfg["batch_size"],
        torch.device("cpu"), l2_regularization=0.0, proximal_mu=0.0,
    )
    expected = model.state_dict()
    for key in ("embedding_item.weight", "affine_output.bias"):
        assert torch.equal(result.global_update[key], expected[key]), key
    assert torch.equal(result.private_state["affine_output.weight"], expected["affine_output.weight"])
    assert result.train_loss == loss and result.num_examples == len(train_items)
    assert all(torch.equal({**global_state, **private}[k], before[k]) for k in before)   # inputs untouched


def test_clients_are_averaged_uniformly_by_default_as_in_the_paper() -> None:
    assert _method().default_weight_policy == "uniform"


def test_scores_are_taken_before_the_sigmoid() -> None:
    method = _method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    candidates = BUNDLE.lists.test_candidates[USER]
    scores = method.client_scores(global_state, private, {}, USER, candidates)
    assert scores.shape == (len(candidates),) and scores.dtype == np.float64

    model = PFedRecMLP(num_items=N_ITEMS, latent_dim=DIM)
    model.set_global_parameters(global_state)
    model.set_local_parameters(private, strict=True)
    model.eval()
    with torch.no_grad():
        squashed = model(torch.as_tensor(candidates, dtype=torch.long)).squeeze(-1).numpy()
    assert np.allclose(1.0 / (1.0 + np.exp(-scores)), squashed, atol=1e-6)
    assert float(np.abs(scores).max()) > 1.0 or not np.allclose(scores, squashed)   # logits, not probabilities


def test_scoring_follows_a_new_global_state_and_a_new_head() -> None:
    method = _method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    candidates = BUNDLE.lists.test_candidates[USER]
    first = method.client_scores(global_state, private, {}, USER, candidates)
    assert not np.allclose(method.client_scores(global_state, method.initial_private(SEED, USER + 1), {}, USER + 1, candidates), first)
    moved = dict(global_state)
    moved["embedding_item.weight"] = global_state["embedding_item.weight"] + 0.5
    assert not np.allclose(method.client_scores(moved, private, {}, USER, candidates), first)
    assert np.array_equal(method.client_scores(global_state, private, {}, USER, candidates), first)
    same_table = dict(global_state)   # another head bias next to the SAME item-table object
    same_table["affine_output.bias"] = global_state["affine_output.bias"] + 0.5
    assert not np.allclose(method.client_scores(same_table, private, {}, USER, candidates), first)


def test_training_touches_only_the_users_data_and_can_draw_held_out_items() -> None:
    method = _method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    train_items = BUNDLE.split.train_items_of(USER)
    held_out = [int(BUNDLE.split.valid_item[USER]), int(BUNDLE.split.test_item[USER])]
    hit = False
    for round_num in range(1, 41):
        update = method.client_fit(global_state, private, {}, USER, train_items, SEED, round_num, True).global_update
        changed = (update["embedding_item.weight"] != global_state["embedding_item.weight"]).any(dim=1)
        assert set(train_items.tolist()) <= set(torch.nonzero(changed).flatten().tolist())
        assert int(changed.sum()) <= 5 * len(train_items)       # positives + 4 negatives each
        hit = hit or bool(changed[held_out].any())
    assert hit


def test_hyper_parameters_are_validated() -> None:
    with pytest.raises(ValueError):
        _method(lr_eta=0.0)


def test_a_diverged_item_table_is_reported_as_non_finite_training_not_as_a_crash() -> None:
    """The module trains with BCELoss on a sigmoid output; torch refuses a NaN there with a RuntimeError."""
    from fedrec_foundation.v2.method import NonFiniteTraining

    method = _method()
    user = 3
    global_state = method.initial_global(7)
    global_state["embedding_item.weight"] = torch.full_like(global_state["embedding_item.weight"], float("nan"))
    with pytest.raises(NonFiniteTraining, match="user 3"):
        method.client_fit(global_state, method.initial_private(7, user), {}, user,
                          BUNDLE.split.train_items_of(user), 7, 2, True)


def test_another_runtime_error_in_training_stays_an_error(monkeypatch) -> None:
    import federated_pfedrec.v2_method as module

    def broken(*args, **kwargs):
        raise RuntimeError("a defect, not a divergence")

    monkeypatch.setattr(module, "train_pfedrec_single_user", broken)
    method = _method()
    with pytest.raises(RuntimeError, match="a defect") as caught:
        method.client_fit(method.initial_global(7), method.initial_private(7, 3), {}, 3,
                          BUNDLE.split.train_items_of(3), 7, 2, True)
    assert type(caught.value) is RuntimeError
