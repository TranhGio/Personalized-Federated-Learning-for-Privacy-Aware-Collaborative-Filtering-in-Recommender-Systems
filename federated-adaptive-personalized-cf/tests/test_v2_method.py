"""Adaptive (alpha blend with a prototype + private network) under protocol v2."""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.9 / 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from fedrec_foundation.rng import np_rng
from fedrec_foundation.split import PerUserStats
from fedrec_foundation.v2.seeding import SeededBatches, initial_item_tables, seed_torch
from fedrec_foundation.v2.testing import synthetic_bundle
from federated_adaptive_personalized_cf import task as legacy_task
from federated_adaptive_personalized_cf.client_app import _build_alpha_configs
from federated_adaptive_personalized_cf.models.dual_personalized_bpr_mf import DualPersonalizedBPRMF
from federated_adaptive_personalized_cf.task import compute_client_alpha, train_dual_personalized
from federated_adaptive_personalized_cf.v2_method import CITED_SETTINGS, AdaptiveMethod

SEED, USER, ROUND, DIM = 42, 3, 5, 8
BUNDLE = synthetic_bundle(num_users=12, num_items=30)
N_USERS, N_ITEMS = BUNDLE.split.num_users, BUNDLE.split.num_items
STATS = BUNDLE.split.train_user_stats
GLOBAL_KEYS = ("item_embeddings.weight", "item_bias.weight", "global_bias")
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _method(**kwargs) -> AdaptiveMethod:
    kwargs.setdefault("mlp_hidden_dims", (8, 4))
    return AdaptiveMethod(N_USERS, N_ITEMS, STATS, embedding_dim=DIM, **kwargs)


def _pyproject_config():
    with open(PYPROJECT, "rb") as handle:
        return tomllib.load(handle)["tool"]["flwr"]["app"]["config"]


def test_cited_settings_are_the_modules_configuration() -> None:
    config = _pyproject_config()
    for key, value in CITED_SETTINGS.items():
        assert config[key] == value, key
    read_by_the_client = [
        "alpha-method", "alpha-weight-quantity", "alpha-weight-diversity", "alpha-weight-coverage",
        "alpha-weight-consistency", "alpha-min", "alpha-max", "alpha-quantity-threshold",
        "alpha-quantity-temperature", "alpha-max-entropy", "alpha-coverage-threshold", "alpha-max-rating-std",
        "alpha-hc-data-volume-weight", "alpha-hc-preference-weight", "alpha-hc-sparse-threshold",
        "alpha-hc-sparse-penalty-max", "alpha-hc-niche-diversity-threshold", "alpha-hc-niche-quantity-threshold",
        "alpha-hc-niche-bonus", "alpha-hc-inconsistent-threshold", "alpha-hc-inconsistent-penalty",
        "alpha-hc-completionist-coverage", "alpha-hc-completionist-diversity", "alpha-hc-completionist-bonus",
    ]
    assert set(read_by_the_client) <= set(CITED_SETTINGS)
    assert CITED_SETTINGS["fusion-type"] == "concat" and CITED_SETTINGS["prototype-momentum"] == 0.9
    assert CITED_SETTINGS["mlp-hidden-dims"] == "512,256,128"


def test_alpha_is_the_legacy_clients_alpha() -> None:
    method = _method()
    _, alpha_config, hc_config = _build_alpha_configs(SimpleNamespace(run_config=_pyproject_config()))
    for user in range(N_USERS):
        expected = compute_client_alpha({user: asdict(STATS[user])}, alpha_config, hc_config)
        assert method.alpha_of(user) == pytest.approx(expected, abs=1e-12)
    assert 0.1 <= method.alpha_of(USER) <= 0.95


def test_few_interactions_lower_alpha() -> None:
    base = dict(genre_entropy=2.0, rating_std=1.0, user_group="sparse")
    stats = {0: PerUserStats(n_interactions=10, n_unique_items=10, **base),
             1: PerUserStats(n_interactions=40, n_unique_items=40, **base)}
    method = AdaptiveMethod(2, N_ITEMS, stats, embedding_dim=DIM, mlp_hidden_dims=(8, 4))
    assert method.alpha_of(0) < method.alpha_of(1)


def test_private_state_holds_one_user_only_and_starts_from_the_shared_vector() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "federated-personalized-cf"))
    from federated_personalized_cf.v2_method import PersonalizedMethod

    method = _method()
    private = method.initial_private(SEED, USER)
    other = PersonalizedMethod(N_USERS, N_ITEMS, embedding_dim=DIM).initial_private(SEED, USER)
    assert private["user_embeddings.weight"].shape == (1, DIM) and private["user_bias.weight"].shape == (1, 1)
    assert torch.equal(private["user_embeddings.weight"][0], other["local_user_row"])
    assert torch.equal(private["user_bias.weight"][0], other["local_user_bias"])
    assert {"fusion_layer.weight", "fusion_layer.bias"} <= set(private)
    assert any(k.startswith("personal_mlp.") for k in private)
    again = method.initial_private(SEED, USER)
    assert all(torch.equal(private[k], again[k]) for k in private)
    assert not torch.equal(private["personal_mlp.0.weight"], method.initial_private(SEED, USER + 1)["personal_mlp.0.weight"])

    state = method.initial_global(SEED)
    table, bias = initial_item_tables(SEED, N_ITEMS, DIM)
    assert set(state) == set(GLOBAL_KEYS)
    assert torch.equal(state["item_embeddings.weight"], table) and torch.equal(state["item_bias.weight"], bias)
    assert method.initial_server_state() == {}


def test_private_network_has_the_cited_size() -> None:
    method = AdaptiveMethod(N_USERS, N_ITEMS, STATS, embedding_dim=64)
    private = method.initial_private(SEED, USER)
    assert sum(v.numel() for k, v in private.items() if k.startswith("personal_mlp.")) == 197633


DEFAULTS = dict(local_epochs=1, lr=0.005, batch_size=256, num_negatives=1, dropout=0.1)
OTHER = dict(local_epochs=2, lr=0.02, batch_size=3, num_negatives=2, dropout=0.3)
# Statistics that give every user another alpha (the synthetic bundle's users share two values).
DISTINCT_STATS = {
    u: PerUserStats(n_interactions=10 + 15 * u, n_unique_items=10 + 15 * u, genre_entropy=1.0 + 0.1 * u,
                    rating_std=0.5 + 0.05 * u, user_group="sparse")
    for u in range(N_USERS)
}


def _distinct_method(**kwargs) -> AdaptiveMethod:
    kwargs.setdefault("mlp_hidden_dims", (8, 4))
    return AdaptiveMethod(N_USERS, N_ITEMS, DISTINCT_STATS, embedding_dim=DIM, **kwargs)


def _direct(method, global_state, private, server_state, first: bool, round_num: int = ROUND, **hparams):
    """The module's own training on a hand-prepared one-user model, with the method's draws."""
    cfg = {**DEFAULTS, **hparams}
    train_items = BUNDLE.split.train_items_of(USER)
    seed_torch(SEED, USER, round_num)
    model = DualPersonalizedBPRMF(num_users=1, num_items=N_ITEMS, embedding_dim=DIM, mlp_hidden_dims=[8, 4],
                                  dropout=cfg["dropout"], use_bias=True, fusion_type="concat")
    model.set_global_parameters({k: v.clone() for k, v in global_state.items()})
    model.set_local_parameters({k: v.clone() for k, v in private.items()}, strict=True)
    model.set_alpha(method.alpha_of(USER))
    if "global_prototype" in server_state:
        model.set_global_prototype(torch.as_tensor(server_state["global_prototype"], dtype=torch.float32))
    loss = train_dual_personalized(
        model, SeededBatches(0, train_items, cfg["batch_size"], np_rng(SEED, USER, round_num, "dataloader")),
        cfg["local_epochs"], cfg["lr"], "cpu", weight_decay=0.0, num_negatives=cfg["num_negatives"],
        proximal_mu=0.0, contrastive_lambda=0.0,
        run_seed=SEED, user_idx=0, round_num=round_num, exclude_items=train_items,
        rng=np_rng(SEED, USER, round_num, "train_neg"), is_cold_round=first,
    )
    return model, loss


@pytest.mark.parametrize("hparams", [{}, OTHER])
@pytest.mark.parametrize("first,with_prototype,from_stored_state", [
    (True, False, False), (True, True, False), (False, True, False), (False, True, True),
])
def test_fit_is_the_modules_own_training_on_the_same_draws(hparams, first: bool, with_prototype: bool,
                                                           from_stored_state: bool) -> None:
    """Also with other hyper-parameters and from a stored private state: they must reach the training."""
    method = _distinct_method(**hparams)
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    server_state = {"global_prototype": np.full(DIM, 0.05, dtype=np.float32)} if with_prototype else {}
    items = BUNDLE.split.train_items_of(USER)
    if from_stored_state:
        earlier = method.client_fit(global_state, private, server_state, USER, items, SEED, ROUND - 1, True)
        global_state, private = dict(earlier.global_update), earlier.private_state
    before = {k: v.clone() for k, v in {**global_state, **private}.items()}
    result = method.client_fit(global_state, private, server_state, USER, items, SEED, ROUND, first)
    model, loss = _direct(method, global_state, private, server_state, first, **hparams)
    expected = model.state_dict()
    for key in GLOBAL_KEYS:
        assert torch.equal(result.global_update[key], expected[key]), key
    assert set(result.private_state) == set(private)
    for key in private:
        assert torch.equal(result.private_state[key], expected[key]), key
    assert np.array_equal(result.uploads["user_prototype"], expected["user_embeddings.weight"][0].numpy())
    assert result.train_loss == loss and result.num_examples == len(items)
    assert all(torch.equal({**global_state, **private}[k], before[k]) for k in before)   # inputs untouched


def test_first_participation_trains_with_alpha_zero_later_ones_with_the_users_alpha(monkeypatch) -> None:
    method = _distinct_method()
    assert len({round(method.alpha_of(u), 9) for u in range(N_USERS)}) == N_USERS
    seen = []
    real = legacy_task.train_bpr_mf

    def recording(model, *args, **kwargs):
        seen.append(model.get_alpha())
        return real(model, *args, **kwargs)

    monkeypatch.setattr(legacy_task, "train_bpr_mf", recording)
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    server_state = {"global_prototype": np.full(DIM, 0.05, dtype=np.float32)}
    items = BUNDLE.split.train_items_of(USER)
    cold = method.client_fit(global_state, private, server_state, USER, items, SEED, 1, True)
    warm = method.client_fit(global_state, cold.private_state, server_state, USER, items, SEED, 2, False)
    assert seen == [0.0, pytest.approx(method.alpha_of(USER), abs=1e-12)]
    assert abs(seen[1] - method.alpha_of(USER + 1)) > 1e-6
    # With a prototype and alpha 0 the user's own vector takes no part in the scores, so it does not move.
    assert torch.equal(cold.private_state["user_embeddings.weight"], private["user_embeddings.weight"])
    assert not torch.equal(warm.private_state["user_embeddings.weight"], cold.private_state["user_embeddings.weight"])


def test_prototype_is_a_weighted_mean_then_an_exponential_average() -> None:
    method = _method()
    make = lambda value: SimpleNamespace(uploads={"user_prototype": np.full(DIM, value, dtype=np.float32)})
    first = method.update_server_state({}, [make(1.0), make(3.0)], np.array([0.25, 0.75]))
    assert np.allclose(first["global_prototype"], 2.5)
    second = method.update_server_state(first, [make(0.0), make(1.0)], np.array([0.5, 0.5]))
    assert np.allclose(second["global_prototype"], 0.9 * 2.5 + 0.1 * 0.5)
    assert np.allclose(first["global_prototype"], 2.5)   # the previous state is not modified


def test_scores_are_the_models_predictions_and_follow_every_input() -> None:
    method = _distinct_method()
    global_state, private = method.initial_global(SEED), method.initial_private(SEED, USER)
    server_state = {"global_prototype": np.full(DIM, 0.05, dtype=np.float32)}
    candidates = BUNDLE.lists.test_candidates[USER]
    scores = method.client_scores(global_state, private, server_state, USER, candidates)
    assert scores.shape == (len(candidates),) and scores.dtype == np.float64

    model = DualPersonalizedBPRMF(num_users=1, num_items=N_ITEMS, embedding_dim=DIM, mlp_hidden_dims=[8, 4],
                                  dropout=0.1, use_bias=True, fusion_type="concat")
    model.set_global_parameters(global_state)
    model.set_local_parameters(private, strict=True)
    model.set_alpha(method.alpha_of(USER))
    model.set_global_prototype(torch.full((DIM,), 0.05))
    items = torch.as_tensor(candidates, dtype=torch.long)
    expected = model.predict(torch.zeros_like(items), items).numpy()
    assert np.allclose(scores, expected, atol=1e-7)

    assert not np.allclose(method.client_scores(global_state, private, {}, USER, candidates), scores)  # prototype
    moved = dict(global_state)
    moved["item_embeddings.weight"] = global_state["item_embeddings.weight"] + 0.5
    assert not np.allclose(method.client_scores(moved, private, server_state, USER, candidates), scores)
    # Same parameters scored as another user: only the alpha differs.
    assert not np.allclose(method.client_scores(global_state, private, server_state, USER + 1, candidates), scores)
    # Same user, another private state: the cached scoring model must reload it.
    other = method.initial_private(SEED, USER + 1)
    assert not np.allclose(method.client_scores(global_state, other, server_state, USER, candidates), scores)
    assert np.array_equal(method.client_scores(global_state, private, server_state, USER, candidates), scores)
    same_table = dict(global_state)   # another bias next to the SAME item-table object
    same_table["item_bias.weight"] = global_state["item_bias.weight"] + 0.5 * torch.arange(N_ITEMS).reshape(-1, 1)
    assert not np.allclose(method.client_scores(same_table, private, server_state, USER, candidates), scores)


def test_a_single_hidden_size_may_be_given_as_a_number() -> None:
    method = AdaptiveMethod(N_USERS, N_ITEMS, STATS, embedding_dim=DIM, mlp_hidden_dims=6)
    assert method.mlp_hidden_dims == (6,)
    assert method.initial_private(SEED, USER)["personal_mlp.0.weight"].shape == (6, DIM)


def test_the_default_fusion_initialisation_is_the_modules_and_gives_many_users_a_negative_cf_weight() -> None:
    """The cited method: nn.Linear(2, 1) Xavier-initialised in [-1.41, 1.41], so about half start negative."""
    method = AdaptiveMethod(200, N_ITEMS, {}, embedding_dim=DIM, mlp_hidden_dims=(8, 4))
    assert method.fusion_init == "module"
    weights = torch.stack([method.initial_private(SEED, u)["fusion_layer.weight"][0] for u in range(200)])
    assert float(weights.abs().max()) <= 2 ** 0.5 + 1e-6
    negative_share = float((weights[:, 0] < 0).float().mean())
    assert 0.35 < negative_share < 0.65


def test_the_corrected_fusion_initialisation_starts_from_the_sum_of_the_two_scores() -> None:
    cited, corrected = _distinct_method(), _distinct_method(fusion_init="sum")
    a, b = cited.initial_private(SEED, USER), corrected.initial_private(SEED, USER)
    assert torch.equal(b["fusion_layer.weight"], torch.ones(1, 2))
    assert torch.equal(b["fusion_layer.bias"], torch.zeros(1))
    assert set(a) == set(b)
    for key in a:                                   # nothing but the fusion layer differs
        if not key.startswith("fusion_layer."):
            assert torch.equal(a[key], b[key]), key

    global_state = corrected.initial_global(SEED)
    server_state = {"global_prototype": np.full(DIM, 0.05, dtype=np.float32)}
    candidates = BUNDLE.lists.test_candidates[USER]
    scores = corrected.client_scores(global_state, b, server_state, USER, candidates)

    plain_sum = DualPersonalizedBPRMF(num_users=1, num_items=N_ITEMS, embedding_dim=DIM, mlp_hidden_dims=[8, 4],
                                      dropout=0.1, use_bias=True, fusion_type="add")
    plain_sum.set_global_parameters(global_state)
    plain_sum.set_local_parameters({k: v for k, v in b.items() if not k.startswith("fusion_layer.")}, strict=True)
    plain_sum.set_alpha(corrected.alpha_of(USER))
    plain_sum.set_global_prototype(torch.full((DIM,), 0.05))
    items = torch.as_tensor(candidates, dtype=torch.long)
    expected = plain_sum.predict(torch.zeros_like(items), items).numpy()
    assert np.allclose(scores, expected, atol=1e-6)   # CF score + network score, nothing else


def test_the_fusion_layer_stays_trainable_under_the_corrected_initialisation() -> None:
    method = _distinct_method(fusion_init="sum", lr=0.05)
    private = method.initial_private(SEED, USER)
    result = method.client_fit(method.initial_global(SEED), private, {}, USER,
                               BUNDLE.split.train_items_of(USER), SEED, ROUND, True)
    assert not torch.equal(result.private_state["fusion_layer.weight"], private["fusion_layer.weight"])


def test_an_unknown_fusion_initialisation_is_refused() -> None:
    with pytest.raises(ValueError, match="fusion_init"):
        _method(fusion_init="ones")
