"""Protocol v2 in-process transport: private state, ordering, candidate lists."""
from __future__ import annotations

import numpy as np

from fedrec_foundation.v2.testing import synthetic_bundle
from fedrec_foundation.v2.transport import InProcessTransport
from tests.v2_toy_method import ToyMethod

SEED = 11


def _setup():
    bundle = synthetic_bundle(num_users=12, num_items=30)
    method = ToyMethod(bundle.split.num_users, bundle.split.num_items)
    return bundle, method, InProcessTransport(method, bundle, run_seed=SEED)


def test_fit_returns_results_in_ascending_user_order() -> None:
    bundle, method, transport = _setup()
    results = transport.fit([5, 2, 9], method.initial_global(SEED), method.initial_server_state(), SEED, round_num=1)
    assert [r.user for r in results] == [2, 5, 9]
    assert [f[0] for f in method.fitted] == [2, 5, 9]


def test_private_state_persists_and_first_participation_is_flagged_once() -> None:
    _, method, transport = _setup()
    state = method.initial_global(SEED)
    first = transport.fit([2], state, method.initial_server_state(), SEED, 1)[0]
    second = transport.fit([2], state, method.initial_server_state(), SEED, 2)[0]
    assert first.uploads["first"].tolist() == [1.0] and second.uploads["first"].tolist() == [0.0]
    assert first.private_state["vec"].tolist() == [3.0, SEED + 1.0]
    assert second.private_state["vec"].tolist() == [4.0, SEED + 2.0]
    assert transport.participated == {2}


def test_scoring_a_user_that_never_trained_uses_its_initial_state_and_stores_nothing() -> None:
    _, method, transport = _setup()
    state = method.initial_global(SEED)
    scores = transport.score([7], state, method.initial_server_state(), "test")
    assert set(scores) == {7} and scores[7].shape == (10,)
    assert method.scored[-1][1] == [7.0, float(SEED)]
    assert transport.participated == set()
    assert transport.fit([7], state, method.initial_server_state(), SEED, 1)[0].uploads["first"].tolist() == [1.0]


def test_scoring_uses_the_list_of_the_requested_target() -> None:
    bundle, method, transport = _setup()
    state = method.initial_global(SEED)
    transport.score([3], state, method.initial_server_state(), "valid")
    assert method.scored[-1][2] == bundle.lists.valid_candidates[3].tolist()
    transport.score([3], state, method.initial_server_state(), "test")
    assert method.scored[-1][2] == bundle.lists.test_candidates[3].tolist()


def test_fit_refuses_another_seed_than_the_one_of_its_initial_states() -> None:
    import pytest

    _, method, transport = _setup()
    with pytest.raises(ValueError, match="seed"):
        transport.fit([2], method.initial_global(SEED), method.initial_server_state(), SEED + 1, 1)


def test_private_states_can_be_saved(tmp_path) -> None:
    import torch

    _, method, transport = _setup()
    transport.fit([4, 1], method.initial_global(SEED), method.initial_server_state(), SEED, 1)
    path = tmp_path / "private_states.pt"
    transport.save_private_states(path)
    saved = torch.load(path, weights_only=True)
    assert sorted(saved) == [1, 4] and saved[4]["vec"].tolist() == [5.0, SEED + 1.0]
