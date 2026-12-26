"""Client side of the protocol v2 Flower app: the same calls as the in-process transport."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fedrec_foundation.v2.bundle import load_bundle_v2
from fedrec_foundation.v2.lean_run import build_method
from fedrec_foundation.v2.testing import publish_synthetic_bundle
from fedrec_foundation.v2.transport import InProcessTransport
from federated_v2.client_logic import ClientRuntime, handle_fit, handle_score, private_state_dir
from federated_v2.wire import (
    FitRequest,
    ScoreRequest,
    fit_request,
    read_fit_reply,
    read_score_reply,
    score_request,
)

SEED, USER = 7, 5
SMALL = {
    "baseline": {"embedding_dim": 8},
    "personalized": {"embedding_dim": 8},
    "pfedrec": {"latent_dim": 8},
    "adaptive": {"embedding_dim": 8, "mlp_hidden_dims": [8, 4]},
}


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bundle_dir = tmp_path / "bundle"
    publish_synthetic_bundle(bundle_dir, num_users=16, num_items=40)
    monkeypatch.setenv("FEDREC_FOUNDATION_V2_DATA_DIR", str(bundle_dir))
    monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / "private"))
    return load_bundle_v2(bundle_dir, expected_contract=None)


def _fit(method: str, global_state, server_state, round_num: int, run_id: str = "run-a", expect_state=None):
    return fit_request(FitRequest(
        global_state=global_state, server_state=server_state, run_seed=SEED, round_num=round_num, run_id=run_id,
        method=method, hparams_json=json.dumps(SMALL[method]), threads=1, unpinned=True,
        expect_state=(round_num > 1) if expect_state is None else expect_state,
    ))


def _score(method: str, global_state, server_state, target: str = "valid", run_id: str = "run-a", expect_state=False):
    return score_request(ScoreRequest(
        global_state=global_state, server_state=server_state, run_seed=SEED, run_id=run_id, method=method,
        hparams_json=json.dumps(SMALL[method]), threads=1, unpinned=True, target=target, expect_state=expect_state,
    ))


def _same(a, b) -> None:
    assert sorted(a) == sorted(b)
    for key in a:
        left, right = a[key], b[key]
        if isinstance(left, torch.Tensor):
            assert torch.equal(left, right), key
        else:
            assert np.array_equal(left, right), key


@pytest.mark.parametrize("method_name", sorted(SMALL))
def test_two_participations_equal_the_in_process_transport(world, method_name: str) -> None:
    reference_method = build_method(method_name, world, SMALL[method_name], "cpu")
    reference = InProcessTransport(reference_method, world, run_seed=SEED)
    global_state = reference_method.initial_global(SEED)
    server_state = reference_method.initial_server_state()
    runtime = ClientRuntime()
    for round_num in (1, 2):
        expected = reference.fit([USER], global_state, server_state, SEED, round_num)[0]
        got = read_fit_reply(handle_fit(_fit(method_name, global_state, server_state, round_num), USER, runtime))
        assert (got.user, got.num_examples, got.train_loss) == (USER, expected.num_examples, expected.train_loss)
        _same(got.global_update, expected.global_update)
        _same(got.own_rows, expected.own_rows)
        _same(got.uploads, expected.uploads)
        stored = torch.load(private_state_dir("run-a") / f"user_{USER}.pt", weights_only=True)
        _same(stored, expected.private_state)        # the private state stayed on the client, on disk
        assert got.private_state == {}


@pytest.mark.parametrize("method_name", sorted(SMALL))
def test_scoring_a_client_that_never_trained_uses_its_initial_state_and_writes_nothing(world, method_name: str) -> None:
    reference_method = build_method(method_name, world, SMALL[method_name], "cpu")
    reference = InProcessTransport(reference_method, world, run_seed=SEED)
    global_state, server_state = reference_method.initial_global(SEED), reference_method.initial_server_state()
    runtime = ClientRuntime()
    for target in ("valid", "test"):
        expected = reference.score([USER], global_state, server_state, target)[USER]
        user, scores = read_score_reply(handle_score(_score(method_name, global_state, server_state, target), USER, runtime))
        assert user == USER and scores.tobytes() == expected.tobytes()
    assert not private_state_dir("run-a").exists() or list(private_state_dir("run-a").iterdir()) == []


def test_scoring_after_training_uses_the_stored_state_and_runs_do_not_share_it(world) -> None:
    method = build_method("personalized", world, SMALL["personalized"], "cpu")
    global_state = method.initial_global(SEED)
    runtime = ClientRuntime()
    fresh = read_score_reply(handle_score(_score("personalized", global_state, {}), USER, runtime))[1]
    handle_fit(_fit("personalized", global_state, {}, 1), USER, runtime)
    trained = read_score_reply(handle_score(_score("personalized", global_state, {}, expect_state=True), USER, runtime))[1]
    other_run = read_score_reply(handle_score(_score("personalized", global_state, {}, run_id="run-b"), USER, runtime))[1]
    assert not np.array_equal(trained, fresh)
    assert np.array_equal(other_run, fresh)


def test_a_state_file_that_is_missing_or_unexpected_is_an_error(world) -> None:
    """A deleted state directory must never turn into a silent cold start."""
    method = build_method("personalized", world, SMALL["personalized"], "cpu")
    global_state = method.initial_global(SEED)
    runtime = ClientRuntime()
    with pytest.raises(RuntimeError, match="missing"):       # the server says the user has trained
        handle_fit(_fit("personalized", global_state, {}, 2), USER, runtime)
    with pytest.raises(RuntimeError, match="missing"):
        handle_score(_score("personalized", global_state, {}, expect_state=True), USER, runtime)
    handle_fit(_fit("personalized", global_state, {}, 1), USER, runtime)
    with pytest.raises(RuntimeError, match="unexpected"):    # a state exists the server knows nothing about
        handle_fit(_fit("personalized", global_state, {}, 1), USER, runtime)
    with pytest.raises(RuntimeError, match="unexpected"):
        handle_score(_score("personalized", global_state, {}, expect_state=False), USER, runtime)


def test_the_runtime_keeps_one_method_per_configuration(world) -> None:
    runtime = ClientRuntime()
    first = runtime.method("personalized", json.dumps({"embedding_dim": 8}), unpinned=True)
    assert runtime.method("personalized", json.dumps({"embedding_dim": 8}), unpinned=True) is first
    other = runtime.method("personalized", json.dumps({"embedding_dim": 8, "lr": 0.05}), unpinned=True)
    assert other is not first and other.lr == 0.05 and first.lr == 0.005
    assert runtime.method("pfedrec", json.dumps({"latent_dim": 8}), unpinned=True).name == "pfedrec"


def test_a_pinned_request_refuses_another_bundle(world) -> None:
    runtime = ClientRuntime()
    with pytest.raises(RuntimeError, match="pinned"):
        runtime.method("personalized", "{}", unpinned=False)
