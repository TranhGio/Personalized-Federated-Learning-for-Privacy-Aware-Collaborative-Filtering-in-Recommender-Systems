"""Message packing of the protocol v2 Flower app: what goes in comes out, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fedrec_foundation.v2.method import FitResult
from federated_v2.wire import (
    FitRequest,
    ScoreRequest,
    discover_reply,
    discover_request,
    fit_reply,
    fit_request,
    is_discovery,
    pack_server_state,
    pack_state,
    read_discover_reply,
    read_fit_reply,
    read_fit_request,
    read_score_reply,
    read_score_request,
    score_reply,
    score_request,
    unpack_server_state,
    unpack_state,
    with_expect_state,
)

STATE = {
    "table": torch.randn(3, 4),
    "one": torch.zeros(1),
    "scalar64": torch.tensor(2.5, dtype=torch.float64),
    "ints": torch.arange(3),
}
SERVER = {"global_prototype": np.full(4, 0.05, dtype=np.float32), "rounds": np.array([2.0])}


def _same_tensors(a, b) -> None:
    assert list(a) == list(b)
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape and torch.equal(a[key], b[key]), key


def _same_arrays(a, b) -> None:
    assert list(a) == list(b)
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape and np.array_equal(a[key], b[key]), key


def test_states_round_trip_with_dtype_shape_and_order() -> None:
    _same_tensors(unpack_state(pack_state(STATE)), STATE)
    assert unpack_state(pack_state({})) == {}
    _same_arrays(unpack_server_state(pack_server_state(SERVER)), SERVER)
    assert unpack_server_state(pack_server_state({})) == {}


def test_unpacked_tensors_do_not_alias_the_message() -> None:
    unpacked = unpack_state(pack_state(STATE))
    unpacked["table"] += 1.0   # must be writable and must not touch the source
    assert not torch.equal(unpacked["table"], STATE["table"])


def test_fit_request_round_trips() -> None:
    request = FitRequest(global_state=STATE, server_state=SERVER, run_seed=7, round_num=12, run_id="r-1",
                         method="adaptive", hparams_json='{"lr": 0.05}', threads=1, unpinned=True, expect_state=True)
    back = read_fit_request(fit_request(request))
    _same_tensors(back.global_state, STATE)
    _same_arrays(back.server_state, SERVER)
    assert (back.run_seed, back.round_num, back.run_id, back.method, back.hparams_json, back.threads, back.unpinned) == (
        7, 12, "r-1", "adaptive", '{"lr": 0.05}', 1, True)
    assert back.expect_state is True
    assert not is_discovery(fit_request(request))
    flipped = read_fit_request(with_expect_state(fit_request(request), False))
    assert flipped.expect_state is False and flipped.round_num == 12
    assert torch.equal(flipped.global_state["table"], STATE["table"])


def test_fit_reply_carries_everything_but_the_private_state() -> None:
    result = FitResult(
        user=41,
        global_update={"table": torch.randn(3, 4), "bias": torch.zeros(1)},
        own_rows={"user_table": torch.randn(4)},
        private_state={"secret": torch.ones(2)},
        num_examples=17,
        train_loss=0.1 + 0.2,   # not exactly representable: must survive exactly
        uploads={"user_prototype": np.arange(4, dtype=np.float32)},
    )
    content = fit_reply(result)
    assert "secret" not in str(sorted(content.keys())) and all("secret" not in k for rec in content.values() for k in rec)
    back = read_fit_reply(content)
    assert (back.user, back.num_examples, back.train_loss) == (41, 17, result.train_loss)
    _same_tensors(back.global_update, result.global_update)
    _same_tensors(back.own_rows, result.own_rows)
    _same_arrays(back.uploads, result.uploads)
    assert back.private_state == {}


def test_score_request_and_reply_round_trip_exactly() -> None:
    request = ScoreRequest(global_state=STATE, server_state={}, run_seed=7, run_id="r-1", method="pfedrec",
                           hparams_json="{}", threads=1, unpinned=False, target="valid", expect_state=False)
    back = read_score_request(score_request(request))
    _same_tensors(back.global_state, STATE)
    assert back.server_state == {} and (back.target, back.method, back.unpinned) == ("valid", "pfedrec", False)

    scores = np.array([0.1 + 0.2, -0.0, 1e-300, -3.5, 17.0], dtype=np.float64)
    user, returned = read_score_reply(score_reply(5, scores))
    assert user == 5 and returned.dtype == np.float64
    assert returned.tobytes() == scores.tobytes()   # exact, including the sign of zero


def test_a_bad_target_is_refused() -> None:
    with pytest.raises(ValueError, match="target"):
        ScoreRequest(global_state={}, server_state={}, run_seed=1, run_id="r", method="pfedrec",
                     hparams_json="{}", threads=1, unpinned=False, target="train", expect_state=False)


def test_discovery_messages() -> None:
    assert is_discovery(discover_request())
    assert read_discover_reply(discover_reply(123)) == 123
