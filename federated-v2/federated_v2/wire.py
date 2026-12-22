"""Packing of protocol v2 calls into Flower messages.

Pure functions between the server loop's calls (`fit`, `score`) and
`RecordDict` payloads. Arrays keep dtype, shape, order and every bit; scalars
travel as doubles. A client's private state is never packed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, MetricRecord, RecordDict

from fedrec_foundation.v2.method import FitResult, ServerState, State

_GLOBAL, _SERVER, _OWN_ROWS, _UPLOADS, _CONFIG, _METRICS = (
    "arrays", "server_state", "own_rows", "uploads", "config", "metrics",
)
_TARGETS = ("valid", "test")


def pack_state(state: State) -> ArrayRecord:
    """Pack named tensors (order, dtype and shape are kept)."""
    return ArrayRecord(torch_state_dict={key: value.detach().cpu() for key, value in state.items()})


def unpack_state(record: ArrayRecord) -> State:
    """Unpack named tensors as fresh, writable tensors."""
    return {key: value.clone() for key, value in record.to_torch_state_dict().items()}


def pack_server_state(state: ServerState) -> ArrayRecord:
    """Pack named NumPy arrays (server state, uploads)."""
    return ArrayRecord(array_dict={key: Array(np.asarray(value)) for key, value in state.items()})


def unpack_server_state(record: ArrayRecord) -> ServerState:
    """Unpack named NumPy arrays as fresh arrays."""
    return {key: np.array(value.numpy()) for key, value in record.items()}


@dataclass
class FitRequest:
    """One training call: what a client needs besides its own data and private state."""

    global_state: State
    server_state: ServerState
    run_seed: int
    round_num: int
    run_id: str
    method: str
    hparams_json: str
    threads: int
    unpinned: bool
    expect_state: bool = False


@dataclass
class ScoreRequest:
    """One scoring call for the validation or the test list of a client."""

    global_state: State
    server_state: ServerState
    run_seed: int
    run_id: str
    method: str
    hparams_json: str
    threads: int
    unpinned: bool
    target: str
    expect_state: bool = False

    def __post_init__(self) -> None:
        if self.target not in _TARGETS:
            raise ValueError(f"target must be one of {_TARGETS}, got {self.target!r}")


def fit_request(request: FitRequest) -> RecordDict:
    """Pack a training call."""
    return RecordDict({
        _GLOBAL: pack_state(request.global_state),
        _SERVER: pack_server_state(request.server_state),
        _CONFIG: ConfigRecord({
            "run_seed": int(request.run_seed), "round_num": int(request.round_num),
            "run_id": str(request.run_id), "method": str(request.method),
            "hparams_json": str(request.hparams_json), "threads": int(request.threads),
            "unpinned": bool(request.unpinned), "expect_state": bool(request.expect_state),
        }),
    })


def with_expect_state(content: RecordDict, expect_state: bool) -> RecordDict:
    """Copy a packed request for one user: same array records, the user's own ``expect_state``.

    ``expect_state`` says whether the server has trained this user before. The
    client refuses to work if that disagrees with what is on its disk, so a
    lost state directory can never become a silent cold start.
    """
    config = dict(content[_CONFIG])
    config["expect_state"] = bool(expect_state)
    records = dict(content)
    records[_CONFIG] = ConfigRecord(config)
    return RecordDict(records)


def read_fit_request(content: RecordDict) -> FitRequest:
    """Unpack a training call."""
    config = dict(content[_CONFIG])
    return FitRequest(
        global_state=unpack_state(content[_GLOBAL]),
        server_state=unpack_server_state(content[_SERVER]),
        run_seed=int(config["run_seed"]), round_num=int(config["round_num"]),
        run_id=str(config["run_id"]), method=str(config["method"]),
        hparams_json=str(config["hparams_json"]), threads=int(config["threads"]),
        unpinned=bool(config["unpinned"]), expect_state=bool(config["expect_state"]),
    )


def fit_reply(result: FitResult) -> RecordDict:
    """Pack what a client uploads after training. The private state is not part of it."""
    return RecordDict({
        _GLOBAL: pack_state(result.global_update),
        _OWN_ROWS: pack_state(result.own_rows),
        _UPLOADS: pack_server_state(result.uploads),
        _METRICS: MetricRecord({
            "user": int(result.user), "num_examples": int(result.num_examples),
            "train_loss": float(result.train_loss),
        }),
    })


def read_fit_reply(content: RecordDict) -> FitResult:
    """Unpack a client's upload (``private_state`` is empty: it stayed on the client)."""
    metrics = dict(content[_METRICS])
    return FitResult(
        user=int(metrics["user"]),
        global_update=unpack_state(content[_GLOBAL]),
        own_rows=unpack_state(content[_OWN_ROWS]),
        private_state={},
        num_examples=int(metrics["num_examples"]),
        train_loss=float(metrics["train_loss"]),
        uploads=unpack_server_state(content[_UPLOADS]),
    )


def score_request(request: ScoreRequest) -> RecordDict:
    """Pack a scoring call."""
    return RecordDict({
        _GLOBAL: pack_state(request.global_state),
        _SERVER: pack_server_state(request.server_state),
        _CONFIG: ConfigRecord({
            "run_seed": int(request.run_seed), "run_id": str(request.run_id),
            "method": str(request.method), "hparams_json": str(request.hparams_json),
            "threads": int(request.threads), "unpinned": bool(request.unpinned),
            "target": str(request.target), "expect_state": bool(request.expect_state),
        }),
    })


def read_score_request(content: RecordDict) -> ScoreRequest:
    """Unpack a scoring call."""
    config = dict(content[_CONFIG])
    return ScoreRequest(
        global_state=unpack_state(content[_GLOBAL]),
        server_state=unpack_server_state(content[_SERVER]),
        run_seed=int(config["run_seed"]), run_id=str(config["run_id"]),
        method=str(config["method"]), hparams_json=str(config["hparams_json"]),
        threads=int(config["threads"]), unpinned=bool(config["unpinned"]),
        target=str(config["target"]), expect_state=bool(config["expect_state"]),
    )


def score_reply(user: int, scores: np.ndarray) -> RecordDict:
    """Pack one client's scores of its candidate list (float64, exact)."""
    values = [float(x) for x in np.asarray(scores, dtype=np.float64)]
    return RecordDict({_METRICS: MetricRecord({"user": int(user), "scores": values})})


def read_score_reply(content: RecordDict) -> Tuple[int, np.ndarray]:
    """Unpack one client's scores."""
    metrics = dict(content[_METRICS])
    return int(metrics["user"]), np.asarray(metrics["scores"], dtype=np.float64)


def discover_request() -> RecordDict:
    """Ask a node which user it is (its partition id)."""
    return RecordDict({_CONFIG: ConfigRecord({"discover_only": True})})


def is_discovery(content: RecordDict) -> bool:
    """True if the message is a discovery request."""
    return bool(dict(content.get(_CONFIG, ConfigRecord())).get("discover_only", False))


def discover_reply(user: int) -> RecordDict:
    """Answer a discovery request."""
    return RecordDict({_METRICS: MetricRecord({"user": int(user)})})


def read_discover_reply(content: RecordDict) -> int:
    """Read the user of a discovery answer."""
    return int(dict(content[_METRICS])["user"])
