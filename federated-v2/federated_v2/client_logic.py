"""What a protocol v2 client does with a message, as plain functions.

The handlers call the same ``Method.client_fit`` / ``Method.client_scores`` as
the in-process transport. The only difference is where the private state
lives: here it is a file per user under the run id, written after every
participation and never sent anywhere.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import torch
from flwr.app import RecordDict

from fedrec_foundation.paths import repo_root
from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, BundleV2, load_bundle_v2
from fedrec_foundation.v2.lean_run import build_method
from fedrec_foundation.v2.method import Method, State
from federated_v2.wire import fit_reply, read_fit_request, read_score_request, score_reply

_ENV_PRIVATE = "FEDREC_V2_PRIVATE_DIR"


def private_state_dir(run_id: str) -> Path:
    """Directory of the clients' private states of one run.

    ``$FEDREC_V2_PRIVATE_DIR/<run_id>`` if the variable is set, else
    ``<repo>/federated-v2/.private_state/<run_id>`` (the repository is located through the
    foundation package, so the path does not depend on where Flower installed the app).
    """
    base = os.environ.get(_ENV_PRIVATE, "")
    root = Path(base) if base else repo_root() / "federated-v2" / ".private_state"
    return root / str(run_id)


class ClientRuntime:
    """Per-process cache of the bundle and of the method objects.

    A client process serves many users of one run; building the bundle and the
    method once per process is what makes a message cheap. Methods are keyed by
    ``(name, hyper-parameters, pinned or not)``, so a process reused by another
    run never serves that run another configuration.
    """

    def __init__(self) -> None:
        self._bundles: Dict[bool, BundleV2] = {}
        self._methods: Dict[Tuple[str, str, bool], Method] = {}

    def bundle(self, unpinned: bool) -> BundleV2:
        """Return the bundle (the pinned one unless ``unpinned``)."""
        if unpinned not in self._bundles:
            self._bundles[unpinned] = load_bundle_v2(
                expected_contract=None if unpinned else EXPECTED_CONTRACT_SHA256
            )
        return self._bundles[unpinned]

    def method(self, name: str, hparams_json: str, unpinned: bool) -> Method:
        """Return the method object for a configuration, building it on first use."""
        key = (name, hparams_json, unpinned)
        if key not in self._methods:
            self._methods[key] = build_method(name, self.bundle(unpinned), json.loads(hparams_json), "cpu")
        return self._methods[key]


def _load_private(path: Path, method: Method, run_seed: int, user: int, expect_state: bool) -> Tuple[State, bool]:
    """Return the client's private state and whether this is its first participation.

    Raises
    ------
    RuntimeError
        If the state file is missing although the server has trained this user
        (a deleted or replaced state directory), or present although it has not.
    """
    exists = path.exists()
    if exists != bool(expect_state):
        problem = "missing" if expect_state else "unexpected"
        raise RuntimeError(f"user {user}: private state {problem} at {path}; the run cannot continue")
    if exists:
        return torch.load(str(path), map_location="cpu", weights_only=True), False
    return method.initial_private(run_seed, user), True


def _save_private(path: Path, state: State) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".pt")
    os.close(fd)
    try:
        torch.save({key: value.detach().cpu() for key, value in state.items()}, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def handle_fit(content: RecordDict, user: int, runtime: ClientRuntime) -> RecordDict:
    """Run one participation of one client and return its upload.

    Parameters
    ----------
    content : RecordDict
        A packed :class:`federated_v2.wire.FitRequest`.
    user : int
        The client's user index (its partition id).
    runtime : ClientRuntime

    Returns
    -------
    RecordDict
        The packed upload; the new private state is written to disk, not sent.
    """
    request = read_fit_request(content)
    torch.set_num_threads(max(1, request.threads))
    method = runtime.method(request.method, request.hparams_json, request.unpinned)
    bundle = runtime.bundle(request.unpinned)
    path = private_state_dir(request.run_id) / f"user_{int(user)}.pt"
    private, first = _load_private(path, method, request.run_seed, int(user), request.expect_state)
    result = method.client_fit(
        request.global_state, private, request.server_state, int(user),
        bundle.split.train_items_of(int(user)), request.run_seed, request.round_num, first,
    )
    _save_private(path, result.private_state)
    return fit_reply(result)


def handle_score(content: RecordDict, user: int, runtime: ClientRuntime) -> RecordDict:
    """Score one client's validation or test list with the state it holds; writes nothing."""
    request = read_score_request(content)
    torch.set_num_threads(max(1, request.threads))
    method = runtime.method(request.method, request.hparams_json, request.unpinned)
    lists = runtime.bundle(request.unpinned).lists
    candidates = lists.valid_candidates if request.target == "valid" else lists.test_candidates
    path = private_state_dir(request.run_id) / f"user_{int(user)}.pt"
    private, _ = _load_private(path, method, request.run_seed, int(user), request.expect_state)
    scores = method.client_scores(
        request.global_state, private, request.server_state, int(user), candidates[int(user)]
    )
    return score_reply(int(user), scores)
