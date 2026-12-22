"""The Flower transport of protocol v2: the server loop's calls as messages.

A reply with an error, a missing reply or a duplicate aborts the run: a
silently dropped client would change the aggregation and the per-user table.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np
from flwr.app import RecordDict

from fedrec_foundation.v2.method import FitResult, ServerState, State
from fedrec_foundation.v2.transport import TARGETS, Transport
from federated_v2.client_logic import private_state_dir
from federated_v2.wire import (
    FitRequest,
    ScoreRequest,
    discover_request,
    fit_request,
    read_discover_reply,
    read_fit_reply,
    read_score_reply,
    score_request,
    with_expect_state,
)


def discover(grid: Any, expected_users: int, timeout: Optional[float] = None) -> Dict[int, int]:
    """Ask every node which user it is and return ``user -> node id``.

    Parameters
    ----------
    grid : flwr.serverapp.Grid
    expected_users : int
        Number of users of the bundle; the nodes must be exactly these users.
    timeout : Optional[float]
        Seconds to wait for the answers; a node that has not answered by then counts as missing.

    Raises
    ------
    RuntimeError
        If a node does not answer, or the users are not exactly ``range(expected_users)``.
    """
    node_ids = list(grid.get_node_ids())
    messages = [
        grid.create_message(content=discover_request(), message_type="evaluate", dst_node_id=node, group_id="discovery")
        for node in node_ids
    ]
    node_of_user: Dict[int, int] = {}
    for reply in grid.send_and_receive(messages, timeout=timeout):
        if reply.has_error():
            raise RuntimeError(f"discovery: node {reply.metadata.src_node_id} answered with an error")
        user = read_discover_reply(reply.content)
        if user in node_of_user:
            raise RuntimeError(f"discovery: user {user} is claimed by two nodes")
        node_of_user[user] = int(reply.metadata.src_node_id)
    missing = sorted(set(range(expected_users)) - set(node_of_user))
    extra = sorted(set(node_of_user) - set(range(expected_users)))
    if missing or extra:
        raise RuntimeError(
            f"discovery: expected users 0..{expected_users - 1}; missing {missing[:10]} "
            f"({len(missing)} in all), unexpected {extra[:10]}"
        )
    return node_of_user


class FlowerTransport(Transport):
    """Reaches the clients through a Flower grid.

    Parameters
    ----------
    grid : flwr.serverapp.Grid
    node_of_user : Dict[int, int]
        From :func:`discover`.
    run_id : str
        Names the directory of the clients' private states.
    run_seed : int
        Seed of the run; a client that never trained starts from the state this seed gives it.
    method : str
    hparams_json : str
        The method's hyper-parameter overrides as JSON (the clients build the same method object).
    threads : int
        Torch threads of a client process.
    unpinned : bool
        Accept a bundle other than the pinned one (tests only).
    timeout : Optional[float]
        Seconds to wait for the replies of one exchange. A client that has not
        answered by then counts as missing, which aborts the run instead of
        leaving it hanging.

    Attributes
    ----------
    participated : Set[int]
        Users that have trained at least once; each request tells the client
        whether a stored private state is expected.
    """

    def __init__(self, grid: Any, node_of_user: Dict[int, int], run_id: str, run_seed: int, method: str,
                 hparams_json: str, threads: int, unpinned: bool, timeout: Optional[float] = None) -> None:
        self.grid = grid
        self.run_seed = int(run_seed)
        self.node_of_user = dict(node_of_user)
        self.user_of_node = {node: user for user, node in self.node_of_user.items()}
        self.run_id = str(run_id)
        self.method = str(method)
        self.hparams_json = str(hparams_json)
        self.threads = int(threads)
        self.unpinned = bool(unpinned)
        self.timeout = timeout
        self.participated: Set[int] = set()

    def _exchange(self, users: Sequence[int], content: RecordDict, message_type: str, group_id: str,
                  read: Callable[[RecordDict], Any], user_of: Callable[[Any], int]) -> Dict[int, Any]:
        """Send one message per user and return ``user -> decoded reply``; any defect raises."""
        wanted = sorted(int(u) for u in users)
        messages = [
            # The array records are shared by all messages of the exchange; each user gets its
            # own small config record saying whether a stored private state is expected.
            self.grid.create_message(
                content=with_expect_state(content, user in self.participated), message_type=message_type,
                dst_node_id=self.node_of_user[user], group_id=group_id,
            )
            for user in wanted
        ]
        decoded: Dict[int, Any] = {}
        failed: List[int] = []
        duplicated: List[int] = []
        for reply in self.grid.send_and_receive(messages, timeout=self.timeout):
            sender = self.user_of_node.get(int(reply.metadata.src_node_id), -1)
            if reply.has_error():
                failed.append(sender)
                continue
            value = read(reply.content)
            user = user_of(value)
            if user != sender:
                raise RuntimeError(f"{group_id}: node of user {sender} answered as user {user}")
            if user in decoded:
                duplicated.append(user)
            decoded[user] = value
        if failed:
            raise RuntimeError(f"{group_id}: error reply from user(s) {sorted(failed)}")
        if duplicated:
            raise RuntimeError(f"{group_id}: duplicate reply from user(s) {sorted(duplicated)}")
        missing = sorted(set(wanted) - set(decoded))
        if missing:
            raise RuntimeError(f"{group_id}: missing reply from user(s) {missing}")
        return decoded

    def fit(self, users: Sequence[int], global_state: State, server_state: ServerState,
            run_seed: int, round_num: int) -> List[FitResult]:
        """Train the given users once; results in ascending user order (private states stay on the clients)."""
        if int(run_seed) != self.run_seed:
            raise ValueError(f"run seed {run_seed} differs from the transport's seed {self.run_seed}")
        content = fit_request(FitRequest(
            global_state=global_state, server_state=server_state, run_seed=run_seed, round_num=round_num,
            run_id=self.run_id, method=self.method, hparams_json=self.hparams_json,
            threads=self.threads, unpinned=self.unpinned,
        ))
        replies = self._exchange(users, content, "train", f"train_round_{round_num}", read_fit_reply, lambda r: r.user)
        self.participated.update(replies)
        return [replies[user] for user in sorted(replies)]

    def score(self, users: Sequence[int], global_state: State, server_state: ServerState,
              target: str) -> Dict[int, np.ndarray]:
        """Score each user's candidate list for ``target``."""
        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
        content = score_request(ScoreRequest(
            global_state=global_state, server_state=server_state, run_seed=self.run_seed, run_id=self.run_id,
            method=self.method, hparams_json=self.hparams_json, threads=self.threads,
            unpinned=self.unpinned, target=target,
        ))
        replies = self._exchange(users, content, "evaluate", f"score_{target}", read_score_reply, lambda r: r[0])
        return {user: scores for user, (_, scores) in replies.items()}

    def save_private_states(self, path: Path) -> Optional[str]:
        """The private states are not copied: they stay on the clients' disk."""
        return f"private states are not copied into the run directory; they stay in {private_state_dir(self.run_id)}"

    def describe(self) -> Dict[str, Any]:
        """Identify this transport in a results file."""
        return {
            "kind": "flower",
            "private_state_dir": str(private_state_dir(self.run_id)),
            "client_threads": self.threads,
            "message_timeout": self.timeout,
        }
