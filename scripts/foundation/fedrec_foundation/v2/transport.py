"""How the server loop reaches the clients.

The loop is written against :class:`Transport`. The in-process transport keeps
every private state in memory and calls the method directly; a Flower transport
sends the same calls as messages.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import torch

from fedrec_foundation.v2.bundle import BundleV2
from fedrec_foundation.v2.method import FitResult, Method, ServerState, State

TARGETS = ("valid", "test")


class Transport(ABC):
    """Runs client participations and client-side scoring for the server loop."""

    @abstractmethod
    def fit(
        self,
        users: Sequence[int],
        global_state: State,
        server_state: ServerState,
        run_seed: int,
        round_num: int,
    ) -> List[FitResult]:
        """Train the given users once; results in ascending user order."""

    @abstractmethod
    def score(
        self,
        users: Sequence[int],
        global_state: State,
        server_state: ServerState,
        target: str,
    ) -> Dict[int, np.ndarray]:
        """Score each user's candidate list for ``target`` (``"valid"`` or ``"test"``)."""

    def save_private_states(self, path: Path) -> Optional[str]:
        """Persist the private states to ``path``.

        A transport that cannot or need not copy them returns a note saying
        where they are; the note is recorded as a warning of the run.
        """
        return None

    def describe(self) -> Dict[str, Any]:
        """Return what identifies this transport in a results file."""
        return {"kind": "unknown"}


class InProcessTransport(Transport):
    """Calls the method in this process and keeps private states in memory.

    Parameters
    ----------
    method : Method
    bundle : BundleV2
    run_seed : int
        Seed of the initial private states.

    Attributes
    ----------
    participated : Set[int]
        Users that have trained at least once.
    """

    def __init__(self, method: Method, bundle: BundleV2, run_seed: int) -> None:
        self.method = method
        self.bundle = bundle
        self.run_seed = int(run_seed)
        self.participated: Set[int] = set()
        self._private: Dict[int, State] = {}

    def _private_state(self, user: int) -> State:
        if user in self._private:
            return self._private[user]
        return self.method.initial_private(self.run_seed, user)

    def fit(self, users, global_state, server_state, run_seed, round_num) -> List[FitResult]:
        if int(run_seed) != self.run_seed:
            raise ValueError(
                f"run seed {run_seed} differs from the seed {self.run_seed} of the initial private states"
            )
        results: List[FitResult] = []
        for user in sorted(int(u) for u in users):
            result = self.method.client_fit(
                global_state,
                self._private_state(user),
                server_state,
                user,
                self.bundle.split.train_items_of(user),
                run_seed,
                round_num,
                user not in self.participated,
            )
            self._private[user] = result.private_state
            self.participated.add(user)
            results.append(result)
        return results

    def score(self, users, global_state, server_state, target) -> Dict[int, np.ndarray]:
        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
        lists = self.bundle.lists
        candidates = lists.valid_candidates if target == "valid" else lists.test_candidates
        return {
            int(user): np.asarray(
                self.method.client_scores(
                    global_state, self._private_state(int(user)), server_state, int(user), candidates[int(user)]
                ),
                dtype=np.float64,
            )
            for user in users
        }

    def save_private_states(self, path: Path) -> Optional[str]:
        cpu = {user: {k: v.detach().cpu() for k, v in state.items()} for user, state in self._private.items()}
        torch.save(cpu, str(path))
        return None

    def describe(self) -> Dict[str, Any]:
        return {"kind": "in_process"}
