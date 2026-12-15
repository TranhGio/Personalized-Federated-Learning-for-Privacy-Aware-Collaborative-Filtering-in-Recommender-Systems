"""The interface a method implements to run under protocol v2.

A method says how its global and private parameters start, what one client
participation does, and how a candidate list is scored. Sampling, aggregation,
evaluation and outputs belong to the server loop and are the same for every
method.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np
import torch

State = Dict[str, torch.Tensor]
ServerState = Dict[str, np.ndarray]


class NonFiniteTraining(RuntimeError):
    """Raised by ``Method.client_fit`` when local training produced non-finite values.

    A divergence is an outcome of the configuration, not a defect: the server
    loop ends such a run with status ``invalid_nonfinite`` instead of crashing.
    Any other exception stays an error.
    """


@dataclass
class FitResult:
    """What one client returns from one participation.

    Attributes
    ----------
    user : int
    global_update : State
        The client's copy of every global tensor that is NOT an own-row table.
    own_rows : State
        For each key in ``Method.own_row_keys``: the client's own row of that
        table (the only row the client may change).
    private_state : State
        The client's private parameters after training; never aggregated.
    num_examples : int
        Number of training interactions (the aggregation weight under
        ``num_positives``).
    train_loss : float
    uploads : Dict[str, numpy.ndarray]
        Method-specific uploads beyond parameters (for instance a user
        prototype). Part of what leaves the device.
    """

    user: int
    global_update: State
    private_state: State
    num_examples: int
    train_loss: float
    own_rows: State = field(default_factory=dict)
    uploads: Dict[str, np.ndarray] = field(default_factory=dict)


class Method(ABC):
    """A federated recommendation method under protocol v2.

    Attributes
    ----------
    name : str
    item_side_keys : Tuple[str, ...]
        Global tables indexed by item; the row-wise aggregation rule may apply
        to them.
    own_row_keys : Tuple[str, ...]
        Global tables indexed by user in which a client changes only its own
        row; always plainly averaged over all sampled clients.
    default_weight_policy : str
        The method's own client weighting (``"num_positives"`` or
        ``"uniform"``), used unless a run overrides it.

    Implementations must not modify the states they are given.
    """

    name: str = ""
    item_side_keys: Tuple[str, ...] = ()
    own_row_keys: Tuple[str, ...] = ()
    default_weight_policy: str = "num_positives"

    @abstractmethod
    def initial_global(self, run_seed: int) -> State:
        """Return the global parameters at the start of a run."""

    def initial_server_state(self) -> ServerState:
        """Return the server-side state beyond parameters (empty by default)."""
        return {}

    @abstractmethod
    def initial_private(self, run_seed: int, user: int) -> State:
        """Return the private parameters of a user that has not trained yet."""

    @abstractmethod
    def client_fit(
        self,
        global_state: State,
        private_state: State,
        server_state: ServerState,
        user: int,
        train_items: np.ndarray,
        run_seed: int,
        round_num: int,
        is_first_participation: bool,
    ) -> FitResult:
        """Run one participation of one client and return its result."""

    @abstractmethod
    def client_scores(
        self,
        global_state: State,
        private_state: State,
        server_state: ServerState,
        user: int,
        candidates: np.ndarray,
    ) -> np.ndarray:
        """Return one score per candidate, before any squashing."""

    def update_server_state(
        self,
        server_state: ServerState,
        results: Sequence[FitResult],
        weights: np.ndarray,
    ) -> ServerState:
        """Update the server-side state after a round (unchanged by default)."""
        return server_state
