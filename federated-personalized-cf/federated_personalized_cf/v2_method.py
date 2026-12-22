"""The Personalized method (private user vector) under protocol v2.

Defines the method for ``fedrec_foundation.v2``: how its parameters start, one
client participation and the scoring of a candidate list. The model and the
training are this module's own ``BPRMF`` (single-row) and ``train_bpr_mf``,
called unchanged; only the protocol around them differs from ``client_app.py``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from fedrec_foundation.rng import np_rng
from fedrec_foundation.v2.method import FitResult, Method, ServerState, State
from fedrec_foundation.v2.seeding import (
    SeededBatches,
    initial_item_tables,
    initial_user_bias,
    initial_user_vector,
    seed_torch,
)
from federated_personalized_cf.models.bpr_mf import BPRMF
from federated_personalized_cf.task import train_bpr_mf

GLOBAL_KEYS: Tuple[str, ...] = ("item_embeddings.weight", "item_bias.weight", "global_bias")
PRIVATE_KEYS: Tuple[str, ...] = ("local_user_row", "local_user_bias")


def _cpu(state: Dict[str, torch.Tensor], keys: Tuple[str, ...]) -> State:
    return {key: state[key].detach().cpu().clone() for key in keys}


class PersonalizedMethod(Method):
    """Item table shared, user vector private; BPR loss.

    Parameters
    ----------
    num_users, num_items : int
        Sizes of the population and the catalogue.
    embedding_dim : int
    dropout : float
    local_epochs : int
    lr : float
        Adam learning rate.
    batch_size : int
    num_negatives : int
        Training negatives per positive.
    device : str
    """

    name = "personalized"
    item_side_keys = ("item_embeddings.weight", "item_bias.weight")
    own_row_keys = ()

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        dropout: float = 0.1,
        local_epochs: int = 1,
        lr: float = 0.005,
        batch_size: int = 256,
        num_negatives: int = 1,
        device: str = "cpu",
    ) -> None:
        if local_epochs < 1 or batch_size < 1 or num_negatives < 1 or embedding_dim < 1:
            raise ValueError("local_epochs, batch_size, num_negatives and embedding_dim must be positive")
        if lr <= 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("lr must be positive and dropout in [0, 1)")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.dropout = float(dropout)
        self.local_epochs = int(local_epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.num_negatives = int(num_negatives)
        self.device = device
        self._scoring_model: Optional[BPRMF] = None
        self._scoring_globals: Tuple[torch.Tensor, ...] = ()

    def _model(self, global_state: State, private_state: State) -> BPRMF:
        model = BPRMF(
            num_users=self.num_users, num_items=self.num_items,
            embedding_dim=self.embedding_dim, dropout=self.dropout, use_bias=True,
        )
        model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
        model.set_local_parameters({key: private_state[key] for key in PRIVATE_KEYS}, strict=True)
        return model

    def initial_global(self, run_seed: int) -> State:
        table, bias = initial_item_tables(run_seed, self.num_items, self.embedding_dim)
        return {"item_embeddings.weight": table, "item_bias.weight": bias, "global_bias": torch.zeros(1)}

    def initial_private(self, run_seed: int, user: int) -> State:
        return {
            "local_user_row": initial_user_vector(run_seed, user, self.embedding_dim, self.num_users),
            "local_user_bias": initial_user_bias(run_seed, user),
        }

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
        seed_torch(run_seed, user, round_num)
        model = self._model(global_state, private_state)
        batches = SeededBatches(user, train_items, self.batch_size, np_rng(run_seed, user, round_num, "dataloader"))
        loss = train_bpr_mf(
            model, batches, self.local_epochs, self.lr, self.device,
            weight_decay=0.0, num_negatives=self.num_negatives, proximal_mu=0.0,
            run_seed=run_seed, user_idx=user, round_num=round_num,
            exclude_items=train_items,  # training items only: validation and test items can be drawn
            rng=np_rng(run_seed, user, round_num, "train_neg"),
        )
        state = model.state_dict()
        return FitResult(
            user=int(user),
            global_update=_cpu(state, GLOBAL_KEYS),
            private_state=_cpu(state, PRIVATE_KEYS),
            num_examples=int(len(train_items)),
            train_loss=float(loss),
        )

    def client_scores(
        self,
        global_state: State,
        private_state: State,
        server_state: ServerState,
        user: int,
        candidates: np.ndarray,
    ) -> np.ndarray:
        # One model is kept for scoring: building one per call costs more than the scoring.
        # The global parameters are reloaded whenever any other global tensor object arrives
        # (the server loop creates new tensors at every aggregation).
        tensors = tuple(global_state[key] for key in GLOBAL_KEYS)
        if self._scoring_model is None:
            self._scoring_model = self._model(global_state, private_state).to(self.device)
            self._scoring_globals = tensors
        elif any(a is not b for a, b in zip(self._scoring_globals, tensors)):
            self._scoring_model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
            self._scoring_globals = tensors
        self._scoring_model.set_local_parameters({key: private_state[key] for key in PRIVATE_KEYS}, strict=True)
        items = torch.as_tensor(np.asarray(candidates), dtype=torch.long, device=self.device)
        return self._scoring_model.predict(items).detach().cpu().numpy().astype(np.float64)
