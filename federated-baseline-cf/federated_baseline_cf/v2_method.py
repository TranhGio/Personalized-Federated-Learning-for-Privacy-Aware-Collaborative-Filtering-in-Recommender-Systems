"""The Baseline method (everything shared) under protocol v2.

Defines the method for ``fedrec_foundation.v2``. The model and the training are
this module's own ``BPRMF`` and ``train_bpr_mf``, called unchanged. The user
table is global: a client changes only its own row of it and the server
averages the table plainly over all sampled clients, which is what defines the
all-global placement. A client therefore uploads its own row instead of the
whole table; the aggregate is the same.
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
from federated_baseline_cf.models.bpr_mf import BPRMF
from federated_baseline_cf.task import train_bpr_mf

USER_KEYS: Tuple[str, ...] = ("user_embeddings.weight", "user_bias.weight")
SHARED_KEYS: Tuple[str, ...] = ("item_embeddings.weight", "item_bias.weight", "global_bias")


class BaselineMethod(Method):
    """User table, item table and biases all shared; BPR loss.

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

    name = "baseline"
    item_side_keys = ("item_embeddings.weight", "item_bias.weight")
    own_row_keys = USER_KEYS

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

    def _model(self, global_state: State) -> BPRMF:
        model = BPRMF(
            num_users=self.num_users, num_items=self.num_items,
            embedding_dim=self.embedding_dim, dropout=self.dropout, use_bias=True,
        )
        model.load_state_dict({key: global_state[key] for key in USER_KEYS + SHARED_KEYS}, strict=True)
        return model

    def initial_global(self, run_seed: int) -> State:
        table, bias = initial_item_tables(run_seed, self.num_items, self.embedding_dim)
        users = range(self.num_users)
        return {
            "user_embeddings.weight": torch.stack(
                [initial_user_vector(run_seed, u, self.embedding_dim, self.num_users) for u in users]
            ),
            "user_bias.weight": torch.stack([initial_user_bias(run_seed, u) for u in users]),
            "item_embeddings.weight": table,
            "item_bias.weight": bias,
            "global_bias": torch.zeros(1),
        }

    def initial_private(self, run_seed: int, user: int) -> State:
        return {}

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
        model = self._model(global_state)
        batches = SeededBatches(user, train_items, self.batch_size, np_rng(run_seed, user, round_num, "dataloader"))
        loss = train_bpr_mf(
            model, batches, self.local_epochs, self.lr, self.device,
            weight_decay=0.0, num_negatives=self.num_negatives, proximal_mu=0.0,
            run_seed=run_seed, user_idx=user, round_num=round_num,
            exclude_items=np.asarray(train_items),  # training items only
            rng=np_rng(run_seed, user, round_num, "train_neg"),
        )
        state: Dict[str, torch.Tensor] = model.state_dict()
        return FitResult(
            user=int(user),
            global_update={key: state[key].detach().cpu().clone() for key in SHARED_KEYS},
            own_rows={key: state[key][user].detach().cpu().clone() for key in USER_KEYS},
            private_state={},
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
        # One model is kept for scoring and reloaded whenever any other global tensor object
        # arrives (the server loop creates new tensors at every aggregation).
        tensors = tuple(global_state[key] for key in USER_KEYS + SHARED_KEYS)
        if self._scoring_model is None or any(a is not b for a, b in zip(self._scoring_globals, tensors)):
            self._scoring_model = self._model(global_state).to(self.device)
            self._scoring_model.eval()
            self._scoring_globals = tensors
        items = torch.as_tensor(np.asarray(candidates), dtype=torch.long, device=self.device)
        users = torch.full_like(items, int(user))
        with torch.no_grad():
            scores = self._scoring_model(users, items, neg_item_ids=None)
        return scores.detach().cpu().numpy().astype(np.float64)
