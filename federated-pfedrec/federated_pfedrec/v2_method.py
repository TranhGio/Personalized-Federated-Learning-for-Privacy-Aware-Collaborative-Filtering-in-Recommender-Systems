"""PFedRec (private scoring head, shared item table) under protocol v2.

Defines the method for ``fedrec_foundation.v2``. The model and the training are
this module's own ``PFedRecMLP``, ``prepare_user_train_data`` and
``train_pfedrec_single_user``, called unchanged; only the protocol around them
differs from ``client_app.py``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from fedrec_foundation.v2.method import FitResult, Method, NonFiniteTraining, ServerState, State
from fedrec_foundation.v2.seeding import seed_torch
from federated_pfedrec.models.pfedrec_mlp import PFedRecMLP
from federated_pfedrec.task import prepare_user_train_data, train_pfedrec_single_user

GLOBAL_KEYS: Tuple[str, ...] = ("embedding_item.weight", "affine_output.bias")
PRIVATE_KEYS: Tuple[str, ...] = ("affine_output.weight",)


class PFedRecMethod(Method):
    """Item table and head bias shared, head weight private; BCE loss, two SGD passes per batch.

    Parameters
    ----------
    num_users, num_items : int
        Sizes of the population and the catalogue.
    latent_dim : int
    local_epochs : int
    lr : float
        Learning rate of the head; the item table uses ``lr * num_items * lr_eta``.
    lr_eta : float
    batch_size : int
    num_negatives : int
        Training negatives per positive, drawn once per participation.
    device : str
    """

    name = "pfedrec"
    item_side_keys = ("embedding_item.weight",)
    own_row_keys = ()
    # The paper, the module (weight-policy = "uniform") and the cited run average the clients uniformly.
    default_weight_policy = "uniform"

    def __init__(
        self,
        num_users: int,
        num_items: int,
        latent_dim: int = 32,
        local_epochs: int = 1,
        lr: float = 0.1,
        lr_eta: float = 80.0,
        batch_size: int = 256,
        num_negatives: int = 4,
        device: str = "cpu",
    ) -> None:
        if local_epochs < 1 or batch_size < 1 or num_negatives < 1 or latent_dim < 1:
            raise ValueError("local_epochs, batch_size, num_negatives and latent_dim must be positive")
        if lr <= 0 or lr_eta <= 0:
            raise ValueError("lr and lr_eta must be positive")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.local_epochs = int(local_epochs)
        self.lr = float(lr)
        self.lr_eta = float(lr_eta)
        self.batch_size = int(batch_size)
        self.num_negatives = int(num_negatives)
        self.device = device
        self._scoring_model: Optional[PFedRecMLP] = None
        self._scoring_globals: Tuple[torch.Tensor, ...] = ()

    def _model(self, global_state: State, private_state: State) -> PFedRecMLP:
        model = PFedRecMLP(num_items=self.num_items, latent_dim=self.latent_dim)
        model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
        model.set_local_parameters({key: private_state[key] for key in PRIVATE_KEYS}, strict=True)
        return model

    def initial_global(self, run_seed: int) -> State:
        seed_torch(run_seed, -1, -1)
        state = PFedRecMLP(num_items=self.num_items, latent_dim=self.latent_dim).state_dict()
        return {key: state[key].detach().clone() for key in GLOBAL_KEYS}

    def initial_private(self, run_seed: int, user: int) -> State:
        # The module's default initialisation of a fresh model, as a client that
        # has not trained yet has it; seeded per (run seed, user).
        seed_torch(run_seed, user, -1)
        state = PFedRecMLP(num_items=self.num_items, latent_dim=self.latent_dim).state_dict()
        return {key: state[key].detach().clone() for key in PRIVATE_KEYS}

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
        items, ratings = prepare_user_train_data(
            int(user), [int(i) for i in train_items],
            num_items=self.num_items, num_negatives=self.num_negatives,
            run_seed=run_seed, round_num=round_num,
            exclude_items=train_items,  # training items only: validation and test items can be drawn
        )
        try:
            loss = train_pfedrec_single_user(
                model, items, ratings, self.lr, self.lr_eta, self.num_items,
                self.local_epochs, self.batch_size, torch.device(self.device),
                l2_regularization=0.0, proximal_mu=0.0,
            )
        except RuntimeError as error:
            # The module's BCELoss refuses a NaN prediction with a RuntimeError. If the model no
            # longer gives finite predictions for this user's items, the training diverged: that
            # is an outcome of the configuration, reported as such. Anything else stays an error.
            with torch.no_grad():
                predictions = model(torch.as_tensor(np.asarray(items), dtype=torch.long, device=self.device))
            if bool(torch.isfinite(predictions).all()):
                raise
            raise NonFiniteTraining(f"user {int(user)}, round {int(round_num)}: {error}") from error
        state = model.state_dict()
        return FitResult(
            user=int(user),
            global_update={key: state[key].detach().cpu().clone() for key in GLOBAL_KEYS},
            private_state={key: state[key].detach().cpu().clone() for key in PRIVATE_KEYS},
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
        # One model is kept for scoring; the global parameters are reloaded whenever any other
        # global tensor object arrives (the server loop creates new tensors at every aggregation).
        tensors = tuple(global_state[key] for key in GLOBAL_KEYS)
        if self._scoring_model is None:
            self._scoring_model = self._model(global_state, private_state).to(self.device)
            self._scoring_model.eval()
            self._scoring_globals = tensors
        elif any(a is not b for a, b in zip(self._scoring_globals, tensors)):
            self._scoring_model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
            self._scoring_globals = tensors
        self._scoring_model.set_local_parameters({key: private_state[key] for key in PRIVATE_KEYS}, strict=True)
        items = torch.as_tensor(np.asarray(candidates), dtype=torch.long, device=self.device)
        with torch.no_grad():
            # The score before the sigmoid: a float32 sigmoid saturates to exactly 1 and creates ties.
            logits = self._scoring_model.affine_output(self._scoring_model.embedding_item(items)).squeeze(-1)
        return logits.detach().cpu().numpy().astype(np.float64)
