"""The Adaptive method under protocol v2.

Defines the method for ``fedrec_foundation.v2``. The model, the alpha rule and
the training are this module's own ``DualPersonalizedBPRMF``,
``compute_client_alpha`` and ``train_dual_personalized``, called unchanged and
in the order of ``client_app.py``; only the protocol around them differs.

The model is built for ONE user: a client's private state holds its own user
vector and bias, its private network and its fusion layer, not a table over all
users. The cited configuration is fixed: dual model, concat fusion,
hierarchical-conditional alpha with the module's default values, prototype
momentum 0.9, learnable per-user alpha off, item perturbation off, contrastive
term off.

Two variants differ only in how a client's private fusion layer starts
(``fusion_init``). ``"module"`` is the cited method: the module initialises
``nn.Linear(2, 1)`` with Xavier-uniform weights in [-1.41, 1.41], so about half
of the users start with a negative weight on the CF score and push the shared
item table the other way. ``"sum"`` starts every client from weights (1, 1) and
bias 0, i.e. the sum of the CF score and the private network's score; the layer
stays trainable.
"""
from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fedrec_foundation.rng import np_rng
from fedrec_foundation.split import PerUserStats
from fedrec_foundation.v2.method import FitResult, Method, ServerState, State
from fedrec_foundation.v2.seeding import (
    SeededBatches,
    initial_item_tables,
    initial_user_bias,
    initial_user_vector,
    seed_torch,
)
from federated_adaptive_personalized_cf.client_app import _build_alpha_configs
from federated_adaptive_personalized_cf.models.dual_personalized_bpr_mf import DualPersonalizedBPRMF
from federated_adaptive_personalized_cf.task import compute_client_alpha, train_dual_personalized

GLOBAL_KEYS: Tuple[str, ...] = ("item_embeddings.weight", "item_bias.weight", "global_bias")
PROTOTYPE_KEY = "global_prototype"
UPLOAD_KEY = "user_prototype"
FUSION_INITS: Tuple[str, ...] = ("module", "sum")

# The module's configuration of the cited run, by run-config key (a test compares it with pyproject.toml).
CITED_SETTINGS: Dict[str, object] = {
    "alpha-method": "hierarchical_conditional",
    "alpha-min": 0.1,
    "alpha-max": 0.95,
    "alpha-quantity-threshold": 100,
    "alpha-quantity-temperature": 0.05,
    "alpha-weight-quantity": 0.25,
    "alpha-weight-diversity": 0.35,
    "alpha-weight-coverage": 0.20,
    "alpha-weight-consistency": 0.20,
    "alpha-max-entropy": 3.0,
    "alpha-coverage-threshold": 100,
    "alpha-max-rating-std": 1.5,
    "alpha-hc-data-volume-weight": 0.55,
    "alpha-hc-preference-weight": 0.45,
    "alpha-hc-sparse-threshold": 20,
    "alpha-hc-sparse-penalty-max": 0.5,
    "alpha-hc-niche-diversity-threshold": 0.25,
    "alpha-hc-niche-quantity-threshold": 0.6,
    "alpha-hc-niche-bonus": 0.15,
    "alpha-hc-inconsistent-threshold": 0.3,
    "alpha-hc-inconsistent-penalty": 0.3,
    "alpha-hc-completionist-coverage": 0.7,
    "alpha-hc-completionist-diversity": 0.3,
    "alpha-hc-completionist-bonus": 0.1,
    "fusion-type": "concat",
    "mlp-hidden-dims": "512,256,128",
    "prototype-momentum": 0.9,
}


class AdaptiveMethod(Method):
    """Shared item table; private user vector blended with a population prototype; private network.

    Parameters
    ----------
    num_users, num_items : int
        Sizes of the population and the catalogue.
    user_stats : Dict[int, PerUserStats]
        Per-user training statistics of the bundle (inputs of the alpha rule).
    embedding_dim : int
    mlp_hidden_dims : Sequence[int]
        Hidden sizes of the private network.
    dropout : float
    local_epochs : int
    lr : float
        Adam learning rate.
    batch_size : int
    num_negatives : int
    prototype_momentum : float
        Momentum of the server-side exponential average of the user prototypes.
    fusion_init : str
        ``"module"`` (the cited method: Xavier-uniform fusion weights, negative
        on the CF score for about half of the users) or ``"sum"`` (weights 1
        and 1, bias 0).
    device : str
    """

    name = "adaptive"
    item_side_keys = ("item_embeddings.weight", "item_bias.weight")
    own_row_keys = ()

    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_stats: Dict[int, PerUserStats],
        embedding_dim: int = 64,
        mlp_hidden_dims: Union[int, Sequence[int]] = (512, 256, 128),
        dropout: float = 0.1,
        local_epochs: int = 1,
        lr: float = 0.005,
        batch_size: int = 256,
        num_negatives: int = 1,
        prototype_momentum: float = 0.9,
        fusion_init: str = "module",
        device: str = "cpu",
    ) -> None:
        if local_epochs < 1 or batch_size < 1 or num_negatives < 1 or embedding_dim < 1:
            raise ValueError("local_epochs, batch_size, num_negatives and embedding_dim must be positive")
        if lr <= 0 or not 0.0 <= dropout < 1.0 or not 0.0 <= prototype_momentum < 1.0:
            raise ValueError("lr must be positive, dropout and prototype_momentum in [0, 1)")
        if fusion_init not in FUSION_INITS:
            raise ValueError(f"fusion_init must be one of {FUSION_INITS}, got {fusion_init!r}")
        if isinstance(mlp_hidden_dims, int):
            mlp_hidden_dims = (mlp_hidden_dims,)
        if len(mlp_hidden_dims) == 0 or any(int(h) < 1 for h in mlp_hidden_dims):
            raise ValueError("mlp_hidden_dims must hold positive sizes")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.user_stats = user_stats
        self.embedding_dim = int(embedding_dim)
        self.mlp_hidden_dims = tuple(int(h) for h in mlp_hidden_dims)
        self.dropout = float(dropout)
        self.local_epochs = int(local_epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.num_negatives = int(num_negatives)
        self.prototype_momentum = float(prototype_momentum)
        self.fusion_init = str(fusion_init)
        self.device = device
        # The legacy client's own construction of the alpha rule, fed with the cited settings.
        _, self._alpha_config, self._hc_config = _build_alpha_configs(SimpleNamespace(run_config=dict(CITED_SETTINGS)))
        self._scoring_model: Optional[DualPersonalizedBPRMF] = None
        self._scoring_globals: Tuple[torch.Tensor, ...] = ()

    # ------------------------------------------------------------------ helpers

    def _empty_model(self) -> DualPersonalizedBPRMF:
        return DualPersonalizedBPRMF(
            num_users=1, num_items=self.num_items, embedding_dim=self.embedding_dim,
            mlp_hidden_dims=list(self.mlp_hidden_dims), dropout=self.dropout,
            use_bias=True, fusion_type="concat",
        )

    def _model(self, global_state: State, private_state: State) -> DualPersonalizedBPRMF:
        model = self._empty_model()
        model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
        model.set_local_parameters(dict(private_state), strict=True)
        return model

    def _set_blend(self, model: DualPersonalizedBPRMF, server_state: ServerState, user: int) -> None:
        model.set_alpha(self.alpha_of(user))
        if PROTOTYPE_KEY in server_state:
            model.set_global_prototype(torch.as_tensor(server_state[PROTOTYPE_KEY], dtype=torch.float32))
        else:
            model.clear_global_prototype()

    def alpha_of(self, user: int) -> float:
        """Return the user's personalisation level from its training statistics (the legacy client's rule)."""
        return float(compute_client_alpha({int(user): asdict(self.user_stats[int(user)])}, self._alpha_config, self._hc_config))

    # ------------------------------------------------------------------ method interface

    def initial_global(self, run_seed: int) -> State:
        table, bias = initial_item_tables(run_seed, self.num_items, self.embedding_dim)
        return {"item_embeddings.weight": table, "item_bias.weight": bias, "global_bias": torch.zeros(1)}

    def initial_private(self, run_seed: int, user: int) -> State:
        # Private network and fusion layer: the module's initialisation, seeded per (run seed, user).
        # User vector and bias: the draw shared by the three BPR-based methods.
        seed_torch(run_seed, user, -1)
        private: State = dict(self._empty_model().get_local_parameters())
        private["user_embeddings.weight"] = initial_user_vector(
            run_seed, user, self.embedding_dim, self.num_users
        ).unsqueeze(0)
        private["user_bias.weight"] = initial_user_bias(run_seed, user).reshape(1, 1)
        if self.fusion_init == "sum":
            # Corrected variant: start from CF score + network score for every user.
            private["fusion_layer.weight"] = torch.ones_like(private["fusion_layer.weight"])
            private["fusion_layer.bias"] = torch.zeros_like(private["fusion_layer.bias"])
        return private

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
        model = self._model(global_state, private_state).to(self.device)
        self._set_blend(model, server_state, user)
        # The one-user model indexes its user by 0; the draws are seeded with the real user index.
        batches = SeededBatches(0, train_items, self.batch_size, np_rng(run_seed, user, round_num, "dataloader"))
        loss = train_dual_personalized(
            model, batches, self.local_epochs, self.lr, self.device,
            weight_decay=0.0, num_negatives=self.num_negatives, proximal_mu=0.0, contrastive_lambda=0.0,
            run_seed=run_seed, user_idx=0, round_num=round_num,
            exclude_items=train_items,  # training items only: validation and test items can be drawn
            rng=np_rng(run_seed, user, round_num, "train_neg"),
            is_cold_round=is_first_participation,
        )
        state = model.state_dict()
        return FitResult(
            user=int(user),
            global_update={key: state[key].detach().cpu().clone() for key in GLOBAL_KEYS},
            private_state={key: state[key].detach().cpu().clone() for key in private_state},
            num_examples=int(len(train_items)),
            train_loss=float(loss),
            uploads={UPLOAD_KEY: model.compute_user_prototype(0).detach().cpu().numpy()},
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
        # global tensor object arrives, the private ones, alpha and the prototype at every call.
        tensors = tuple(global_state[key] for key in GLOBAL_KEYS)
        if self._scoring_model is None:
            self._scoring_model = self._model(global_state, private_state).to(self.device)
            self._scoring_globals = tensors
        else:
            if any(a is not b for a, b in zip(self._scoring_globals, tensors)):
                self._scoring_model.set_global_parameters({key: global_state[key] for key in GLOBAL_KEYS})
                self._scoring_globals = tensors
            self._scoring_model.set_local_parameters(dict(private_state), strict=True)
        self._set_blend(self._scoring_model, server_state, user)
        items = torch.as_tensor(np.asarray(candidates), dtype=torch.long, device=self.device)
        scores = self._scoring_model.predict(torch.zeros_like(items), items)
        return scores.detach().cpu().numpy().astype(np.float64)

    def update_server_state(
        self,
        server_state: ServerState,
        results: Sequence[FitResult],
        weights: np.ndarray,
    ) -> ServerState:
        new = np.zeros(self.embedding_dim, dtype=np.float64)
        for result, weight in zip(results, weights):
            new += float(weight) * np.asarray(result.uploads[UPLOAD_KEY], dtype=np.float64)
        if PROTOTYPE_KEY in server_state:
            momentum = self.prototype_momentum
            new = momentum * np.asarray(server_state[PROTOTYPE_KEY], dtype=np.float64) + (1.0 - momentum) * new
        updated = dict(server_state)
        updated[PROTOTYPE_KEY] = new.astype(np.float32)
        return updated
