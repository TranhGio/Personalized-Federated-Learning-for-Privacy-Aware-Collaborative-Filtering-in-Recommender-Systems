"""A tiny method for exercising the protocol v2 transport and server loop."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from fedrec_foundation.v2.method import FitResult, Method, State


class ToyMethod(Method):
    """Global: an item table, a user table (own rows) and a scalar. Private: a 2-vector.

    Fitting adds 1 to the item rows of the user's training items, to the user's
    own row and to the private vector, and adds the user index to the scalar; a
    client's weight under ``num_positives`` is ``user + 1``. The server state
    counts the rounds. With a bundle, the user's test item scores highest and
    its validation item lowest, so the expected ranks are known. Everything the
    method is given is recorded in ``fitted`` and ``scored``.
    """

    name = "toy"
    item_side_keys = ("table",)
    own_row_keys = ("user_table",)

    def __init__(self, num_users: int, num_items: int, bundle=None,
                 nan_user: Optional[int] = None, short_user: Optional[int] = None) -> None:
        self.num_users, self.num_items = num_users, num_items
        self.bundle, self.nan_user, self.short_user = bundle, nan_user, short_user
        self.fitted: List[Tuple[int, int, float]] = []          # (user, round, server rounds seen)
        self.scored: List[Tuple[int, List[float], List[int], float, float]] = []

    def initial_global(self, run_seed: int) -> State:
        return {
            "table": torch.zeros(self.num_items, 2),
            "user_table": torch.zeros(self.num_users, 1),
            "scalar": torch.tensor([float(run_seed)]),
        }

    def initial_server_state(self) -> Dict[str, np.ndarray]:
        return {"rounds": np.array([0.0])}

    def initial_private(self, run_seed: int, user: int) -> State:
        return {"vec": torch.tensor([float(user), float(run_seed)])}

    def client_fit(self, global_state, private_state, server_state, user, train_items,
                   run_seed, round_num, is_first_participation) -> FitResult:
        self.fitted.append((int(user), int(round_num), float(server_state["rounds"][0])))
        table = global_state["table"].clone()
        table[torch.as_tensor(train_items, dtype=torch.long)] += 1.0
        return FitResult(
            user=user,
            global_update={"table": table, "scalar": global_state["scalar"] + float(user)},
            own_rows={"user_table": global_state["user_table"][user] + 1.0},
            private_state={"vec": private_state["vec"] + 1.0},
            num_examples=int(user) + 1,
            train_loss=float(round_num),
            uploads={"first": np.array([float(is_first_participation)])},
        )

    def client_scores(self, global_state, private_state, server_state, user, candidates) -> np.ndarray:
        self.scored.append((
            int(user), private_state["vec"].tolist(), [int(c) for c in candidates],
            float(global_state["scalar"][0]), float(server_state["rounds"][0]),
        ))
        items = np.asarray(candidates)
        scores = global_state["table"][torch.as_tensor(items, dtype=torch.long)].sum(dim=1).numpy().astype(np.float64)
        if self.bundle is not None:
            scores = np.zeros(len(items))
            scores[items == int(self.bundle.split.test_item[user])] = 10.0
            scores[items == int(self.bundle.split.valid_item[user])] = -1.0
        if user == self.nan_user:
            scores[0] = np.nan
        if user == self.short_user:
            scores = scores[:-1]
        return scores

    def update_server_state(self, server_state, results, weights):
        return {"rounds": server_state["rounds"] + 1.0}
