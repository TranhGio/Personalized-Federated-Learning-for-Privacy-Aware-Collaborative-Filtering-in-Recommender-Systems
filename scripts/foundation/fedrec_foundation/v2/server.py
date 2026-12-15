"""The server loop of protocol v2: one implementation for every method.

Per round: sample clients from the run seed, train them, aggregate, update the
method's server state. At a fixed cadence the round's clients are scored
(learning curves only). After the last round every user is scored with the
private state it holds then. Nothing is selected on the test item: there is no
best round, no restore and no final extra epoch; and in the default mode
(``targets="valid"``) the test lists are not scored at all.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import math
import platform
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

import fedrec_foundation
from fedrec_foundation.rng import server_rng
from fedrec_foundation.v2.aggregate import (
    WEIGHT_POLICIES,
    aggregate_mean,
    aggregate_own_rows,
    aggregate_rowwise,
    client_weights,
)
from fedrec_foundation.v2.bundle import BundleV2, array_sha256
from fedrec_foundation.v2.method import NonFiniteTraining, Method, ServerState, State
from fedrec_foundation.v2.ranking import (
    hit_at_k,
    ndcg_at_k,
    per_user_frame,
    rank_of_target,
    summarise,
    write_per_user_csv,
)
from fedrec_foundation.v2.transport import Transport

RESULTS_SCHEMA_VERSION: int = 2
_ITEM_AGGREGATIONS = ("mean", "rowwise")
_SAVE_STATES = ("all", "last", "none")
_TARGETS = {"valid": ("valid",), "both": ("valid", "test")}


@dataclass
class RunConfig:
    """Configuration of one protocol v2 run.

    Attributes
    ----------
    method : str
        Name of the method (recorded; the method object is passed separately).
    run_seed : int
    num_rounds : int
    fraction_train : float
        Fraction of the users sampled per round.
    eval_every : int
        Cadence of the in-loop scores, 1 to 5 rounds.
    weight_policy : str
        ``"num_positives"`` or ``"uniform"``.
    item_aggregation : str
        ``"mean"`` (plain averaging) or ``"rowwise"`` for the item-side tables.
    targets : str
        ``"valid"``: only the validation lists are scored and written (tuning,
        pilots). ``"both"``: validation and test lists (registered final runs).
    save_states : str
        ``"none"``, ``"last"`` or ``"all"`` (global state of every round); with
        ``"last"`` or ``"all"`` the private states are also dumped.
    device : str
        Device the method computes on (recorded).
    transport : str
        ``"in_process"`` (lean runner) or ``"flower"`` (recorded).
    run_id, run_label : str
        Identity and free label of the run (recorded).
    hparams : Dict[str, Any]
        The method's hyper-parameters, recorded in the results file.
    """

    method: str
    run_seed: int
    num_rounds: int = 100
    fraction_train: float = 0.1
    eval_every: int = 5
    weight_policy: str = "num_positives"
    item_aggregation: str = "mean"
    targets: str = "valid"
    save_states: str = "none"
    device: str = "cpu"
    transport: str = "in_process"
    run_id: str = ""
    run_label: str = ""
    hparams: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be at least 1, got {self.num_rounds}")
        if not 0.0 < self.fraction_train <= 1.0:
            raise ValueError(f"fraction_train must be in (0, 1], got {self.fraction_train}")
        if not 1 <= self.eval_every <= 5:
            raise ValueError(f"eval_every must be between 1 and 5, got {self.eval_every}")
        if self.weight_policy not in WEIGHT_POLICIES:
            raise ValueError(f"weight_policy must be one of {WEIGHT_POLICIES}, got {self.weight_policy!r}")
        if self.item_aggregation not in _ITEM_AGGREGATIONS:
            raise ValueError(f"item_aggregation must be one of {_ITEM_AGGREGATIONS}, got {self.item_aggregation!r}")
        if self.targets not in _TARGETS:
            raise ValueError(f"targets must be one of {sorted(_TARGETS)}, got {self.targets!r}")
        if self.save_states not in _SAVE_STATES:
            raise ValueError(f"save_states must be one of {_SAVE_STATES}, got {self.save_states!r}")


def _source_dirs(method: Method, extra: Sequence[Path] = ()) -> List[Path]:
    """The code a run depends on: the foundation package, the method's package, and any extra ones."""
    dirs = [Path(fedrec_foundation.__file__).resolve().parent]
    try:
        dirs.append(Path(inspect.getfile(type(method))).resolve().parent)
    except (TypeError, OSError):
        pass
    return dirs + [Path(d).resolve() for d in extra]


def _all_finite(state: Dict[str, torch.Tensor]) -> bool:
    """True if every tensor of a global state is finite."""
    return all(bool(torch.isfinite(value).all()) for value in state.values())


def _state_sha256(named: Dict[str, Any]) -> str:
    """One hash over named arrays or tensors (keys in sorted order)."""
    digest = hashlib.sha256()
    for key in sorted(named):
        value = named[key]
        array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        digest.update(key.encode("utf-8") + b"=" + array_sha256(array).encode("ascii") + b";")
    return digest.hexdigest()


def _environment(method: Method, extra_source_dirs: Sequence[Path] = ()) -> Dict[str, Any]:
    """Where and with what code a run was produced.

    Results are reproducible for a fixed machine, device, thread count and
    library build: floating-point sums differ between thread counts and between
    CPU and GPU, so all of these are recorded with the code revision.
    """
    dirs = _source_dirs(method, extra_source_dirs)
    digest = hashlib.sha256()
    for directory in dirs:
        for path in sorted(directory.rglob("*.py")):
            digest.update(str(path.relative_to(directory)).encode("utf-8") + b";")
            digest.update(path.read_bytes())

    def git(*args: str) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True, cwd=str(dirs[0])
            ).stdout
        except Exception:  # not a checkout or git missing: provenance unknown, the run is not blocked
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=all", "--", *[str(d) for d in dirs])
    return {
        "git_commit": commit.strip() if commit else "unknown",
        "git_dirty": bool(status.strip()) if status is not None else True,
        "source_sha256": digest.hexdigest(),
        "torch_threads": int(torch.get_num_threads()),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "hostname": socket.gethostname(),
    }


def _aggregate(method: Method, config: RunConfig, old: State, results: Sequence, weights: np.ndarray) -> State:
    new: State = {}
    for key, tensor in old.items():
        if key in method.own_row_keys:
            new[key] = aggregate_own_rows(tensor, [(r.user, r.own_rows[key]) for r in results], weights)
        elif key in method.item_side_keys and config.item_aggregation == "rowwise":
            new[key] = aggregate_rowwise(tensor, [r.global_update[key] for r in results], weights)
        else:
            new[key] = aggregate_mean([r.global_update[key] for r in results], weights)
    return new


def _ranks(
    transport: Transport, bundle: BundleV2, users: Sequence[int],
    global_state: State, server_state: ServerState, target: str,
) -> Tuple[Dict[int, int], List[int]]:
    """Rank the target of every user; users with a non-finite score are returned separately.

    Any other defect of a score vector (wrong length, wrong shape) raises.
    """
    lists = bundle.lists
    positions = lists.valid_pos_index if target == "valid" else lists.test_pos_index
    width = (lists.valid_candidates if target == "valid" else lists.test_candidates).shape[1]
    scores = transport.score(users, global_state, server_state, target)
    ranks: Dict[int, int] = {}
    nonfinite: List[int] = []
    for user in users:
        vector = np.asarray(scores[int(user)], dtype=np.float64)
        if vector.shape != (width,):
            raise ValueError(
                f"user {int(user)}: expected {width} scores for the {target} list, got shape {vector.shape}"
            )
        if not bool(np.isfinite(vector).all()):
            nonfinite.append(int(user))
            continue
        ranks[int(user)] = rank_of_target(vector, int(positions[int(user)]))
    return ranks, nonfinite


def _mean(values: Sequence[float]) -> Optional[float]:
    return float(np.mean(values)) if len(values) > 0 else None


def _json_safe(value: Any) -> Any:
    """Replace NaN / infinity by None so that the results file is standard JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run_protocol_v2(
    method: Method,
    transport: Transport,
    bundle: BundleV2,
    config: RunConfig,
    out_dir: Path,
    on_round: Optional[Callable[[Dict[str, Any]], None]] = None,
    extra_source_dirs: Sequence[Path] = (),
    environment_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one method under protocol v2 and write its outputs.

    Parameters
    ----------
    method : Method
    transport : Transport
    bundle : BundleV2
    config : RunConfig
    out_dir : Path
        Receives ``results.json``, ``per_user.csv`` (+ sidecar) and, if states
        are saved, the global states and the private states.
    on_round : Optional[Callable[[Dict[str, Any]], None]]
        Called after every round with ``round``, ``num_rounds``, ``train_loss``
        and ``in_loop`` (that round's in-loop scores, or None); for logging.
    extra_source_dirs : Sequence[Path]
        Further code directories to fold into the recorded source hash and the
        dirty-tree flag (the Flower app's own package).
    environment_extra : Optional[Dict[str, Any]]
        Further facts to record under ``environment`` (library versions of a transport).

    Returns
    -------
    Dict[str, Any]
        The content of ``results.json``. ``status`` is ``"ok"`` or
        ``"invalid_nonfinite"``; in the second case ``per_user.csv`` is not
        written and ``nonfinite_users`` lists the users concerned.

    Raises
    ------
    FileExistsError
        If ``out_dir`` already holds a ``results.json``.
    ValueError
        If a client returns a malformed score vector.
    """
    out_dir = Path(out_dir)
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir / 'results.json'} exists; a run is never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)

    split = bundle.split
    num_users = split.num_users
    per_round = max(1, int(num_users * config.fraction_train))
    contract = str(bundle.index["contract_sha256"])
    targets = _TARGETS[config.targets]
    environment = _environment(method, extra_source_dirs)
    environment.update(environment_extra or {})
    started = time.time()

    global_state = method.initial_global(config.run_seed)
    server_state = method.initial_server_state()
    sampler = server_rng(config.run_seed)

    selected_per_round: List[List[int]] = []
    train_loss_per_round: List[float] = []
    in_loop: List[Dict[str, Any]] = []
    nonfinite_users: Set[int] = set()
    warnings: List[str] = []

    failed_round: Optional[int] = None
    failure: Optional[str] = None

    for round_num in range(1, config.num_rounds + 1):
        selected = sampler.sample(range(num_users), per_round)
        selected_per_round.append([int(u) for u in selected])
        try:
            results = transport.fit(selected, global_state, server_state, config.run_seed, round_num)
        except NonFiniteTraining as error:
            # A divergence is an outcome of the configuration: the run ends as invalid, nothing is scored.
            failed_round, failure = round_num, f"training reported non-finite values: {error}"
            break
        weights = client_weights([r.num_examples for r in results], config.weight_policy)
        new_global = _aggregate(method, config, global_state, results, weights)
        server_state = method.update_server_state(server_state, results, weights)
        global_state = new_global
        train_loss_per_round.append(float(sum(w * r.train_loss for w, r in zip(weights, results))))
        if not _all_finite(global_state):
            failed_round, failure = round_num, "the aggregated global state holds non-finite values"
            break

        # The state is on disk before anything is scored with it.
        if config.save_states == "all" or (config.save_states == "last" and round_num == config.num_rounds):
            torch.save(
                {k: v.detach().cpu() for k, v in global_state.items()},
                str(out_dir / f"global_state_round_{round_num:03d}.pt"),
            )
            if server_state:
                np.savez(str(out_dir / f"server_state_round_{round_num:03d}.npz"), **server_state)

        if round_num % config.eval_every == 0 or round_num == config.num_rounds:
            users = sorted(int(u) for u in selected)
            row: Dict[str, Any] = {"round": round_num, "n": len(users)}
            for target in targets:
                ranks, bad = _ranks(transport, bundle, users, global_state, server_state, target)
                nonfinite_users.update(bad)
                row[f"{target}_hr10"] = _mean([hit_at_k(r) for r in ranks.values()])
                row[f"{target}_ndcg10"] = _mean([ndcg_at_k(r) for r in ranks.values()])
            in_loop.append(row)

        if on_round is not None:
            scored = in_loop[-1] if in_loop and in_loop[-1]["round"] == round_num else None
            on_round({"round": round_num, "num_rounds": config.num_rounds,
                      "train_loss": train_loss_per_round[-1], "in_loop": scored})

    if config.save_states != "none":
        try:
            note = transport.save_private_states(out_dir / "private_states.pt")
            if note:
                warnings.append(str(note))
        except OSError as error:  # a full disk must not cost the run its results
            warnings.append(f"private states were not saved: {error}")

    everyone = list(range(num_users))
    final_ranks: Dict[str, Dict[int, int]] = {}
    if failed_round is None:
        for target in targets:
            final_ranks[target], bad = _ranks(transport, bundle, everyone, global_state, server_state, target)
            nonfinite_users.update(bad)

    sampled = {u for users in selected_per_round for u in users}
    payload: Dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "status": "ok" if failed_round is None and not nonfinite_users else "invalid_nonfinite",
        "failed_round": failed_round,
        "failure": failure,
        "method": method.name,
        "config": asdict(config),
        "bundle_contract": contract,
        "environment": environment,
        "transport": transport.describe(),
        "final_global_sha256": _state_sha256(global_state),
        "final_server_state_sha256": _state_sha256(server_state),
        "num_users": num_users,
        "clients_per_round": per_round,
        "selected_clients_per_round": selected_per_round,
        "train_loss_per_round": train_loss_per_round,
        "in_loop": in_loop,
        "never_sampled_users": sorted(set(everyone) - sampled),
        "nonfinite_users": sorted(nonfinite_users),
        "warnings": warnings,
        "summary": None,
        "wall_clock_seconds": None,
    }
    if failed_round is None and not nonfinite_users:
        frame = per_user_frame(
            everyone,
            split.user_group,
            [final_ranks["valid"][u] for u in everyone],
            [final_ranks["test"][u] for u in everyone] if "test" in final_ranks else None,
            num_users,
        )
        write_per_user_csv(
            out_dir / "per_user.csv", frame, contract,
            extra={
                "method": method.name,
                "run_seed": config.run_seed,
                "config": asdict(config),
                "source_sha256": environment["source_sha256"],
                "git_commit": environment["git_commit"],
                "git_dirty": environment["git_dirty"],
            },
        )
        payload["summary"] = summarise(frame)
    payload["wall_clock_seconds"] = round(time.time() - started, 1)
    payload = _json_safe(payload)
    # Whole or not at all: a killed process must not leave a cut-off file that looks like a finished run.
    partial = out_dir / "results.json.tmp"
    with open(partial, "w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, out_dir / "results.json")
    return payload
