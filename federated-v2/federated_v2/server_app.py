"""ServerApp of the protocol v2 Flower app.

Reads the run configuration, builds the method, discovers which node is which
user and runs ``fedrec_foundation.v2.server.run_protocol_v2`` over the Flower
transport. The loop, the aggregation, the scoring and the outputs are the ones
of the lean runner.

``flwr run`` exits with status 0 even when this app raises: a launcher must
decide success by ``results.json`` existing with ``status == "ok"``.

With ``wandb-enabled = true`` every round is logged to W&B and the run ends with
an ``[OK]`` or ``[CHECK]`` alert (``federated_v2.wandb_logging``); logging takes
no part in any result.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping

import torch
from flwr.app import Context
from flwr.serverapp import Grid, ServerApp

from fedrec_foundation.manifest import generate_run_id
from fedrec_foundation.paths import repo_root
from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, load_bundle_v2
from fedrec_foundation.v2.lean_run import build_method, effective_hparams, parse_overrides
from fedrec_foundation.v2.server import RunConfig, run_protocol_v2
from federated_v2.client_logic import private_state_dir
from federated_v2.transport import FlowerTransport, discover
from federated_v2.wandb_logging import WandbLog

app = ServerApp()
_ENV_RESULTS = "FEDREC_V2_RESULTS_DIR"


def results_root() -> Path:
    """``$FEDREC_V2_RESULTS_DIR`` if set, else ``<repo>/results/federated_v2``."""
    override = os.environ.get(_ENV_RESULTS, "")
    return Path(override) if override else repo_root() / "results" / "federated_v2"


# Flower does not type-check run-config overrides: 'unpinned="false"' arrives as a non-empty
# string, which bool() would turn into True. Every key is therefore read with its exact type.

def _flag(cfg: Mapping[str, Any], key: str) -> bool:
    value = cfg[key]
    if not isinstance(value, bool):
        raise TypeError(f"run-config {key} must be true or false without quotes, got {value!r}")
    return value


def _integer(cfg: Mapping[str, Any], key: str) -> int:
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"run-config {key} must be an integer, got {value!r}")
    return value


def _number(cfg: Mapping[str, Any], key: str) -> float:
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"run-config {key} must be a number, got {value!r}")
    return float(value)


def _text(cfg: Mapping[str, Any], key: str) -> str:
    value = cfg[key]
    if not isinstance(value, str):
        raise TypeError(f"run-config {key} must be a quoted string, got {value!r}")
    return value


def _log_round(info: Dict[str, Any]) -> None:
    """Print one line per round; must never raise (an exception here would kill the run)."""
    line = f"[v2] round {info['round']}/{info['num_rounds']}  train loss {info['train_loss']:.4f}"
    row = info.get("in_loop")
    if row is not None:
        ndcg, hr = row.get("valid_ndcg10"), row.get("valid_hr10")
        shown = "no finite score" if ndcg is None or hr is None else f"valid NDCG@10 {ndcg:.4f} HR@10 {hr:.4f}"
        line += f"  sampled clients: {shown}"
    print(line, flush=True)


def _library_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for name in ("flwr", "ray"):
        try:
            versions[f"{name}_version"] = str(__import__(name).__version__)
        except Exception:  # the version of an optional backend is provenance, not a requirement
            versions[f"{name}_version"] = "unknown"
    return versions


def run_server(grid: Any, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one method under protocol v2 over a Flower grid and return the results.

    Parameters
    ----------
    grid : flwr.serverapp.Grid
    cfg : Mapping[str, Any]
        The run configuration (``context.run_config``); every key is declared in ``pyproject.toml``.

    Returns
    -------
    Dict[str, Any]
        The content of the run's ``results.json``.

    Raises
    ------
    TypeError
        If a run-config value has the wrong type.
    RuntimeError
        If discovery or any exchange with the clients fails.
    """
    method_name = _text(cfg, "method")
    run_seed = _integer(cfg, "run-seed")
    num_rounds = _integer(cfg, "num-server-rounds")
    fraction_train = _number(cfg, "fraction-train")
    eval_every = _integer(cfg, "eval-every")
    weight_policy = _text(cfg, "weight-policy")
    item_aggregation = _text(cfg, "item-aggregation")
    targets = _text(cfg, "targets")
    save_states = _text(cfg, "save-states")
    overrides = parse_overrides(_text(cfg, "hparams").split())
    threads = _integer(cfg, "torch-threads")
    run_label = _text(cfg, "run-label")
    unpinned = _flag(cfg, "unpinned")
    timeout = _number(cfg, "message-timeout")
    wandb_enabled = _flag(cfg, "wandb-enabled")
    wandb_project = _text(cfg, "wandb-project")
    wandb_entity = _text(cfg, "wandb-entity")
    wandb_run_name = _text(cfg, "wandb-run-name")
    torch.set_num_threads(max(1, threads))

    bundle = load_bundle_v2(expected_contract=None if unpinned else EXPECTED_CONTRACT_SHA256)
    method = build_method(method_name, bundle, overrides, "cpu")
    run_id = generate_run_id()
    out_dir = results_root() / method_name / run_id
    config = RunConfig(
        method=method_name,
        run_seed=run_seed,
        num_rounds=num_rounds,
        fraction_train=fraction_train,
        eval_every=eval_every,
        weight_policy=weight_policy or method.default_weight_policy,
        item_aggregation=item_aggregation,
        targets=targets,
        save_states=save_states,
        device="cpu",
        transport="flower",
        run_id=run_id,
        run_label=run_label,
        hparams=effective_hparams(method),
    )
    print(f"[v2] method {method_name}, seed {run_seed}, run {run_id}", flush=True)
    print(f"[v2] results       {out_dir}", flush=True)
    print(f"[v2] private state {private_state_dir(run_id)}", flush=True)
    print(f"[v2] config {json.dumps({k: v for k, v in vars(config).items() if k != 'hparams'})}", flush=True)
    print(f"[v2] hyper-parameters {json.dumps(config.hparams)}", flush=True)

    # Opened before any client works: a run that cannot log as asked stops at its start.
    log = WandbLog.start(
        wandb_enabled, wandb_project, wandb_entity, wandb_run_name or f"{method_name}-seed{run_seed}-{run_id}",
        {**vars(config), "bundle_contract": str(bundle.index["contract_sha256"])},
    )

    def on_round(info: Dict[str, Any]) -> None:
        _log_round(info)
        log.round(info)

    try:
        node_of_user = discover(grid, bundle.split.num_users, timeout=timeout)
        transport = FlowerTransport(
            grid, node_of_user, run_id=run_id, run_seed=run_seed, method=method_name,
            hparams_json=json.dumps(overrides, sort_keys=True), threads=threads, unpinned=unpinned,
            timeout=timeout,
        )
        results = run_protocol_v2(
            method, transport, bundle, config, out_dir, on_round=on_round,
            extra_source_dirs=[Path(__file__).resolve().parent],
            environment_extra=_library_versions(),
        )
    except BaseException as error:
        log.failed(error)   # a [CHECK] alert, then the error goes on
        raise
    log.finished(results, str(out_dir))

    print(f"[v2] status {results['status']}, {results['wall_clock_seconds']} s, results in {out_dir}", flush=True)
    if results["summary"] is not None:
        overall = results["summary"]["overall"]
        line = f"[v2] all users, last round: valid NDCG@10 {overall['valid_ndcg10']:.4f} HR@10 {overall['valid_hr10']:.4f}"
        if "test_ndcg10" in overall:
            # A registered run's test numbers are read from results.json by the registered analysis, never from a log.
            line += " | test lists scored: not shown"
        print(line, flush=True)
    for warning in results["warnings"]:
        print(f"[v2] WARNING: {warning}", flush=True)
    return results


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Flower entry point: run the configured method; an invalid run raises."""
    results = run_server(grid, context.run_config)
    if results["status"] != "ok":
        raise RuntimeError(
            f"run {results['config']['run_id']} is invalid: non-finite scores for users "
            f"{results['nonfinite_users'][:20]}"
        )
