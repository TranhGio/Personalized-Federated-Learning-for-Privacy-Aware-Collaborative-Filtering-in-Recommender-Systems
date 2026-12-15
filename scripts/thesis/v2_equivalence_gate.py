"""Equivalence gate of protocol v2: the lean runner against the Flower app.

    python scripts/thesis/v2_equivalence_gate.py --out DIR [--methods ...] [--rounds 3]
        [--fraction-train 0.02] [--seed 7] [--item-aggregation mean] [--set key=value ...]
        [--flower-config 'key=value ...' ...]

For each method the same short run is made twice: in one process
(``fedrec_foundation.v2.lean_run``) and as a Flower simulation (``federated-v2``).
Both use the pinned bundle, one torch thread, validation lists only and no state
files. ``--flower-config`` adds run-config keys of the Flower app to the Flower run
only (the lean run never sees them), so that the gate can run the Flower side with
the keys of the registered final runs (``save-states="all"``, W&B on; README of the
final runs, section 14.3, fourth gate). A key the gate sets itself, an unknown key
and any ``targets`` other than ``"valid"`` are refused before anything runs: the
gate scores the validation lists only. The gate passes for a method if ``per_user.csv`` is byte-identical, the hash
of the final global state and of the server state are equal, and the recorded client
selections, training losses, in-loop scores and summary are equal. A run in which
fewer than ``--min-repeats`` users trained more than once proves nothing about
stored private states and does not pass.

``flwr run`` exits 0 even when the app fails, so a Flower run counts as finished
only if its ``results.json`` exists with status ``ok``.

The outcome is a property of the code on this machine, not an experimental result.
Writes ``GATE.json`` into ``--out`` and exits 0 only if every method passes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FOUNDATION = REPO / "scripts" / "foundation"
FLOWER_APP = REPO / "federated-v2"
METHODS = ("baseline", "personalized", "pfedrec", "adaptive")
COMPARED_KEYS = ("selected_clients_per_round", "train_loss_per_round", "in_loop", "summary",
                 "never_sampled_users", "nonfinite_users", "status", "bundle_contract",
                 "final_global_sha256", "final_server_state_sha256")
RUN_TIMEOUT_SECONDS = 3600
# Run-config keys the gate writes itself (run_flower): set twice, Flower would reject the run-config,
# and a different value on the Flower side alone would compare two different runs.
GATE_OWNED_KEYS = ("method", "run-seed", "num-server-rounds", "fraction-train", "eval-every",
                   "item-aggregation", "hparams")
_PAIR = re.compile(r'([A-Za-z0-9_.-]+)=("[^"]*"|[^\s"]+)')
_UNQUOTED = re.compile(r"true|false|[-+]?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?")


def app_config_keys() -> Set[str]:
    """The run-config keys declared by the Flower app (``[tool.flwr.app.config]`` of its ``pyproject.toml``)."""
    keys: Set[str] = set()
    inside = False
    for line in (FLOWER_APP / "pyproject.toml").read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            inside = stripped == "[tool.flwr.app.config]"
            continue
        match = re.match(r"([A-Za-z0-9_-]+)\s*=", stripped)
        if inside and match:
            keys.add(match.group(1))
    return keys


def parse_flower_config(values: Sequence[str]) -> List[Tuple[str, str]]:
    """Parse and check the ``--flower-config`` values (each holds one or more ``key=value`` pairs).

    Parameters
    ----------
    values : Sequence[str]
        The option's values, in order; e.g. ``['save-states="all" wandb-enabled=true']``.

    Returns
    -------
    List[Tuple[str, str]]
        ``(key, value as written)`` in order; strings keep their double quotes (Flower's TOML syntax).

    Raises
    ------
    ValueError
        On a malformed pair, an unquoted string, a key given twice, a key the gate sets itself, a key the
        app does not declare, or ``targets`` other than ``"valid"`` (the gate scores validation lists only).
    """
    allowed = app_config_keys()
    pairs: List[Tuple[str, str]] = []
    for text in values:
        position, found = 0, 0
        while position < len(text):
            if text[position].isspace():
                position += 1
                continue
            match = _PAIR.match(text, position)
            if match is None or (match.end() < len(text) and not text[match.end()].isspace()):
                raise ValueError(f"--flower-config: {text!r} is not a list of space-separated key=value pairs")
            pairs.append((match.group(1), match.group(2)))
            position, found = match.end(), found + 1
        if found == 0:
            raise ValueError(f"--flower-config: {text!r} is not a list of space-separated key=value pairs")
    seen: Set[str] = set()
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"--flower-config sets {key} twice")
        seen.add(key)
        if key in GATE_OWNED_KEYS:
            raise ValueError(f"--flower-config cannot set {key}: the gate sets it itself, for both runs")
        if key not in allowed:
            raise ValueError(f"--flower-config: {key} is not a run-config key of the app; known: {sorted(allowed)}")
        if not value.startswith('"') and not _UNQUOTED.fullmatch(value):
            raise ValueError(f"--flower-config: {key}={value}: a string value must be double-quoted")
        if key == "targets" and value != '"valid"':
            raise ValueError(f"--flower-config: targets={value} is refused: the gate scores the validation lists only")
    return pairs


def flower_config_text(values: Sequence[str]) -> str:
    """The checked ``--flower-config`` pairs as one run-config fragment (empty without the option)."""
    return " ".join(f"{key}={value}" for key, value in parse_flower_config(values))


def _environment(out: Path) -> Dict[str, str]:
    env = dict(os.environ)
    paths = [str(FOUNDATION), str(FLOWER_APP)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["FEDREC_V2_PRIVATE_DIR"] = str(out / "private")
    env["FEDREC_V2_RESULTS_DIR"] = str(out / "flower")
    return env


def _run(command: List[str], cwd: Path, env: Dict[str, str], log: Path) -> None:
    with open(log, "w") as handle:
        done = subprocess.run(command, cwd=str(cwd), env=env, stdout=handle, stderr=subprocess.STDOUT,
                              timeout=RUN_TIMEOUT_SECONDS)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:4])} ... exited with {done.returncode}; see {log}")


def _finished(run_dir: Path, log: Path) -> Path:
    """Return ``run_dir`` if it holds a results file with status ok; the exit code alone proves nothing."""
    results = run_dir / "results.json"
    if not results.exists():
        raise RuntimeError(f"no results.json in {run_dir}: the run did not finish; see {log}")
    with open(results) as handle:
        status = json.load(handle).get("status")
    if status != "ok":
        raise RuntimeError(f"{results} has status {status!r}; see {log}")
    return run_dir


def run_lean(method: str, args: argparse.Namespace, out: Path, env: Dict[str, str]) -> Path:
    """Run the method in one process and return its run directory."""
    run_dir = out / "lean" / method
    command = [sys.executable, "-m", "fedrec_foundation.v2.lean_run", "--method", method,
               "--seed", str(args.seed), "--rounds", str(args.rounds),
               "--fraction-train", str(args.fraction_train), "--eval-every", "1",
               "--item-aggregation", args.item_aggregation, "--out", str(run_dir)]
    for pair in args.set:
        command += ["--set", pair]
    _run(command, FOUNDATION, env, out / f"lean_{method}.log")
    return _finished(run_dir, out / f"lean_{method}.log")


def run_flower(method: str, args: argparse.Namespace, out: Path, env: Dict[str, str]) -> Path:
    """Run the method as a Flower simulation and return its run directory."""
    flwr = shutil.which("flwr")
    if flwr is None:
        raise RuntimeError("the flwr command is not on PATH")
    run_config = (
        f'method="{method}" run-seed={args.seed} num-server-rounds={args.rounds} '
        f'fraction-train={args.fraction_train} eval-every=1 item-aggregation="{args.item_aggregation}" '
        f'hparams="{" ".join(args.set)}"'
    )
    extra = flower_config_text(getattr(args, "flower_config", []))
    if extra:                              # the Flower run only; run_lean never reads it
        run_config += " " + extra
    _run([flwr, "run", str(FLOWER_APP), "local-simulation", "--run-config", run_config],
         FLOWER_APP, env, out / f"flower_{method}.log")
    log = out / f"flower_{method}.log"
    method_dir = out / "flower" / method
    runs = sorted(method_dir.iterdir()) if method_dir.exists() else []
    if len(runs) != 1:
        raise RuntimeError(f"expected one Flower run directory for {method}, found {len(runs)}; see {log}")
    return _finished(runs[0], log)


def compare(lean_dir: Path, flower_dir: Path, min_repeats: int) -> Dict[str, Any]:
    """Compare two run directories; ``identical`` is True only if nothing differs."""
    with open(lean_dir / "results.json") as handle:
        lean = json.load(handle)
    with open(flower_dir / "results.json") as handle:
        flower = json.load(handle)
    different_keys = [key for key in COMPARED_KEYS if lean[key] != flower[key]]
    participations: Dict[int, int] = {}
    for users in flower["selected_clients_per_round"]:
        for user in users:
            participations[user] = participations.get(user, 0) + 1
    repeats = sum(1 for count in participations.values() if count > 1)
    report: Dict[str, Any] = {
        "lean_dir": str(lean_dir), "flower_dir": str(flower_dir),
        "different_result_keys": different_keys,
        "hparams_equal": lean["config"]["hparams"] == flower["config"]["hparams"],
        "weight_policy": [lean["config"]["weight_policy"], flower["config"]["weight_policy"]],
        "torch_threads": [lean["environment"]["torch_threads"], flower["environment"]["torch_threads"]],
        "users_trained_more_than_once": repeats,
        "enough_repeat_participations": repeats >= min_repeats,
        "final_global_sha256": [lean["final_global_sha256"], flower["final_global_sha256"]],
    }
    lean_csv, flower_csv = lean_dir / "per_user.csv", flower_dir / "per_user.csv"
    report["per_user_csv_identical"] = (
        lean_csv.exists() and flower_csv.exists() and lean_csv.read_bytes() == flower_csv.read_bytes()
    )
    if lean_csv.exists() and flower_csv.exists() and not report["per_user_csv_identical"]:
        a, b = pd.read_csv(lean_csv), pd.read_csv(flower_csv)
        report["users_with_another_rank"] = int((a["valid_rank"] != b["valid_rank"]).sum())
        report["abs_diff_mean_valid_ndcg10"] = float(abs(a["valid_ndcg10"].mean() - b["valid_ndcg10"].mean()))
    report["identical"] = bool(
        report["per_user_csv_identical"] and not different_keys and report["hparams_equal"]
        and report["weight_policy"][0] == report["weight_policy"][1]
        and report["enough_repeat_participations"]
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the gate; exit code 0 only if every method is identical in both transports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new directory for the two runs per method")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--fraction-train", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=38,
                        help="with 3 rounds and 2%% of the clients, seed 38 samples 12 users more than once")
    parser.add_argument("--min-repeats", type=int, default=5,
                        help="users that must train more than once for the gate to mean anything")
    parser.add_argument("--item-aggregation", default="mean", choices=("mean", "rowwise"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="hyper-parameter override applied to both runs (repeatable)")
    parser.add_argument("--flower-config", action="append", default=[], metavar="'KEY=VALUE ...'",
                        help="run-config keys of the Flower app added to the Flower run only, e.g. "
                             "'save-states=\"all\" wandb-enabled=true' (repeatable; targets must stay \"valid\")")
    args = parser.parse_args(argv)
    try:
        parse_flower_config(args.flower_config)          # refuse before anything is created or run
    except ValueError as error:
        parser.error(str(error))

    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; give a new directory")
    out.mkdir(parents=True, exist_ok=True)
    env = _environment(out)

    gate: Dict[str, Any] = {"settings": {k: v for k, v in vars(args).items() if k != "out"}, "methods": {}}
    for method in args.methods:
        try:
            print(f"[gate] {method}: lean run ...", flush=True)
            lean_dir = run_lean(method, args, out, env)
            print(f"[gate] {method}: Flower run ...", flush=True)
            flower_dir = run_flower(method, args, out, env)
            report = compare(lean_dir, flower_dir, args.min_repeats)
        finally:
            # The clients' private states of the gate run are scratch data of this script.
            shutil.rmtree(out / "private", ignore_errors=True)
        gate["methods"][method] = report
        print(f"[gate] {method}: {'IDENTICAL' if report['identical'] else 'NOT PASSED'} "
              f"(per-user table identical: {report['per_user_csv_identical']}, "
              f"differing result keys: {report['different_result_keys']}, "
              f"users trained more than once: {report['users_trained_more_than_once']})", flush=True)

    gate["passed"] = all(report["identical"] for report in gate["methods"].values())
    gate["settings"]["out"] = str(out)
    with open(out / "GATE.json", "w") as handle:
        json.dump(gate, handle, indent=2)
    print(f"[gate] {'PASSED' if gate['passed'] else 'NOT PASSED'}: {out / 'GATE.json'}", flush=True)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
