"""The lean runner: protocol v2 in one process, without a simulation engine.

    python -m fedrec_foundation.v2.lean_run --method personalized --seed 7 --out DIR

The server loop and the methods are the ones the Flower transport uses; only
the way clients are reached differs (direct calls, private states in memory).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from fedrec_foundation.paths import repo_root
from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, BundleV2, load_bundle_v2
from fedrec_foundation.v2.method import Method
from fedrec_foundation.v2.server import RunConfig, run_protocol_v2
from fedrec_foundation.v2.transport import InProcessTransport

# name -> (module directory, import path, class name)
METHODS: Dict[str, Tuple[str, str, str]] = {
    "baseline": ("federated-baseline-cf", "federated_baseline_cf.v2_method", "BaselineMethod"),
    "personalized": ("federated-personalized-cf", "federated_personalized_cf.v2_method", "PersonalizedMethod"),
    "pfedrec": ("federated-pfedrec", "federated_pfedrec.v2_method", "PFedRecMethod"),
    "adaptive": (
        "federated-adaptive-personalized-cf",
        "federated_adaptive_personalized_cf.v2_method",
        "AdaptiveMethod",
    ),
}
_NOT_HYPER_PARAMETERS = ("self", "num_users", "num_items", "user_stats", "device")


def build_method(name: str, bundle: BundleV2, hparams: Dict[str, Any], device: str) -> Method:
    """Create a method object by name.

    Parameters
    ----------
    name : str
        One of ``METHODS``.
    bundle : BundleV2
        Gives the population sizes (and, for the adaptive method, the per-user
        training statistics).
    hparams : Dict[str, Any]
        Overrides of the method's constructor defaults.
    device : str

    Returns
    -------
    Method

    Raises
    ------
    ValueError
        On an unknown method name or an unknown hyper-parameter.
    """
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; expected one of {sorted(METHODS)}")
    directory, module_path, class_name = METHODS[name]
    module_dir = str(repo_root() / directory)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    cls = getattr(importlib.import_module(module_path), class_name)

    parameters = inspect.signature(cls.__init__).parameters
    allowed = [p for p in parameters if p not in _NOT_HYPER_PARAMETERS]
    unknown = sorted(set(hparams) - set(allowed))
    if unknown:
        raise ValueError(f"unknown hyper-parameter(s) {unknown} for method {name!r}; allowed: {allowed}")

    kwargs: Dict[str, Any] = dict(hparams)
    kwargs["device"] = device
    if "user_stats" in parameters:
        kwargs["user_stats"] = bundle.split.train_user_stats
    return cls(bundle.split.num_users, bundle.split.num_items, **kwargs)


def effective_hparams(method: Method) -> Dict[str, Any]:
    """Return the method's hyper-parameters as it holds them (defaults included)."""
    parameters = inspect.signature(type(method).__init__).parameters
    values: Dict[str, Any] = {}
    for name in parameters:
        if name in _NOT_HYPER_PARAMETERS or not hasattr(method, name):
            continue
        value = getattr(method, name)
        values[name] = list(value) if isinstance(value, tuple) else value
    return values


def _parse_value(text: str) -> Any:
    if "," in text:
        return tuple(int(part) for part in text.split(","))
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def parse_overrides(pairs: Sequence[str]) -> Dict[str, Any]:
    """Parse ``key=value`` pairs into hyper-parameter overrides (ints, floats, comma lists of ints)."""
    overrides: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        overrides[key.strip()] = _parse_value(value.strip())
    return overrides


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run one method under protocol v2; exit code 0 (ok) or 3 (invalid: non-finite scores)."""
    parser = argparse.ArgumentParser(description="Protocol v2 in one process (lean runner).")
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory of this run (must not hold a results.json)")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--fraction-train", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--weight-policy", default=None,
                        help="client weights: num_positives or uniform (default: the method's own policy)")
    parser.add_argument("--item-aggregation", default="mean")
    parser.add_argument("--targets", default="valid", choices=("valid", "both"),
                        help="lists to score: 'valid' for tuning and pilots (default), 'both' only for registered final runs")
    parser.add_argument("--save-states", default="none",
                        help="none (default), last, or all; the adaptive method's private states take about 4.8 GB")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch threads; results are reproducible only at a fixed thread count (default 1)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a hyper-parameter of the method (repeatable)")
    parser.add_argument("--bundle", type=Path, default=None, help="bundle directory (default: data/derived_v2)")
    parser.add_argument("--unpinned", action="store_true",
                        help="accept a bundle other than the campaign's pinned one (tests only)")
    args = parser.parse_args(argv)

    torch.set_num_threads(max(1, int(args.threads)))
    bundle = load_bundle_v2(args.bundle, expected_contract=None if args.unpinned else EXPECTED_CONTRACT_SHA256)
    method = build_method(args.method, bundle, parse_overrides(args.set), args.device)
    config = RunConfig(
        method=args.method,
        run_seed=args.seed,
        num_rounds=args.rounds,
        fraction_train=args.fraction_train,
        eval_every=args.eval_every,
        weight_policy=args.weight_policy or method.default_weight_policy,
        item_aggregation=args.item_aggregation,
        targets=args.targets,
        save_states=args.save_states,
        device=args.device,
        hparams=effective_hparams(method),
    )
    transport = InProcessTransport(method, bundle, run_seed=args.seed)
    results = run_protocol_v2(method, transport, bundle, config, args.out)

    print(f"[lean_run] {args.method} seed {args.seed}: status {results['status']}, "
          f"{results['wall_clock_seconds']} s, out {args.out}")
    for warning in results["warnings"]:
        print(f"[lean_run] WARNING: {warning}")
    if results["summary"] is not None:
        overall = results["summary"]["overall"]
        line = (f"[lean_run] all users, last round: valid NDCG@10 {overall['valid_ndcg10']:.4f} "
                f"HR@10 {overall['valid_hr10']:.4f}")
        if "test_ndcg10" in overall:
            line += f" | test NDCG@10 {overall['test_ndcg10']:.4f} HR@10 {overall['test_hr10']:.4f}"
        print(line)
    return 0 if results["status"] == "ok" else 3


if __name__ == "__main__":
    raise SystemExit(main())
