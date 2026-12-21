"""Registered hyper-parameter tuning of protocol v2, on the validation item only.

    python scripts/thesis/v2_tuning.py run     --grid GRID.json --out DIR [--parallel N] [--only CONFIG ...]
    python scripts/thesis/v2_tuning.py table   --grid GRID.json --out DIR
    python scripts/thesis/v2_tuning.py extend  --grid GRID.json --out DIR
    python scripts/thesis/v2_tuning.py recheck --grid GRID.json --out DIR --configuration NAME --point ID
    python scripts/thesis/v2_tuning.py probe   --out NEW_DIR

``run`` executes every point of the grid file with the lean runner
(``fedrec_foundation.v2.lean_run``): validation lists only, one torch thread, no
state files. It is resumable: a point whose ``results.json`` exists is skipped.

``table`` writes ``TUNING_TABLE.csv`` (one row per point), ``SELECTED.json`` (per
configuration the point with the highest full-population validation NDCG@10 at the
last round; ties go to the point listed first), ``RUNS_SHA256.txt`` and
``VALID_RANKS.csv.gz`` (the validation rank of every user at every valid point and
under ItemPop, from which every number of the table can be rebuilt).

``extend`` applies the registered edge rule once: if the selected point of any
configuration sits on the lowest (highest) value of the edge axis, every
configuration gets one more value below (above) that edge, for all its points on
that edge. The extended grid is written to ``GRID_EXT.json`` and is then run and
tabulated like the first one. An extended grid cannot be extended again.

``recheck`` runs one point a second time and compares it byte for byte; the report
goes to ``RECHECK_<configuration>__<point>.json``.

``probe`` runs the whole flow (run, table, extend, run, table, recheck) for the four
methods on a tiny synthetic bundle: a machine whose libraries cannot run or tabulate
fails within a minute, before any registered point is run. It reads no real data.

The grid file is part of a pre-registration: it is written before any run, and
every configuration must have the same number of points. No command of this
script computes a test-item metric.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FOUNDATION = REPO / "scripts" / "foundation"
if str(FOUNDATION) not in sys.path:
    sys.path.insert(0, str(FOUNDATION))

from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, load_bundle_v2  # noqa: E402
from fedrec_foundation.v2.itempop import itempop_ranks  # noqa: E402
from fedrec_foundation.v2.ranking import per_user_frame, read_per_user_csv, summarise  # noqa: E402

KNOWN_METHODS = ("baseline", "personalized", "pfedrec", "adaptive")
GROUPS = ("sparse", "medium", "dense")
SIDES = ("low", "high")
VERSION_COLUMNS = ("torch_version", "numpy_version", "python_version")
SELECTION_RULE = ("highest full-population validation NDCG@10 at the last round among valid runs; "
                  "ties go to the point listed first in the grid file")


@dataclass
class Point:
    """One grid point: hyper-parameter overrides and the aggregation rule."""

    id: str
    set: Dict[str, Any]
    item_aggregation: str
    extension: str = ""   # "" for a registered point, "low" or "high" for a point added by the edge rule


@dataclass
class Configuration:
    """One row of the future main table: a method with its fixed settings and its grid."""

    name: str
    method: str
    fixed: Dict[str, Any]
    points: List[Point]
    id_format: Optional[str] = None


@dataclass
class EdgeRule:
    """The registered rule for a selection on the edge of one axis."""

    axis: str
    factor: float

    def __post_init__(self) -> None:
        if not self.factor > 1.0:
            raise ValueError(f"edge_rule.factor must be above 1, got {self.factor}")


@dataclass
class Grid:
    """A registered tuning grid."""

    name: str
    seed: int
    rounds: int
    fraction_train: float
    eval_every: int
    configurations: Dict[str, Configuration]
    bundle: Optional[str] = None
    unpinned: bool = False
    edge_rule: Optional[EdgeRule] = None


def point_id(id_format: str, settings: Dict[str, Any], item_aggregation: str) -> str:
    """Return the id of a point from the configuration's ``id_format``."""
    return id_format.format(item_aggregation=item_aggregation, **settings)


def _validate(grid: Grid) -> Grid:
    for name, configuration in grid.configurations.items():
        if configuration.method not in KNOWN_METHODS:
            raise ValueError(f"configuration {name!r}: unknown method {configuration.method!r}")
        ids = [p.id for p in configuration.points]
        if len(set(ids)) != len(ids):
            raise ValueError(f"configuration {name!r}: point ids must be unique")
        for point in configuration.points:
            if point.item_aggregation not in ("mean", "rowwise"):
                raise ValueError(f"configuration {name!r}, point {point.id!r}: unknown item_aggregation")
            if point.extension not in ("",) + SIDES:
                raise ValueError(f"configuration {name!r}, point {point.id!r}: unknown extension")
            if configuration.id_format is not None:
                expected = point_id(configuration.id_format, point.set, point.item_aggregation)
                if point.id != expected:
                    raise ValueError(f"configuration {name!r}: id {point.id!r} does not follow id_format ({expected!r})")
            if grid.edge_rule is not None and grid.edge_rule.axis not in point.set:
                raise ValueError(f"configuration {name!r}, point {point.id!r}: does not set {grid.edge_rule.axis!r}")
        if grid.edge_rule is not None and configuration.id_format is None:
            raise ValueError(f"configuration {name!r}: the edge rule needs an id_format")
    for kind in ("",) + SIDES:   # equal tuning budget: registered points, and each side of an extension
        sizes = {name: sum(1 for p in c.points if p.extension == kind) for name, c in grid.configurations.items()}
        if len(set(sizes.values())) != 1:
            label = "registered" if kind == "" else f"{kind}-extension"
            raise ValueError(f"every configuration must have the same number of points ({label}), got {sizes}")
    return grid


def load_grid(path: Path) -> Grid:
    """Read and validate a grid file.

    Raises
    ------
    ValueError
        If a method is unknown, point ids repeat within a configuration or do
        not follow the configuration's ``id_format``, an aggregation rule is
        unknown, or the configurations do not all have the same number of
        points (equal tuning budget).
    """
    with open(path, "r") as handle:
        raw = json.load(handle)
    configurations: Dict[str, Configuration] = {}
    for name, entry in raw["configurations"].items():
        points = [Point(id=str(p["id"]), set=dict(p["set"]), item_aggregation=str(p["item_aggregation"]),
                        extension=str(p.get("extension", ""))) for p in entry["points"]]
        configurations[name] = Configuration(name=name, method=str(entry["method"]), fixed=dict(entry.get("fixed", {})),
                                             points=points, id_format=entry.get("id_format"))
    rule = raw.get("edge_rule")
    return _validate(Grid(
        name=str(raw["name"]), seed=int(raw["seed"]), rounds=int(raw["rounds"]),
        fraction_train=float(raw["fraction_train"]), eval_every=int(raw["eval_every"]),
        configurations=configurations, bundle=raw.get("bundle"), unpinned=bool(raw.get("unpinned", False)),
        edge_rule=EdgeRule(axis=str(rule["axis"]), factor=float(rule["factor"])) if rule else None,
    ))


def dump_grid(grid: Grid, path: Path) -> None:
    """Write a grid in the format :func:`load_grid` reads."""
    raw: Dict[str, Any] = {
        "name": grid.name, "seed": grid.seed, "rounds": grid.rounds, "fraction_train": grid.fraction_train,
        "eval_every": grid.eval_every,
    }
    if grid.bundle:
        raw["bundle"] = grid.bundle
    if grid.unpinned:
        raw["unpinned"] = True
    if grid.edge_rule is not None:
        raw["edge_rule"] = {"axis": grid.edge_rule.axis, "factor": grid.edge_rule.factor}
    raw["configurations"] = {}
    for name, configuration in grid.configurations.items():
        entry: Dict[str, Any] = {"method": configuration.method, "fixed": configuration.fixed}
        if configuration.id_format is not None:
            entry["id_format"] = configuration.id_format
        entry["points"] = []
        for point in configuration.points:
            item: Dict[str, Any] = {"id": point.id, "set": point.set, "item_aggregation": point.item_aggregation}
            if point.extension:
                item["extension"] = point.extension
            entry["points"].append(item)
        raw["configurations"][name] = entry
    with open(path, "w") as handle:
        json.dump(raw, handle, indent=2)
        handle.write("\n")


def _format(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(int(v)) for v in value)
    return str(value)


def point_command(grid: Grid, name: str, point: Point, out_dir: Path) -> List[str]:
    """Return the lean-runner command of one grid point (always validation only).

    The run directory is ``<out_dir>/<configuration>/<point id>``.
    """
    return _command(grid, name, point, Path(out_dir) / name / point.id)


def _command(grid: Grid, name: str, point: Point, run_dir: Path) -> List[str]:
    configuration = grid.configurations[name]
    command = [
        sys.executable, "-m", "fedrec_foundation.v2.lean_run",
        "--method", configuration.method, "--seed", str(grid.seed), "--rounds", str(grid.rounds),
        "--fraction-train", str(grid.fraction_train), "--eval-every", str(grid.eval_every),
        "--item-aggregation", point.item_aggregation,
        "--targets", "valid", "--save-states", "none", "--threads", "1",
        "--out", str(Path(run_dir).resolve()),   # absolute: the runner is started in another directory
    ]
    for key, value in {**configuration.fixed, **point.set}.items():
        command += ["--set", f"{key}={_format(value)}"]
    if grid.bundle:
        command += ["--bundle", str(Path(grid.bundle).resolve())]
    if grid.unpinned:
        command += ["--unpinned"]
    return command


def _execute(grid: Grid, name: str, point: Point, run_dir: Path) -> str:
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(FOUNDATION)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["OMP_NUM_THREADS"] = "1"
    with open(run_dir.parent / f"{run_dir.name}.log", "a") as log:   # appended: a re-run keeps the earlier traceback
        log.write(f"[tuning] started {time.strftime('%Y-%m-%d %H:%M:%S')} {name}/{point.id}\n")
        log.flush()
        code = subprocess.run(_command(grid, name, point, run_dir), cwd=str(FOUNDATION), env=env,
                              stdout=log, stderr=subprocess.STDOUT).returncode
    if code == 0:
        return "ok"
    return "invalid" if code == 3 and (run_dir / "results.json").exists() else "failed"


def _run_point(grid: Grid, name: str, point: Point, out_dir: Path) -> str:
    run_dir = Path(out_dir) / name / point.id
    results = run_dir / "results.json"
    if results.exists():
        try:
            with open(results, "r") as handle:
                json.load(handle)
            return "skipped"
        except ValueError:
            # A cut-off file is not a finished run: it is set aside and the point runs again.
            os.replace(results, run_dir / "results.json.partial")
    return _execute(grid, name, point, run_dir)


def run_grid(grid: Grid, out_dir: Path, parallel: int = 1, only: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Run every point not yet run; return how many ended ok / invalid / failed / were skipped."""
    jobs = [(name, point) for name, configuration in grid.configurations.items()
            if not only or name in only for point in configuration.points]
    counts = {"ok": 0, "invalid": 0, "failed": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=max(1, int(parallel))) as pool:
        for (name, point), outcome in zip(jobs, pool.map(lambda job: _run_point(grid, job[0], job[1], out_dir), jobs)):
            counts[outcome] += 1
            print(f"[tuning] {name}/{point.id}: {outcome}", flush=True)
    return counts


def collect(grid: Grid, out_dir: Path) -> pd.DataFrame:
    """Build the tuning table: one row per grid point, in the order of the grid file.

    Raises
    ------
    ValueError
        If a result was not produced as registered (test lists scored, another
        seed, rounds, fraction, method or aggregation rule than the grid says).
    """
    rows: List[Dict[str, Any]] = []
    for name, configuration in grid.configurations.items():
        for point in configuration.points:
            row: Dict[str, Any] = {"configuration": name, "method": configuration.method, "point": point.id,
                                   "extension": point.extension, "item_aggregation": point.item_aggregation}
            row.update({f"hp_{k}": _format(v) for k, v in {**configuration.fixed, **point.set}.items()})
            run_dir = Path(out_dir) / name / point.id
            path = run_dir / "results.json"
            if not path.exists():
                row.update({"status": "failed" if run_dir.parent.joinpath(f"{point.id}.log").exists() else "missing"})
                rows.append(row)
                continue
            with open(path, "r") as handle:
                result = json.load(handle)
            config = result["config"]
            expected = {"targets": "valid", "run_seed": grid.seed, "num_rounds": grid.rounds,
                        "fraction_train": grid.fraction_train, "method": configuration.method,
                        "item_aggregation": point.item_aggregation}
            for key, value in expected.items():
                if config[key] != value:
                    raise ValueError(f"{path}: {key} is {config[key]!r}, the grid registers {value!r}")
            for key, value in {**configuration.fixed, **point.set}.items():
                recorded = config["hparams"].get(key)
                if _format(recorded) != _format(value) and recorded != value:
                    raise ValueError(f"{path}: hyper-parameter {key} is {recorded!r}, the grid registers {value!r}")
            row.update({f"hp_{k}": _format(v) for k, v in config["hparams"].items()})   # every setting, tuned or fixed
            row.update({
                "status": result["status"],
                "failed_round": result.get("failed_round"),
                "eval_every": config["eval_every"],
                "device": config["device"],
                "weight_policy": config["weight_policy"],
                "bundle_contract": result["bundle_contract"],
                "source_sha256": result["environment"]["source_sha256"],
                "git_commit": result["environment"]["git_commit"],
                "git_dirty": result["environment"]["git_dirty"],
                "hostname": result["environment"]["hostname"],
                "torch_threads": result["environment"]["torch_threads"],
                "torch_version": result["environment"]["torch_version"],
                "numpy_version": result["environment"]["numpy_version"],
                "python_version": result["environment"]["python_version"],
                "wall_clock_seconds": result["wall_clock_seconds"],
                # a run that diverged in its first round has no recorded loss
                "final_train_loss": result["train_loss_per_round"][-1] if result["train_loss_per_round"] else None,
            })
            rounds = result["selected_clients_per_round"]
            round_hashes = [hashlib.sha256(json.dumps(users).encode()).hexdigest() for users in rounds]
            row.update({
                "clients_per_round": int(result["clients_per_round"]),
                "rounds_recorded": len(rounds),
                "min_clients": min(len(users) for users in rounds),
                "max_clients": max(len(users) for users in rounds),
                "never_sampled": len(result["never_sampled_users"]),
                "selection_sha256": hashlib.sha256("".join(round_hashes).encode()).hexdigest(),
                "_round_hashes": round_hashes,
            })
            summary = result["summary"]
            if summary is not None:
                row["valid_ndcg10"] = summary["overall"]["valid_ndcg10"]
                row["valid_hr10"] = summary["overall"]["valid_hr10"]
                for group in GROUPS:
                    row[f"valid_ndcg10_{group}"] = summary[group]["valid_ndcg10"]
                frame, _ = read_per_user_csv(run_dir / "per_user.csv")
                if any(column.startswith("test_") for column in frame.columns):
                    raise ValueError(f"{run_dir / 'per_user.csv'} holds test columns; tuning is validation only")
                row["valid_ndcg10_se"] = _standard_error(frame["valid_ndcg10"])
                for group in GROUPS:
                    row[f"valid_ndcg10_{group}_se"] = _standard_error(
                        frame.loc[frame["user_group"] == group, "valid_ndcg10"])
            rows.append(row)
    # The client selection depends on the seed only. A run that diverged stopped early (status
    # invalid_nonfinite with a failed round): its selection must be the beginning of the common one.
    recorded = [row for row in rows if "_round_hashes" in row]
    reference: List[str] = max((row["_round_hashes"] for row in recorded), key=len, default=[])
    for row in recorded:
        hashes = row.pop("_round_hashes")
        row["selection_is_prefix"] = hashes == reference[:len(hashes)]
    return pd.DataFrame(rows)


def _standard_error(values: pd.Series) -> Optional[float]:
    """Standard error of a mean over users (sample standard deviation, ddof = 1); ``None`` below two users.

    It covers the variation between users for one trained model; not the seed,
    the initialisation or the client sampling.
    """
    array = values.to_numpy(dtype=np.float64)
    return float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else None


def select(table: pd.DataFrame, grid: Grid) -> Dict[str, str]:
    """Pick, per configuration, the point with the highest validation NDCG@10 among valid runs.

    Ties go to the point listed first in the grid file (the grid lists cheaper
    settings first). A configuration without any valid run raises.
    """
    chosen: Dict[str, str] = {}
    for name, configuration in grid.configurations.items():
        rows = table[(table["configuration"] == name) & (table["status"] == "ok")]
        if len(rows) == 0:
            raise ValueError(f"configuration {name!r} has no valid run to select from")
        best = rows["valid_ndcg10"].max()
        tied = set(rows.loc[rows["valid_ndcg10"] == best, "point"])
        chosen[name] = next(point.id for point in configuration.points if point.id in tied)
    return chosen


def edge_flags(grid: Grid, chosen: Dict[str, str]) -> Dict[str, str]:
    """Say where each selected point sits on the edge axis: ``low``, ``high``, ``interior`` or ``single``.

    ``single`` means the configuration has one value on that axis (no edge).
    """
    if grid.edge_rule is None:
        raise ValueError("the grid has no edge rule")
    axis = grid.edge_rule.axis
    flags: Dict[str, str] = {}
    for name, configuration in grid.configurations.items():
        values = [float(p.set[axis]) for p in configuration.points]
        low, high = min(values), max(values)
        value = float(next(p for p in configuration.points if p.id == chosen[name]).set[axis])
        flags[name] = "single" if low == high else "low" if value == low else "high" if value == high else "interior"
    return flags


def extend_grid(grid: Grid, chosen: Dict[str, str]) -> Optional[Grid]:
    """Apply the edge rule once; return the extended grid, or ``None`` if no selection sits on an edge.

    For every side on which the selection of at least one configuration sits,
    every configuration gets, for each of its points on that edge, one more
    point with the axis value divided (low) or multiplied (high) by the rule's
    factor. The registered points stay first and unchanged.

    Raises
    ------
    ValueError
        If the grid has no edge rule, was already extended, or the extension
        would give the configurations different numbers of points.
    """
    if any(p.extension for c in grid.configurations.values() for p in c.points):
        raise ValueError("the grid was already extended; the edge rule applies once")
    flags = edge_flags(grid, chosen)
    sides = [side for side in SIDES if side in flags.values()]
    if not sides:
        return None
    rule = grid.edge_rule
    assert rule is not None
    configurations: Dict[str, Configuration] = {}
    for name, configuration in grid.configurations.items():
        values = [float(p.set[rule.axis]) for p in configuration.points]
        points = list(configuration.points)
        for side in sides:
            edge = min(values) if side == "low" else max(values)
            moved = edge / rule.factor if side == "low" else edge * rule.factor
            moved = float(f"{moved:.10g}")
            for point in configuration.points:
                if float(point.set[rule.axis]) != edge:
                    continue
                settings = dict(point.set)
                settings[rule.axis] = moved
                points.append(Point(id=point_id(str(configuration.id_format), settings, point.item_aggregation),
                                    set=settings, item_aggregation=point.item_aggregation, extension=side))
        configurations[name] = Configuration(name=name, method=configuration.method, fixed=dict(configuration.fixed),
                                             points=points, id_format=configuration.id_format)
    return _validate(Grid(name=grid.name, seed=grid.seed, rounds=grid.rounds, fraction_train=grid.fraction_train,
                          eval_every=grid.eval_every, configurations=configurations, bundle=grid.bundle,
                          unpinned=grid.unpinned, edge_rule=rule))


def paired_difference(out_dir: Path, name: str, point_a: str, point_b: str) -> Dict[str, Any]:
    """Mean per-user difference in validation NDCG@10 between two points (a minus b), with its standard error.

    Descriptive only: the selection rule does not use it.
    """
    frame_a, contract_a = read_per_user_csv(Path(out_dir) / name / point_a / "per_user.csv")
    frame_b, contract_b = read_per_user_csv(Path(out_dir) / name / point_b / "per_user.csv")
    if contract_a != contract_b:
        raise ValueError("the two per-user tables were scored on different bundles")
    return _difference(frame_a, frame_b)


def _difference(frame_a: pd.DataFrame, frame_b: pd.DataFrame) -> Dict[str, Any]:
    a = frame_a.set_index("user_idx")["valid_ndcg10"]
    b = frame_b.set_index("user_idx")["valid_ndcg10"]
    if not a.index.equals(b.index):
        raise ValueError("the two per-user tables do not hold the same users in the same order")
    difference = (a - b).to_numpy(dtype=np.float64)
    return {"mean": float(difference.mean()), "se": float(difference.std(ddof=1) / np.sqrt(len(difference))),
            "n": int(len(difference))}


def itempop_frame(grid: Grid) -> pd.DataFrame:
    """ItemPop's per-user table on the validation lists of the grid's bundle (the test ranks are discarded)."""
    bundle = load_bundle_v2(grid.bundle, expected_contract=None if grid.unpinned else EXPECTED_CONTRACT_SHA256)
    valid_ranks, _ = itempop_ranks(bundle.split, bundle.lists)
    return per_user_frame(np.arange(bundle.split.num_users), bundle.split.user_group, valid_ranks, None,
                          bundle.split.num_users)


def itempop_validation(grid: Grid) -> Dict[str, Dict[str, float]]:
    """ItemPop on the validation lists of the grid's bundle, overall and by user group (no test value)."""
    return summarise(itempop_frame(grid))


def _axes(configuration: Configuration, point: Point) -> Dict[str, Dict[str, Any]]:
    """Where a point sits on every tuned axis of its configuration (lowest / highest value of the grid)."""
    axes: Dict[str, Dict[str, Any]] = {}
    for key, value in point.set.items():
        values = [float(p.set[key]) for p in configuration.points]
        low, high = min(values), max(values)
        axes[key] = {"value": value, "lowest": bool(low != high and float(value) == low),
                     "highest": bool(low != high and float(value) == high)}
    return axes


def write_ranks(grid: Grid, table: pd.DataFrame, reference: pd.DataFrame, out_dir: Path) -> None:
    """Write ``VALID_RANKS.csv.gz``: the validation rank of every user under ItemPop and at every valid point.

    The file is small enough to be committed and is all that is needed to
    rebuild the metrics, the standard errors and any paired difference.
    """
    columns: Dict[str, Any] = {"user_idx": reference["user_idx"].to_numpy(),
                               "itempop": reference["valid_rank"].to_numpy(dtype=np.int64)}
    for _, row in table[table["status"] == "ok"].iterrows():
        frame, _ = read_per_user_csv(Path(out_dir) / row["configuration"] / row["point"] / "per_user.csv")
        if not np.array_equal(frame["user_idx"].to_numpy(), columns["user_idx"]):
            raise ValueError(f"{row['configuration']}/{row['point']}: the per-user table holds other users")
        columns[f"{row['configuration']}/{row['point']}"] = frame["valid_rank"].to_numpy(dtype=np.int64)
    content = pd.DataFrame(columns).to_csv(index=False).encode("utf-8")
    with open(Path(out_dir) / "VALID_RANKS.csv.gz", "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:   # the same bytes every time
            handle.write(content)


def _number_or_none(value: Any) -> Optional[float]:
    """A float, or ``None`` for a missing value (an empty user group has no mean)."""
    return None if value is None or pd.isna(value) else float(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked_table(grid: Grid, out_dir: Path) -> Optional[pd.DataFrame]:
    """Collect the table; ``None`` (after printing why) if a point is missing or failed."""
    table = collect(grid, out_dir)
    not_run = table[table["status"].isin(["missing", "failed"])]
    if len(not_run) > 0:
        table.to_csv(Path(out_dir) / "TUNING_TABLE.csv", index=False)
        print(f"[tuning] {len(not_run)} point(s) missing or failed; no selection is made:")
        print(not_run[["configuration", "point", "status"]].to_string(index=False))
        return None
    # The source hash covers the shared runner and the method's own module: one value per method.
    if (table.groupby("method")["source_sha256"].nunique() != 1).any() or table["bundle_contract"].nunique() != 1:
        raise ValueError("the points of a method were not all produced with the same code, or the bundles differ")
    if table["hostname"].nunique() != 1 or table["torch_threads"].nunique() != 1:
        raise ValueError("the points were not all produced on one machine with one thread setting")
    if set(table["torch_threads"]) != {1}:
        raise ValueError("the grid is registered with one torch thread per run")
    if any(table[column].nunique() != 1 for column in VERSION_COLUMNS):
        raise ValueError("the points were not all produced with one library build (torch / numpy / python)")
    complete = table["failed_round"].isna()      # a diverged run stops at its failed round, every other run is complete
    if (set(table.loc[complete, "rounds_recorded"]) - {grid.rounds}
            or (table.loc[~complete, "rounds_recorded"] != table.loc[~complete, "failed_round"]).any()
            or (table["min_clients"] != table["clients_per_round"]).any()
            or (table["max_clients"] != table["clients_per_round"]).any()
            or table["clients_per_round"].nunique() != 1):
        raise ValueError("a run does not hold the registered number of rounds or of clients per round")
    if not table["selection_is_prefix"].all():
        raise ValueError("the client selection differs between points (it depends on the seed only)")
    return table


def _git_head() -> str:
    """The commit checked out when the table is built (``unknown`` outside a git checkout)."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=str(REPO)).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _provenance(table: pd.DataFrame) -> Dict[str, Any]:
    """What the analyst needs for the trust checks, from the table alone."""
    def distinct(column: str, rows: Optional[pd.DataFrame] = None) -> List[Any]:
        return sorted((table if rows is None else rows)[column].unique().tolist())
    complete = table[table["failed_round"].isna()]   # runs that reached the last round
    return {
        "hostname": distinct("hostname"), "git_commit": distinct("git_commit"), "git_dirty": distinct("git_dirty"),
        "torch_threads": distinct("torch_threads"), "bundle_contract": distinct("bundle_contract"),
        "torch_version": distinct("torch_version"), "numpy_version": distinct("numpy_version"),
        "python_version": distinct("python_version"),
        "tool_sha256": _sha256(Path(__file__).resolve()), "head_at_table": _git_head(),
        "source_sha256": {str(m): str(v) for m, v in table.groupby("method")["source_sha256"].first().items()},
        "clients_per_round": distinct("clients_per_round"), "rounds_recorded": distinct("rounds_recorded"),
        "never_sampled_max": int(complete["never_sampled"].max()) if len(complete) else None,
        "selection_sha256": distinct("selection_sha256", complete),
        "diverged_points": int((~table["failed_round"].isna()).sum()),
    }


def write_table(grid: Grid, grid_path: Path, out_dir: Path) -> int:
    """Write ``TUNING_TABLE.csv``, ``SELECTED.json`` and ``RUNS_SHA256.txt``; return the exit code."""
    out_dir = Path(out_dir)
    table = _checked_table(grid, out_dir)
    if table is None:
        return 1
    reference = itempop_frame(grid)
    itempop = summarise(reference)
    table["above_itempop"] = table["valid_ndcg10"] > itempop["overall"]["valid_ndcg10"]
    table.to_csv(out_dir / "TUNING_TABLE.csv", index=False)
    write_ranks(grid, table, reference, out_dir)

    chosen = select(table, grid)
    flags = edge_flags(grid, chosen) if grid.edge_rule is not None else {name: "interior" for name in chosen}
    selected: Dict[str, Any] = {}
    for name, configuration in grid.configurations.items():
        rows = table[(table["configuration"] == name) & (table["status"] == "ok")].set_index("point")
        row = rows.loc[chosen[name]]
        others = rows.drop(index=chosen[name]).sort_values("valid_ndcg10", ascending=False, kind="stable")
        entry: Dict[str, Any] = {
            "point": chosen[name],
            "settings": {**configuration.fixed, **next(p for p in configuration.points if p.id == chosen[name]).set},
            "item_aggregation": str(row["item_aggregation"]),
            "valid_ndcg10": float(row["valid_ndcg10"]), "valid_ndcg10_se": float(row["valid_ndcg10_se"]),
            "valid_hr10": float(row["valid_hr10"]),
            "by_group": {group: _number_or_none(row[f"valid_ndcg10_{group}"]) for group in GROUPS},
            "above_itempop": bool(row["above_itempop"]),
            "difference_to_itempop": _difference(
                read_per_user_csv(out_dir / name / chosen[name] / "per_user.csv")[0], reference),
            "edge": flags[name],
            "axes": _axes(configuration, next(p for p in configuration.points if p.id == chosen[name])),
            "valid_points": int(len(rows)), "invalid_points": int(len(configuration.points) - len(rows)),
            "runner_up": None, "difference_to_runner_up": None,
        }
        if len(others) > 0:
            entry["runner_up"] = str(others.index[0])
            entry["difference_to_runner_up"] = paired_difference(out_dir, name, chosen[name], str(others.index[0]))
        selected[name] = entry
    extension_sides = [side for side in SIDES
                       if any(p.extension == side for c in grid.configurations.values() for p in c.points)]
    extended = bool(extension_sides)
    payload = {
        "grid": grid.name, "grid_file": str(grid_path), "grid_sha256": _sha256(Path(grid_path)), "seed": grid.seed,
        "rule": SELECTION_RULE, "grid_already_extended": extended,
        "provenance": _provenance(table),
        "itempop": itempop, "selected": selected,
        # where the selections of THIS table sit; on the registered grid a true value triggers the edge rule,
        # on an extended grid it only says that a selection is on the edge of the extended range
        "selection_on_edge": {side: side in flags.values() for side in SIDES},
        "extension_sides": extension_sides,
    }
    with open(out_dir / "SELECTED.json", "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    with open(out_dir / "RUNS_SHA256.txt", "w") as handle:
        for name, configuration in grid.configurations.items():
            for point in configuration.points:
                for file_name in ("results.json", "per_user.csv"):
                    path = out_dir / name / point.id / file_name
                    if path.exists():
                        handle.write(f"{_sha256(path)}  {name}/{point.id}/{file_name}\n")
    print(table[["configuration", "point", "status", "valid_ndcg10", "valid_hr10", "above_itempop"]].to_string(index=False))
    print(f"[tuning] ItemPop validation NDCG@10 {itempop['overall']['valid_ndcg10']:.4f}")
    print(f"[tuning] selected: {chosen}")
    print(f"[tuning] selection on an edge of the axis: {flags}")
    return 0


def write_extension(grid: Grid, out_dir: Path) -> int:
    """Apply the edge rule and write ``GRID_EXT.json`` if it is triggered; return the exit code."""
    table = _checked_table(grid, out_dir)
    if table is None:
        return 1
    extended = extend_grid(grid, select(table, grid))
    if extended is None:
        print("[tuning] no selected point sits on an edge: the grid is not extended")
        return 0
    dump_grid(extended, Path(out_dir) / "GRID_EXT.json")
    added = {name: [p.id for p in c.points if p.extension] for name, c in extended.configurations.items()}
    print(f"[tuning] edge rule triggered; added points: {added}")
    print(f"[tuning] run and tabulate with --grid {Path(out_dir) / 'GRID_EXT.json'}")
    return 0


def recheck(grid: Grid, out_dir: Path, name: str, point_id_: str) -> int:
    """Run one point again and compare it with the first run byte for byte; return the exit code."""
    out_dir = Path(out_dir)
    point = next(p for p in grid.configurations[name].points if p.id == point_id_)
    first = out_dir / name / point.id
    second = out_dir / "recheck" / name / point.id
    if second.exists():
        shutil.rmtree(second)
    outcome = _execute(grid, name, point, second)
    report: Dict[str, Any] = {"configuration": name, "point": point.id, "second_run": outcome,
                              "per_user_csv_identical": False, "final_global_sha256_equal": False,
                              "final_server_state_sha256_equal": False}
    if outcome == "ok" and (first / "results.json").exists():
        with open(first / "results.json") as handle:
            a = json.load(handle)
        with open(second / "results.json") as handle:
            b = json.load(handle)
        report["final_global_sha256_equal"] = a["final_global_sha256"] == b["final_global_sha256"]
        report["final_server_state_sha256_equal"] = a["final_server_state_sha256"] == b["final_server_state_sha256"]
        kept = ("hostname", "git_commit", "torch_threads") + VERSION_COLUMNS
        report["environment"] = [{key: run["environment"][key] for key in kept} for run in (a, b)]
        report["per_user_csv_identical"] = (first / "per_user.csv").read_bytes() == (second / "per_user.csv").read_bytes()
        report["wall_clock_seconds"] = [a["wall_clock_seconds"], b["wall_clock_seconds"]]
    with open(out_dir / f"RECHECK_{name}__{point.id}.json", "w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    passed = bool(report["per_user_csv_identical"] and report["final_global_sha256_equal"]
                  and report["final_server_state_sha256_equal"])
    print(f"[tuning] recheck {name}/{point.id}: {'IDENTICAL' if passed else 'DIFFERENT'} {report}")
    return 0 if passed else 1


def probe(out_dir: Path) -> int:
    """Run the whole flow on a tiny synthetic bundle; return 0 only if every step works on this machine.

    Four methods, two points each, two rounds, sixteen synthetic users. Nothing
    of the real bundle is read and no number of the probe means anything.
    """
    from fedrec_foundation.v2.testing import publish_synthetic_bundle

    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; the probe needs a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    publish_synthetic_bundle(out_dir / "bundle", num_users=16, num_items=40)
    bpr_format, pfedrec_format = "k{local_epochs}_lr{lr:g}_{item_aggregation}", "k{local_epochs}_lr{lr:g}_eta{lr_eta:g}"

    def bpr_points() -> List[Dict[str, Any]]:
        return [{"id": bpr_format.format(local_epochs=k, lr=lr, item_aggregation=rule),
                 "set": {"local_epochs": k, "lr": lr}, "item_aggregation": rule}
                for k, lr, rule in ((1, 0.02, "mean"), (2, 0.08, "rowwise"))]

    raw = {
        "name": "probe on a synthetic bundle (no real data, no meaning)", "seed": 3, "rounds": 2,
        "fraction_train": 0.5, "eval_every": 1, "bundle": str(out_dir / "bundle"), "unpinned": True,
        "edge_rule": {"axis": "lr", "factor": 4.0},
        "configurations": {
            "baseline": {"method": "baseline", "fixed": {}, "id_format": bpr_format, "points": bpr_points()},
            "personalized": {"method": "personalized", "fixed": {}, "id_format": bpr_format, "points": bpr_points()},
            "pfedrec": {"method": "pfedrec", "fixed": {}, "id_format": pfedrec_format, "points": [
                {"id": pfedrec_format.format(local_epochs=k, lr=lr, lr_eta=eta),
                 "set": {"local_epochs": k, "lr": lr, "lr_eta": eta}, "item_aggregation": "mean"}
                for k, lr, eta in ((1, 0.1, 80), (2, 0.4, 20))]},
            "adaptive_sum": {"method": "adaptive", "fixed": {"fusion_init": "sum"}, "id_format": bpr_format,
                             "points": bpr_points()},
        },
    }
    grid_path = out_dir / "GRID.json"
    with open(grid_path, "w") as handle:
        json.dump(raw, handle, indent=2)
    grid, runs = load_grid(grid_path), out_dir / "runs"
    if run_grid(grid, runs, parallel=2)["failed"] or write_table(grid, grid_path, runs) != 0:
        return 1
    if write_extension(grid, runs) != 0:
        return 1
    extended_path = runs / "GRID_EXT.json"
    if extended_path.exists():
        extended = load_grid(extended_path)
        if run_grid(extended, runs, parallel=2)["failed"] or write_table(extended, extended_path, runs) != 0:
            return 1
    for name, configuration in grid.configurations.items():
        if recheck(grid, runs, name, configuration.points[0].id) != 0:
            return 1
    print(f"[tuning] probe passed: run, table, edge rule, re-check work on this machine ({out_dir})", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line: ``run`` the grid, build the ``table``, ``extend`` the grid, ``recheck`` a point or ``probe``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "table", "extend", "recheck", "probe"))
    parser.add_argument("--grid", type=Path, default=None, help="the grid file (every command but probe)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--only", nargs="+", default=None, help="run only these configurations")
    parser.add_argument("--configuration", default=None, help="recheck: the configuration of the point")
    parser.add_argument("--point", default=None, help="recheck: the id of the point")
    args = parser.parse_args(argv)
    if args.command == "probe":
        return probe(args.out)
    if args.grid is None:
        parser.error(f"{args.command} needs --grid")
    grid = load_grid(args.grid)
    if args.command == "run":
        counts = run_grid(grid, args.out, args.parallel, args.only)
        print(f"[tuning] {counts}", flush=True)
        return 0 if counts["failed"] == 0 else 1
    if args.command == "table":
        return write_table(grid, args.grid, args.out)
    if args.command == "extend":
        return write_extension(grid, args.out)
    if args.configuration is None or args.point is None:
        parser.error("recheck needs --configuration and --point")
    return recheck(grid, args.out, args.configuration, args.point)


if __name__ == "__main__":
    raise SystemExit(main())
