"""Registered diagnostic: the Baseline's user rows at its selected configuration (descriptive).

    # probe (README section 6): T4, T1, T2, T5, then OWN on the first 200 users (T3); PASS/FAIL and timing only
    python scripts/thesis/v2_baseline_user_rows.py analyse --route archive \\
        --runs-dir results/federated_v2/final_runs/runs/baseline \\
        --states-root /mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/baseline \\
        --threads 1 --limit-users 200 --no-write
    # full run: the same checks on every user, then Block A and Block B, ANALYSIS.json and PER_USER.csv.gz
    python scripts/thesis/v2_baseline_user_rows.py analyse --route archive \\
        --runs-dir results/federated_v2/final_runs/runs/baseline \\
        --states-root /mnt/nfs-data/vinh_dataset/movie-rec/federated_v2/final_runs/baseline \\
        --threads 1 --out results/federated_v2/baseline_user_rows
    # fallback (README section 6): only for a seed whose archived round-1 or round-100 file is missing or fails
    # its manifest line, with the lean re-run of that seed in DIR (same machine)
    python scripts/thesis/v2_baseline_user_rows.py analyse --route reexecution --states-dir 42=DIR ... --out ...

Implements ``results/federated_v2/baseline_user_rows/README.md`` v1.2: the preconditions and the trust checks of
section 6 in the order T4, T1, T2, T5, T3; Block A and Block B of section 3; the statistics of section 4 through
``v2_final.paired_quantities``; the reporting case of section 5 and the prediction outcomes of section 7; the two
output files of section 9. The fixed sentences of section 5 are NOT generated: ``RESULT.md`` is filled by hand from
``ANALYSIS.json``. Review of 2026-12-22 (``_workspace/A-baseline-user-rows/04_tool_review_findings.md``) applied.

Order and exposure. Preconditions are checked first and refuse to run (exit 2) before any state is read. Then
T4, T1, T2, T5 and T3 run, each for the three seeds before the next check. Until all five pass, no Block A or
Block B quantity is computed, printed or written; a failed check exits 3 and writes no file. The probe
(``--limit-users N --no-write``) scores OWN only and prints PASS/FAIL lines and timings. The full run prints no
Block A / Block B number either: the numbers are only in the two output files.

Readings of the README (v1.1 points reported to the coordinator, v1.2 section 6; review findings in brackets):

1. Preconditions are injectable only through the Python API (``Preconditions``, ``Registration``, ``bundle``);
   the command line always uses the registered values. A non-registered precondition, registration or bundle is
   refused when ``--out`` is the registered output folder, and with the registered ones the full run writes
   only into the registered output folder [M1]. ``FEDREC_FOUNDATION_V2_DATA_DIR`` set with the registered
   settings is refused; the loaded bundle directory is recorded [m10]. The ``git diff --quiet 6a87dbd HEAD``
   precondition also covers ``v2_final.py``, ``gate_stats.py`` and ``inspect_global_state.py`` [m7].
2. "đã commit" (sections 2 and 6, T3): the per-seed input files that are read (``RUN.json``,
   ``CROSSCHECK.json``, the Flower ``results.json``, ``per_user.csv`` and its sidecar) must be tracked and
   unchanged against HEAD; checked with the preconditions, before any state is read.
3. Route (section 6, D5): ``--route archive`` reads every state from the archive. ``--route reexecution`` takes
   ``--states-dir SEED=DIR`` (the lean re-run of that seed). The manifest is always required and must hash to
   the recorded value [m1]; a file of that seed is taken from DIR only if its archived copy is missing or does
   not match its manifest line, and a ``--states-dir`` whose seed has both archived files intact is refused as
   an argument error, exit 2, before any state of that seed is read [m2]. The extra T1 checks of a re-run apply
   to that seed, including the re-run's machine and library versions [R1]; a re-run round-1 file has no recorded
   hash of its own, only the run-level checks and T2. Every state file is read once: its bytes are hashed and
   loaded from memory [m3].
4. T5 (finite tensors and scores) is checked on every loaded or rebuilt tensor before T3; the substituted S1,
   S2 and S3 tables are built and checked right after T3, before Block A [m4]; the scores are checked when they
   are computed (OWN in T3, the substituted variants in Block B): a non-finite score fails T5 there. T4 also
   asserts the registered population: users not selected in round 1, users with more than 512 training items,
   group sizes [m6].
5. ``trust_checks`` keeps the run order in a key ``order`` because the JSON keys are sorted.
6. ``donor_sha256`` is ``hashlib.sha256`` over the little-endian int64 bytes of the donor array (C order);
   ``donor[u]`` is the user whose round-100 row user ``u`` receives under S3.
7. ||p-bar^100|| of Block A is the norm of the float64 mean row (Block A is computed in float64); S1 uses that
   mean cast to float32.
8. "Same side of the central threshold" (section 7, A1-A4): A1 0.2, A3 0.5, A4 1.15; for A2 the three regions
   at or below 0.1, inside (0.1, 0.6), at or above 0.6. A value equal to a central threshold is on no side.
9. ``group_outside_margin`` (section 5) is evaluated only in case (i) (null otherwise): a group whose interval
   lies entirely outside (-0.01, 0.01), i.e. L_G >= 0.01 ("above") or U_G <= -0.01 ("below").
10. The up / tied / down counts are those of d(u) = _seed_mean(X) - _seed_mean(OWN) on NDCG@10; a count that does
    not satisfy n_nonzero = up + down stops the tool like a failed check (exit 3, nothing written); the message
    names the comparison only, no count [m5].
11. The two output files are written to temporary names in the output folder and only then published under
    their names, without overwriting; any exception removes the temporaries and a file already published by the
    same call [m9]. ``inputs.<seed>.archive_path_matches_run_json`` is false when the archive folder read is not
    the ``private_state.archive_path`` of RUN.json (``ARCHIVE_ROOT`` override) [R2].

Exit codes: 0 done (or the probe passed); 2 refused to run (precondition, arguments, an output file exists,
an input file missing); 3 a trust check failed (nothing written).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
for _entry in (REPO / "scripts" / "foundation", REPO / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from fedrec_foundation.v2.bundle import _ENV_OVERRIDE as BUNDLE_ENV  # noqa: E402  (FEDREC_FOUNDATION_V2_DATA_DIR)
from fedrec_foundation.v2.bundle import BundleV2, derived_v2_dir, load_bundle_v2  # noqa: E402
from fedrec_foundation.v2.lean_run import build_method  # noqa: E402
from fedrec_foundation.v2.method import Method  # noqa: E402
from fedrec_foundation.v2.ranking import hit_at_k, ndcg_at_k, rank_of_target  # noqa: E402
from fedrec_foundation.v2.server import _state_sha256  # noqa: E402
from thesis import gate_stats  # noqa: E402  (reached through v2_final.paired_quantities; its hash is recorded)
from thesis import v2_final  # noqa: E402
from thesis.inspect_global_state import summarise_state  # noqa: E402

# ---------------------------------------------------------------------------
# Registered constants (README sections 2-9). Not command-line knobs.
# ---------------------------------------------------------------------------

TOOL_REL = "scripts/thesis/v2_baseline_user_rows.py"
OUT_REL = "results/federated_v2/baseline_user_rows"
METHOD = "baseline"
SEEDS: Tuple[int, ...] = v2_final.SEEDS                     # (42, 43, 44); paired_quantities needs exactly these three
GROUPS: Tuple[str, ...] = ("sparse", "medium", "dense")
SCOPES: Tuple[str, ...] = ("all",) + GROUPS
METRICS: Tuple[str, ...] = ("ndcg10", "hr10", "mrr")
HEAVY_ITEMS = 512                                           # Block A: users with more than 512 training items
DERANGEMENT_SEED = 42                                       # S3, the same permutation for the three seeds
MARGIN = 0.01                                               # section 5
B2_MARGIN = 0.001                                           # section 7, B2
ROUTES: Tuple[str, ...] = ("archive", "reexecution")
CHECK_ORDER: Tuple[str, ...] = ("T4", "T1", "T2", "T5", "T3")
OUTPUT_FILES: Tuple[str, ...] = ("ANALYSIS.json", "PER_USER.csv.gz")
PER_USER_COLUMNS: Tuple[str, ...] = (
    "seed", "user_idx", "user_group", "n_train", "participations", "norm_p0", "norm_p100", "r", "cos",
    "own_valid_rank", "own_test_rank", "s1_valid_rank", "s1_test_rank", "s2_test_rank", "s3_test_rank", "s3_donor")
# (comparison key, variant, list) of section 3: S1, S2, S3 on test, S1 on validation
COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("S1_test", "s1", "test"), ("S2_test", "s2", "test"), ("S3_test", "s3", "test"), ("S1_valid", "s1", "valid"))
# (rank key, variant, list) of the six scored lists
SCORED: Tuple[Tuple[str, str, str], ...] = (
    ("own_test", "own", "test"), ("s1_test", "s1", "test"), ("s2_test", "s2", "test"), ("s3_test", "s3", "test"),
    ("own_valid", "own", "valid"), ("s1_valid", "s1", "valid"))

REGISTERED_CONTRACT = "84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd"
REGISTERED_RUN_IDS: Dict[int, str] = {
    42: "20261217-084644-295fb7", 43: "20261217-140832-d54083", 44: "20261217-193421-fcc76f"}
REGISTERED_FINAL_GLOBAL_SHA256: Dict[int, str] = {
    42: "8c32c53c983f43193cc6b5d184903173ffda1e85d4408016eb9ed7d3ce34edc7",
    43: "f53bb1e7d51f39a1de08bd9a1ab3872216256382629130c0b0c6445a8d708829",
    44: "dee4cce479a46a9d8a3ea723e35a34191b792d05612fefadddcc6cbbd4bccb82"}
REGISTERED_MANIFEST_SHA256: Dict[int, str] = {
    42: "6de418631c21d82072319d90049b5cda7bb942f2d2f6d481f9b70b5905da178b",
    43: "9a6aeba1899de80cba173984663f4fc781ccfd822551740a1c60d7c4dc86d06e",
    44: "757381426b9e7159cbe23b1fa861173efb4b228e2d0b15cdd81dd126d43e3dd0"}
# results/federated_v2/final_runs/README.md 2.2.1: sha256 of json.dumps(selected_clients_per_round)
REGISTERED_SELECTED_SHA256: Dict[int, str] = {
    42: "6c03de4e23e51f094f7f07b3d537a8a03ca91928de483b89d46b553cbb032761",
    43: "1548e4fb056d5410096e4b96286e8254e117c12f452265e2a2c0547d1097aa7e",
    44: "2171b92b4112275e5cbe6a148cd1d6789e6f3ef24ab07e5140abc10bf0d5da7c"}
REGISTERED_FINAL_ROUND = 100
# README section 2 (population of the pinned bundle and the client selection of round 1), asserted in T4 [m6]
REGISTERED_USERS_NOT_IN_ROUND_1 = 5436
REGISTERED_USERS_HEAVY = 364
REGISTERED_GROUP_SIZES: Dict[str, int] = {"sparse": 809, "medium": 2322, "dense": 2909}
CODE_COMMIT = "6a87dbd"
CODE_PATHS: Tuple[str, ...] = (
    "scripts/foundation/fedrec_foundation", "federated-baseline-cf/federated_baseline_cf",
    "scripts/thesis/v2_final.py", "scripts/thesis/gate_stats.py", "scripts/thesis/inspect_global_state.py")   # [m7]
CLEAN_PATHS: Tuple[str, ...] = (
    TOOL_REL, "scripts/foundation/fedrec_foundation", "federated-baseline-cf/federated_baseline_cf", "data/derived_v2",
    "scripts/thesis/__init__.py", "scripts/thesis/v2_final.py", "scripts/thesis/gate_stats.py",
    "scripts/thesis/v2_equivalence_gate.py", "scripts/thesis/v2_tuning.py", "scripts/thesis/inspect_global_state.py")


class Refused(RuntimeError):
    """The tool refuses to run (a precondition, an argument, an existing output, a missing input); exit 2.

    Parameters
    ----------
    what : str
        ``precondition``, ``outputs``, ``inputs`` or ``arguments``.
    message : str
    """

    def __init__(self, what: str, message: str) -> None:
        super().__init__(f"{what}: {message}")
        self.what = what


class CheckFailed(RuntimeError):
    """A trust check of README section 6 failed; nothing is written (exit 3).

    Parameters
    ----------
    check : str
        ``T1`` ... ``T5``, or ``counts`` (the cross-check n_nonzero = up + down).
    message : str
        What failed. Never holds a Block A or Block B quantity.
    """

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check = check


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Preconditions:
    """The preconditions of README section 6 (refuse to run when one is not met).

    Attributes
    ----------
    hostname, python_version, torch_version, numpy_version : str
        The training machine and its library versions (= ``run_environment`` of ``RUN.json``).
    torch_threads : int
        torch threads during the analysis.
    code_commit : Optional[str]
        ``git diff --quiet <code_commit> HEAD -- <code_paths>`` must hold; None skips it (tests only).
    code_paths : Tuple[str, ...]
    clean_paths : Tuple[str, ...]
        ``git status --porcelain`` must be empty on these paths (empty tuple: not checked; tests only).
    committed_inputs : bool
        The per-seed input files must be tracked and unchanged against HEAD (False: tests only).
    repo : Path
        The checkout the git checks run in.
    """

    hostname: str = "bes-aimachine-02"
    python_version: str = "3.13.5"
    torch_version: str = "2.9.1+cu128"
    numpy_version: str = "2.2.6"
    torch_threads: int = 1
    code_commit: Optional[str] = CODE_COMMIT
    code_paths: Tuple[str, ...] = CODE_PATHS
    clean_paths: Tuple[str, ...] = CLEAN_PATHS
    committed_inputs: bool = True
    repo: Path = REPO

    def __post_init__(self) -> None:
        self.code_paths, self.clean_paths, self.repo = tuple(self.code_paths), tuple(self.clean_paths), Path(self.repo)
        if self.torch_threads < 1:
            raise ValueError(f"torch_threads must be at least 1, got {self.torch_threads}")
        if self.code_commit is not None and not self.code_paths:
            raise ValueError("code_commit needs code_paths")


@dataclass
class Registration:
    """The registered identity of the three Baseline runs (README section 2).

    Attributes
    ----------
    run_ids, final_global_sha256, manifest_sha256, selected_sha256 : Dict[int, str]
        Per seed 42, 43, 44.
    bundle_contract : str
    final_round : int
        The last round (registered 100); round 1 is read for T2.
    users_not_in_round_1 : int
        Users not selected in round 1, at every seed (registered 5436).
    users_heavy : int
        Users with more than 512 training items (registered 364).
    group_sizes : Dict[str, int]
        Users per group (registered 809 / 2322 / 2909).
    """

    run_ids: Dict[int, str] = field(default_factory=lambda: dict(REGISTERED_RUN_IDS))
    final_global_sha256: Dict[int, str] = field(default_factory=lambda: dict(REGISTERED_FINAL_GLOBAL_SHA256))
    manifest_sha256: Dict[int, str] = field(default_factory=lambda: dict(REGISTERED_MANIFEST_SHA256))
    selected_sha256: Dict[int, str] = field(default_factory=lambda: dict(REGISTERED_SELECTED_SHA256))
    bundle_contract: str = REGISTERED_CONTRACT
    final_round: int = REGISTERED_FINAL_ROUND
    users_not_in_round_1: int = REGISTERED_USERS_NOT_IN_ROUND_1
    users_heavy: int = REGISTERED_USERS_HEAVY
    group_sizes: Dict[str, int] = field(default_factory=lambda: dict(REGISTERED_GROUP_SIZES))

    def __post_init__(self) -> None:
        for name in ("run_ids", "final_global_sha256", "manifest_sha256", "selected_sha256"):
            mapping = {int(seed): str(value) for seed, value in getattr(self, name).items()}
            if tuple(sorted(mapping)) != SEEDS:
                raise ValueError(f"{name} must name the seeds {list(SEEDS)}, got {sorted(mapping)}")
            setattr(self, name, mapping)
        if self.final_round < 2:
            raise ValueError(f"final_round must be at least 2 (round 1 is read for T2), got {self.final_round}")
        self.group_sizes = {str(group): int(size) for group, size in self.group_sizes.items()}
        if tuple(sorted(self.group_sizes)) != tuple(sorted(GROUPS)):
            raise ValueError(f"group_sizes must name the groups {list(GROUPS)}, got {sorted(self.group_sizes)}")
        if self.users_not_in_round_1 < 1 or self.users_heavy < 0:
            raise ValueError("users_not_in_round_1 must be positive and users_heavy not negative")


def _registered_out() -> Path:
    return (REPO / OUT_REL).resolve()


def registered_settings(preconditions: "Preconditions", registration: Registration, bundle: Optional[Path]) -> bool:
    """True when the preconditions, the registration and the bundle are the registered ones (the command line)."""
    return preconditions == Preconditions() and registration == Registration() and bundle is None


@dataclass
class AnalyseConfig:
    """Inputs of ``analyse`` (README section 12).

    Attributes
    ----------
    runs_dir : Path
        ``results/federated_v2/final_runs/runs/baseline`` (holds ``seed<S>/``).
    states_root : Path
        Archive folder of the three items (holds ``seed<S>/MANIFEST.sha256`` and
        ``seed<S>/<run_id>/global/global_state_round_*.pt``).
    out : Optional[Path]
        Output folder; None only for the probe.
    route : str
        ``archive`` or ``reexecution``.
    states_dirs : Dict[int, Path]
        ``reexecution`` only: the lean re-run directory of a seed.
    threads : int
        torch threads (the registered run uses 1).
    limit_users : Optional[int]
        The probe: score OWN on the first N users only. Requires ``no_write``.
    no_write : bool
        The probe: write nothing, compute no Block A / Block B quantity.
    bundle : Optional[Path]
        Bundle directory; ``data/derived_v2`` if None (other bundles: tests only).
    preconditions : Preconditions
    registration : Registration
    argv : List[str]
        The command line, recorded in ``ANALYSIS.json``.
    """

    runs_dir: Path
    states_root: Path
    out: Optional[Path] = None
    route: str = "archive"
    states_dirs: Dict[int, Path] = field(default_factory=dict)
    threads: int = 1
    limit_users: Optional[int] = None
    no_write: bool = False
    bundle: Optional[Path] = None
    preconditions: Preconditions = field(default_factory=Preconditions)
    registration: Registration = field(default_factory=Registration)
    argv: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.runs_dir, self.states_root = Path(self.runs_dir), Path(self.states_root)
        self.out = Path(self.out) if self.out is not None else None
        self.bundle = Path(self.bundle) if self.bundle is not None else None
        self.states_dirs = {int(seed): Path(path) for seed, path in self.states_dirs.items()}
        if self.route not in ROUTES:
            raise ValueError(f"--route must be one of {list(ROUTES)}, got {self.route!r}")
        if self.route == "archive" and self.states_dirs:
            raise ValueError("--states-dir is for --route reexecution only")
        if self.route == "reexecution" and not self.states_dirs:
            raise ValueError("--route reexecution needs at least one --states-dir SEED=DIR")
        unknown = sorted(set(self.states_dirs) - set(SEEDS))
        if unknown:
            raise ValueError(f"--states-dir names seeds {unknown}, registered {list(SEEDS)}")
        if self.threads < 1:
            raise ValueError(f"--threads must be at least 1, got {self.threads}")
        if (self.limit_users is not None) != bool(self.no_write):
            raise ValueError("--limit-users N and --no-write go together (the probe)")
        if self.limit_users is not None and self.limit_users < 1:
            raise ValueError(f"--limit-users must be at least 1, got {self.limit_users}")
        if self.no_write and self.out is not None:
            raise ValueError("the probe writes nothing: drop --out")
        if not self.no_write and self.out is None:
            raise ValueError("--out is required (or --limit-users N --no-write for the probe)")
        registered = self.registered()
        if self.out is not None and self.out.resolve() == _registered_out() and not registered:
            injected = [name for name, value in (("preconditions", self.preconditions != Preconditions()),
                                                 ("registration", self.registration != Registration()),
                                                 ("bundle", self.bundle is not None)) if value]
            raise Refused("arguments", f"non-registered {', '.join(injected)} cannot write into the registered "
                                       f"output folder {OUT_REL}")
        if self.out is not None and registered and self.out.resolve() != _registered_out():      # [M1]
            raise Refused("arguments", f"with the registered settings the full run writes only into {OUT_REL}, "
                                       f"not into {self.out} (use the probe, --limit-users N --no-write, to try it)")
        if self.out is not None:
            existing = [name for name in OUTPUT_FILES if (self.out / name).exists()]
            if existing:
                raise Refused("outputs", f"{', '.join(existing)} already in {self.out}: a registered output is never "
                                         "overwritten")

    def registered(self) -> bool:
        """True with the registered preconditions, registration and bundle (always so on the command line)."""
        return registered_settings(self.preconditions, self.registration, self.bundle)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _say(line: str) -> None:
    print(f"[user-rows] {line}", flush=True)


def _git(repo: Path, *args: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["git", "--literal-pathspecs", *args], cwd=str(repo), capture_output=True, text=True)


def _sha256_file(path: Path) -> str:
    return v2_final._sha256(Path(path))


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as handle:
        return json.load(handle)


def _read_bytes(path: Path) -> Tuple[bytes, str]:
    """Read a state file once: its bytes and their sha256 [m3]."""
    data = Path(path).read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _load_state(data: bytes) -> Dict[str, torch.Tensor]:
    """Load one saved global state from the bytes that were hashed (CPU, tensors only) [m3]."""
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _state_name(round_num: int) -> str:
    return f"global_state_round_{round_num:03d}.pt"


def _round_key(round_num: int) -> str:
    return f"round_{round_num:03d}"


def _mean3(values: Sequence[Optional[float]]) -> Optional[float]:
    """TB: the plain mean of the three per-seed values (None if one is missing or not finite)."""
    numbers = [v for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(numbers)) if len(numbers) == len(values) else None


# ---------------------------------------------------------------------------
# Preconditions (refuse to run)
# ---------------------------------------------------------------------------


def check_preconditions(pre: Preconditions) -> Dict[str, Any]:
    """Machine, library versions, torch threads and the git state of the code (README section 6).

    Parameters
    ----------
    pre : Preconditions

    Returns
    -------
    Dict[str, Any]
        What was found (recorded in ``ANALYSIS.json``).

    Raises
    ------
    Refused
        On the first unmet precondition; nothing has been read then.
    """
    found: Dict[str, Any] = {
        "hostname": socket.gethostname(), "python_version": platform.python_version(),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "torch_threads": int(torch.get_num_threads()),
    }
    expected = {"hostname": pre.hostname, "python_version": pre.python_version, "torch_version": pre.torch_version,
                "numpy_version": pre.numpy_version, "torch_threads": pre.torch_threads}
    wrong = [f"{key} is {found[key]!r}, registered {value!r}" for key, value in expected.items() if found[key] != value]
    if wrong:
        raise Refused("precondition", "; ".join(wrong))
    if pre.code_commit is not None:
        done = _git(pre.repo, "diff", "--quiet", pre.code_commit, "HEAD", "--", *pre.code_paths)
        if done.returncode == 1:
            raise Refused("precondition", f"the code at HEAD differs from {pre.code_commit} under "
                                          f"{', '.join(pre.code_paths)}")
        if done.returncode != 0:
            raise Refused("precondition", f"git diff {pre.code_commit} HEAD failed: {done.stderr.strip()}")
    if pre.clean_paths:
        done = _git(pre.repo, "status", "--porcelain", "--untracked-files=all", "--", *pre.clean_paths)
        if done.returncode != 0 or done.stdout.strip():
            lines = done.stdout.strip().splitlines()[:10] if done.returncode == 0 else [done.stderr.strip()]
            raise Refused("precondition", "git status --porcelain is not clean on the registered paths: "
                                          + "; ".join(lines))
    head = _git(pre.repo, "rev-parse", "HEAD")
    found.update({"code_commit": pre.code_commit, "code_paths": list(pre.code_paths),
                  "git_diff_quiet": True if pre.code_commit is not None else None,   # None: not checked (tests)
                  "clean_paths": list(pre.clean_paths),
                  "git_status_clean": True if pre.clean_paths else None,
                  "head": head.stdout.strip() if head.returncode == 0 else None,
                  "registered": pre == Preconditions()})
    return found


@dataclass
class SeedInputs:
    """The committed files of one seed and what the checks load from them."""

    seed: int
    run_id: str
    item_dir: Path
    flower_dir: Path
    run_json: Dict[str, Any] = field(default_factory=dict)
    crosscheck: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)
    per_user: Optional[pd.DataFrame] = None
    states: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    sources: Dict[int, str] = field(default_factory=dict)
    initial: Dict[str, torch.Tensor] = field(default_factory=dict)
    method: Optional[Method] = None

    @property
    def files(self) -> List[Path]:
        return [self.item_dir / "RUN.json", self.item_dir / "CROSSCHECK.json", self.flower_dir / "results.json",
                self.flower_dir / "per_user.csv", self.flower_dir / "per_user.csv.meta.json"]


def locate_inputs(cfg: AnalyseConfig) -> Dict[int, SeedInputs]:
    """Find the committed files of the three seeds (paths only; nothing is parsed).

    Raises
    ------
    Refused
        If a file is missing.
    """
    found: Dict[int, SeedInputs] = {}
    for seed in SEEDS:
        run_id = cfg.registration.run_ids[seed]
        item = cfg.runs_dir / f"seed{seed}"
        entry = SeedInputs(seed=seed, run_id=run_id, item_dir=item, flower_dir=item / "flower" / METHOD / run_id)
        missing = [str(p) for p in entry.files if not p.is_file()]
        if missing:
            raise Refused("inputs", f"seed {seed}: missing {', '.join(missing)}")
        found[seed] = entry
    return found


def check_committed_inputs(inputs: Dict[int, SeedInputs]) -> List[str]:
    """The input files are tracked by git and unchanged against HEAD (staged or not).

    Raises
    ------
    Refused
        If the runs directory is not in a checkout, or a file is untracked or changed.
    """
    first = next(iter(inputs.values()))
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(first.item_dir), capture_output=True,
                         text=True)
    if top.returncode != 0:
        raise Refused("precondition", f"{first.item_dir} is not inside a git checkout")
    repo = Path(top.stdout.strip()).resolve()
    rels = [p.resolve().relative_to(repo).as_posix() for entry in inputs.values() for p in entry.files]
    not_committed = v2_final._not_committed(repo, rels)
    if not_committed:
        raise Refused("precondition", f"input files not committed as they are on disk: {', '.join(not_committed)}")
    return rels


# ---------------------------------------------------------------------------
# Trust checks T4, T1, T2, T5, T3 (README section 6)
# ---------------------------------------------------------------------------


def check_t4(inputs: Dict[int, SeedInputs], bundle: BundleV2, reg: Registration) -> Dict[str, Any]:
    """T4: the bundle contract (loaded bundle and the three results files) and the client selection hash.

    Then the registered population [m6]: users not selected in round 1 (every seed), users with more than
    ``HEAVY_ITEMS`` training items, users per group. These are inputs (README section 2), not results.
    """
    loaded = str(bundle.index.get("contract_sha256"))
    record: Dict[str, Any] = {"bundle_contract_loaded": loaded, "bundle_contract_registered": reg.bundle_contract}
    problems: List[str] = []
    if loaded != reg.bundle_contract:
        problems.append(f"the loaded bundle has contract {loaded[:12]}, registered {reg.bundle_contract[:12]}")
    n = int(bundle.split.num_users)
    for seed, entry in inputs.items():
        contract = str(entry.results.get("bundle_contract"))
        selected_rounds = entry.results.get("selected_clients_per_round")
        selected = _json_sha256(selected_rounds)
        outside = n - len({int(u) for u in (selected_rounds or [[]])[0]})
        record[str(seed)] = {"bundle_contract": contract, "selected_clients_sha256": selected,
                             "users_not_in_round_1": outside}
        if contract != reg.bundle_contract:
            problems.append(f"seed {seed}: results.json has contract {contract[:12]}")
        if selected != reg.selected_sha256[seed]:
            problems.append(f"seed {seed}: sha256 of selected_clients_per_round is {selected[:12]}, registered "
                            f"{reg.selected_sha256[seed][:12]}")
        if outside != reg.users_not_in_round_1:
            problems.append(f"seed {seed}: {outside} users are not in round 1, registered {reg.users_not_in_round_1}")
    groups = np.asarray(bundle.split.user_group).astype(str)
    sizes = {group: int((groups == group).sum()) for group in GROUPS}
    heavy = int((np.diff(np.asarray(bundle.split.train_indptr)) > HEAVY_ITEMS).sum())
    record["population"] = {"users": n, "group_sizes": sizes, "users_heavy": heavy, "heavy_items": HEAVY_ITEMS}
    if sizes != reg.group_sizes:
        problems.append(f"the bundle has groups {sizes}, registered {reg.group_sizes}")
    if heavy != reg.users_heavy:
        problems.append(f"the bundle has {heavy} users with more than {HEAVY_ITEMS} training items, registered "
                        f"{reg.users_heavy}")
    if problems:
        raise CheckFailed("T4", "; ".join(problems))
    record["status"] = "pass"
    return record


def _manifest_lines(path: Path) -> Dict[str, str]:
    lines: Dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            digest, _, rel = line.partition("  ")
            lines[rel.strip()] = digest.strip()
    return lines


def _t1_seed(cfg: AnalyseConfig, entry: SeedInputs) -> Dict[str, Any]:
    """T1 for one seed; loads the round-1 and final-round states into ``entry.states``."""
    reg, seed = cfg.registration, entry.seed
    final = reg.final_round

    def fail(message: str) -> None:
        raise CheckFailed("T1", f"seed {seed}: {message}")

    recorded = str(entry.results.get("final_global_sha256"))
    if recorded != reg.final_global_sha256[seed]:
        fail(f"results.json records final_global_sha256 {recorded[:12]}, registered {reg.final_global_sha256[seed][:12]}")
    run = entry.run_json
    if run.get("classification") != "a" or run.get("lean_substituted") is not False \
            or run.get("crosscheck_identical") is not True:
        fail(f"RUN.json has classification {run.get('classification')!r}, lean_substituted "
             f"{run.get('lean_substituted')!r}, crosscheck_identical {run.get('crosscheck_identical')!r} "
             "(registered: 'a', false, true)")
    ok_flower = [a for a in run.get("attempts") or [] if a.get("path") == "flower" and a.get("results_status") == "ok"]
    if len(ok_flower) != 1 or Path(str(ok_flower[0].get("run_dir", ""))).name != entry.run_id:
        fail(f"RUN.json does not name {entry.run_id} as its one successful Flower attempt")
    cross = entry.crosscheck
    hashes = cross.get("final_global_sha256")
    if cross.get("identical") is not True or not isinstance(hashes, list) or len(hashes) != 2 \
            or any(h != recorded for h in hashes):
        fail("CROSSCHECK.json is not identical or its two final_global_sha256 are not the recorded one")
    private = run.get("private_state") or {}
    manifest_recorded = private.get("manifest_sha256")
    if manifest_recorded != reg.manifest_sha256[seed]:
        fail(f"RUN.json records manifest_sha256 {str(manifest_recorded)[:12]}, registered {reg.manifest_sha256[seed][:12]}")

    archive = cfg.states_root / f"seed{seed}"
    manifest = archive / "MANIFEST.sha256"
    rerun = cfg.states_dirs.get(seed)
    if not manifest.is_file():                                     # required on both routes [m1]
        fail(f"{manifest} is missing")
    manifest_sha = _sha256_file(manifest)
    if manifest_sha != manifest_recorded:
        fail(f"sha256 of {manifest} is {manifest_sha[:12]}, RUN.json records {str(manifest_recorded)[:12]}")
    lines = _manifest_lines(manifest)

    # The archived copies, each read once [m3]; the route is decided before any state is loaded [m2].
    archived: Dict[int, Tuple[Path, Optional[bytes], Optional[str], str]] = {}
    for round_num in (1, final):
        rel = f"{entry.run_id}/global/{_state_name(round_num)}"
        expected = lines.get(rel)
        if expected is None:
            fail(f"MANIFEST.sha256 has no line for {rel}")
        path = archive / rel
        data, sha = _read_bytes(path) if path.is_file() else (None, None)
        archived[round_num] = (path, data, sha, str(expected))
    intact = {r: sha is not None and sha == expected for r, (_, _, sha, expected) in archived.items()}
    if rerun is not None and all(intact.values()):
        raise Refused("arguments", f"--states-dir {seed}={rerun}: both archived files of seed {seed} match their "
                                   "manifest lines; the archive is the only route (README section 6)")

    files: Dict[str, Any] = {}
    replaced: Dict[str, str] = {}
    for round_num in (1, final):
        path, data, sha, expected = archived[round_num]
        if intact[round_num]:
            source = "archive"
        elif rerun is not None:
            replaced[_round_key(round_num)] = "missing" if data is None else "checksum"
            path, source = rerun / _state_name(round_num), "reexecution"
            if not path.is_file():
                fail(f"{path} (re-run) is missing")
            data, sha = _read_bytes(path)
        else:
            fail(f"{path} is {'missing' if data is None else 'not the file of its manifest line'}")
        assert data is not None
        entry.states[round_num] = _load_state(data)
        entry.sources[round_num] = source
        files[_round_key(round_num)] = {"path": str(path), "source": source, "file_sha256": sha,
                                        "manifest_line": expected}

    state_sha = _state_sha256(entry.states[final])
    if state_sha != recorded:
        fail(f"_state_sha256 of {_state_name(final)} is {state_sha[:12]}, recorded {recorded[:12]}")
    archive_read = os.path.abspath(str(archive))
    record: Dict[str, Any] = {
        "run_id": entry.run_id, "final_global_sha256_recorded": recorded,
        f"state_sha256_{_round_key(final)}": state_sha, "files": files,
        "manifest_sha256": manifest_sha, "manifest_sha256_recorded": manifest_recorded,
        "archive_path_read": archive_read,
        "archive_path_run_json": private.get("archive_path"),
        "archive_path_matches_run_json": archive_read == str(private.get("archive_path")),     # [R2]
        "run_json": {k: run.get(k) for k in ("classification", "lean_substituted", "crosscheck_identical")},
        "run_environment": ok_flower[0].get("run_environment"),
        "replaced": replaced or None,
    }
    if rerun is not None:
        record["reexecution"] = _t1_reexecution(entry, rerun, recorded, cfg.preconditions, fail)
    return record


def _t1_reexecution(entry: SeedInputs, rerun: Path, recorded: str, pre: Preconditions,
                    fail: Callable[[str], None]) -> Dict[str, Any]:
    """The extra T1 checks of a lean re-run (README section 6), including its machine and versions [R1]."""
    results_path = rerun / "results.json"
    if not results_path.is_file():
        fail(f"{results_path} (re-run) is missing")
    rerun_results = _load_json(results_path)
    environment = rerun_results.get("environment") or {}
    for key in ("hostname", "python_version", "torch_version", "numpy_version"):
        if environment.get(key) != getattr(pre, key):
            fail(f"the re-run records {key} {environment.get(key)!r}, registered {getattr(pre, key)!r} "
                 "(a re-run is made on the same machine)")
    if rerun_results.get("final_global_sha256") != recorded:
        fail("the re-run's final_global_sha256 is not the recorded one")
    for key in ("selected_clients_per_round", "train_loss_per_round", "in_loop"):
        if rerun_results.get(key) != entry.results.get(key):
            fail(f"the re-run's {key} is not the Flower run's")
    per_user = rerun / "per_user.csv"
    expected = (entry.crosscheck.get("per_user_csv_sha256") or {})
    actual = _sha256_file(per_user) if per_user.is_file() else None
    if not expected or any(value != actual for value in expected.values()):
        fail("sha256 of the re-run's per_user.csv is not per_user_csv_sha256 of CROSSCHECK.json")
    return {"dir": str(rerun), "results_status": rerun_results.get("status"),
            "wall_clock_seconds": rerun_results.get("wall_clock_seconds"), "per_user_csv_sha256": actual,
            "environment": {key: environment.get(key) for key in
                            ("hostname", "python_version", "torch_version", "numpy_version", "torch_threads")}}


def check_t1(cfg: AnalyseConfig, inputs: Dict[int, SeedInputs]) -> Dict[str, Any]:
    """T1: identity by hash, manifest, RUN.json and CROSSCHECK.json (and the re-run checks); loads the states."""
    record: Dict[str, Any] = {str(seed): _t1_seed(cfg, entry) for seed, entry in inputs.items()}
    record["status"] = "pass"
    return record


def check_t2(inputs: Dict[int, SeedInputs], bundle: BundleV2) -> Dict[str, Any]:
    """T2: the rows of users not selected in round 1 are bit-identical to the rebuilt initial state.

    Builds the Baseline method of each seed from ``config.hparams`` and its initial state
    (``build_method(...).initial_global(seed)``), kept for Block A and S2.
    """
    record: Dict[str, Any] = {}
    problems: List[str] = []
    for seed, entry in inputs.items():
        hparams = dict((entry.results.get("config") or {}).get("hparams") or {})
        entry.method = build_method(METHOD, bundle, hparams, "cpu")
        entry.initial = entry.method.initial_global(seed)
        round1 = entry.states[1]
        selected = {int(u) for u in entry.results["selected_clients_per_round"][0]}
        others = [u for u in range(bundle.split.num_users) if u not in selected]
        counts: Dict[str, int] = {}
        for key in ("user_embeddings.weight", "user_bias.weight"):
            new, old = round1[key], entry.initial[key]
            if tuple(new.shape) != tuple(old.shape) or new.dtype != old.dtype:
                problems.append(f"seed {seed}: {key} of round 1 has shape {tuple(new.shape)} {new.dtype}, the rebuilt "
                                f"initial state {tuple(old.shape)} {old.dtype}")
                counts[key] = len(others)
                continue
            counts[key] = sum(0 if torch.equal(new[u], old[u]) else 1 for u in others)
        record[str(seed)] = {"users_not_in_round_1": len(others),
                             "rows_differing_user_embeddings": counts["user_embeddings.weight"],
                             "rows_differing_user_bias": counts["user_bias.weight"]}
        if counts["user_embeddings.weight"] or counts["user_bias.weight"]:
            problems.append(f"seed {seed}: {counts['user_embeddings.weight']} user rows and "
                            f"{counts['user_bias.weight']} user-bias rows of users not selected in round 1 differ "
                            "from the rebuilt initial state")
    if problems:
        raise CheckFailed("T2", "; ".join(problems))
    record["status"] = "pass"
    return record


def _nonfinite(state: Dict[str, torch.Tensor]) -> List[str]:
    return [key for key, value in state.items() if not bool(torch.isfinite(value).all())]


def check_t5(inputs: Dict[int, SeedInputs], final_round: int) -> Dict[str, Any]:
    """T5 (tensors): every loaded or rebuilt tensor is finite. Scores are checked when computed."""
    record: Dict[str, Any] = {}
    problems: List[str] = []
    for seed, entry in inputs.items():
        bad = {_round_key(1): _nonfinite(entry.states[1]), _round_key(final_round): _nonfinite(entry.states[final_round]),
               "initial": _nonfinite(entry.initial)}
        record[str(seed)] = {"nonfinite_tensors": bad}
        problems += [f"seed {seed}: {where} {keys}" for where, keys in bad.items() if keys]
    if problems:
        raise CheckFailed("T5", "non-finite tensors: " + "; ".join(problems))
    record["status"] = "pass"
    record["scores"] = "checked at every scoring (OWN in T3, S1 / S2 / S3 in Block B)"
    return record


def score_ranks(method: Method, state: Dict[str, torch.Tensor], bundle: BundleV2, target: str,
                users: Sequence[int], label: str) -> np.ndarray:
    """Rank of the target of every user under one global state (``client_scores`` + ``rank_of_target``).

    Parameters
    ----------
    method : Method
        The Baseline method; its scoring model is rebuilt when ``state`` holds other tensor objects, so the
        caller passes one state object for all users of a (seed, variant).
    state : Dict[str, torch.Tensor]
    bundle : BundleV2
    target : str
        ``"valid"`` or ``"test"``.
    users : Sequence[int]
    label : str
        Names the scoring in a T5 failure.

    Returns
    -------
    numpy.ndarray
        int64 ranks aligned with ``users``.

    Raises
    ------
    CheckFailed
        T5 if a score is not finite.
    """
    lists = bundle.lists
    candidates = lists.valid_candidates if target == "valid" else lists.test_candidates
    positions = lists.valid_pos_index if target == "valid" else lists.test_pos_index
    width = int(candidates.shape[1])
    ranks = np.empty(len(users), dtype=np.int64)
    for k, user in enumerate(users):
        scores = np.asarray(method.client_scores(state, {}, {}, int(user), candidates[int(user)]), dtype=np.float64)
        if scores.shape != (width,):
            raise ValueError(f"user {int(user)}: expected {width} scores, got shape {scores.shape}")
        if not bool(np.isfinite(scores).all()):
            raise CheckFailed("T5", f"{label}: a score of user {int(user)} on the {target} list is not finite")
        ranks[k] = rank_of_target(scores, int(positions[int(user)]))
    return ranks


def check_t3(inputs: Dict[int, SeedInputs], bundle: BundleV2, final_round: int,
             limit_users: Optional[int]) -> Tuple[Dict[str, Any], Dict[int, Dict[str, np.ndarray]]]:
    """T3: OWN reproduces every ``valid_rank`` and ``test_rank`` of the committed ``per_user.csv``.

    Returns
    -------
    Tuple[Dict[str, Any], Dict[int, Dict[str, numpy.ndarray]]]
        The record and, per seed, the OWN ranks ``own_valid`` / ``own_test`` (reused by Block B).
    """
    n = bundle.split.num_users
    users = list(range(n if limit_users is None else min(int(limit_users), n)))
    record: Dict[str, Any] = {"users_scored": len(users)}
    own: Dict[int, Dict[str, np.ndarray]] = {}
    problems: List[str] = []
    for seed, entry in inputs.items():
        table = entry.per_user
        if table is None or any(c not in table.columns for c in ("user_idx", "valid_rank", "test_rank")) \
                or len(table) != n or not np.array_equal(table["user_idx"].to_numpy(), np.arange(n)):
            raise CheckFailed("T3", f"seed {seed}: per_user.csv does not hold the {n} users in order with valid_rank "
                                    "and test_rank")
        state = entry.states[final_round]
        own[seed] = {}
        mismatches: Dict[str, int] = {}
        for target in ("valid", "test"):
            ranks = score_ranks(entry.method, state, bundle, target, users, f"OWN seed {seed}")
            committed = table[f"{target}_rank"].to_numpy()[: len(users)]
            mismatches[target] = int((ranks != committed).sum())
            own[seed][f"own_{target}"] = ranks
        record[str(seed)] = {"valid_rank_mismatches": mismatches["valid"], "test_rank_mismatches": mismatches["test"]}
        if mismatches["valid"] or mismatches["test"]:
            problems.append(f"seed {seed}: {mismatches['valid']} valid and {mismatches['test']} test ranks differ")
    if problems:
        raise CheckFailed("T3", "; ".join(problems))
    record["status"] = "pass"
    return record, own


# ---------------------------------------------------------------------------
# Block A (README section 3)
# ---------------------------------------------------------------------------


def _group_stats(r: np.ndarray, ratio: np.ndarray, cos: np.ndarray, n_train: np.ndarray,
                 participations: np.ndarray) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    if r.size == 0:
        return {"n": 0}
    return {
        "n": int(r.size),
        "r_median": float(np.median(r)), "r_mean": float(np.mean(r)),
        "r_p10": float(np.percentile(r, 10)), "r_p90": float(np.percentile(r, 90)),
        "share_r_above_1": float(np.mean(r > 1.0)), "share_r_below_0_1": float(np.mean(r < 0.1)),
        "norm_ratio_median": float(np.median(ratio)), "cos_median": float(np.median(cos)),
        "spearman_r_n_train": float(spearmanr(r, n_train).statistic) if r.size > 1 else None,
        "spearman_r_participations": float(spearmanr(r, participations).statistic) if r.size > 1 else None,
    }


def block_a_seed(initial: Dict[str, torch.Tensor], final_state: Dict[str, torch.Tensor], groups: np.ndarray,
                 n_train: np.ndarray, participations: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Block A of one seed: displacement of the user rows from round 0 to the final round (float64).

    Parameters
    ----------
    initial, final_state : Dict[str, torch.Tensor]
        The rebuilt initial state (round 0) and the final global state.
    groups : numpy.ndarray
        Group of every user.
    n_train : numpy.ndarray
        Training items of every user (``np.diff(split.train_indptr)``).
    participations : numpy.ndarray
        k_u: rounds in which the user was selected.

    Returns
    -------
    Tuple[Dict[str, Any], Dict[str, numpy.ndarray]]
        ``{"groups": ..., "table": ...}`` and the per-user arrays ``norm_p0``, ``norm_p100``, ``r``, ``cos``.
    """
    p0_t, p100_t = initial["user_embeddings.weight"], final_state["user_embeddings.weight"]
    p0 = p0_t.detach().cpu().numpy().astype(np.float64)
    p100 = p100_t.detach().cpu().numpy().astype(np.float64)
    norm0, norm100 = np.linalg.norm(p0, axis=1), np.linalg.norm(p100, axis=1)
    r = np.linalg.norm(p100 - p0, axis=1) / norm0
    ratio = norm100 / norm0
    cos = (p100 * p0).sum(axis=1) / (norm100 * norm0)
    masks = {"all": np.ones(groups.size, dtype=bool)}
    masks.update({g: groups == g for g in GROUPS})
    group_stats = {scope: _group_stats(r[m], ratio[m], cos[m], n_train[m], participations[m])
                   for scope, m in masks.items()}

    light = n_train <= HEAVY_ITEMS
    users_now = {row["name"]: row for row in summarise_state(
        {"user_embeddings.weight": p100_t, "item_embeddings.weight": final_state["item_embeddings.weight"]})}
    users_then = {row["name"]: row for row in summarise_state({"user_embeddings.weight": p0_t})}
    pbar = p100.mean(axis=0)
    norm_pbar = float(np.linalg.norm(pbar))
    median_norm = float(users_now["user_embeddings.weight"]["row_norm_q50"])
    item_bias = final_state["item_bias.weight"].detach().cpu().numpy().astype(np.float64).ravel()
    ub0 = initial["user_bias.weight"].detach().cpu().numpy().astype(np.float64)
    ub100 = final_state["user_bias.weight"].detach().cpu().numpy().astype(np.float64)
    gb0 = initial["global_bias"].detach().cpu().numpy().astype(np.float64)
    gb100 = final_state["global_bias"].detach().cpu().numpy().astype(np.float64)
    table = {
        "mean_abs_ratio": float(np.abs(p100).mean() / np.abs(p0).mean()),
        "mean_abs_ratio_light": float(np.abs(p100[light]).mean() / np.abs(p0[light]).mean()) if light.any() else None,
        "users_heavy": int((~light).sum()),
        "ratio_to_xavier_p100": float(users_now["user_embeddings.weight"]["ratio_to_xavier"]),
        "ratio_to_xavier_p0": float(users_then["user_embeddings.weight"]["ratio_to_xavier"]),
        "row_norm_q50_p100": median_norm,
        "norm_pbar_p100": norm_pbar,
        "norm_pbar_over_row_norm_q50": norm_pbar / median_norm,
        "item_row_norm_q50_final": float(users_now["item_embeddings.weight"]["row_norm_q50"]),
        "item_bias_sd_final": float(np.std(item_bias, ddof=1)),
        "user_bias_max_abs_delta": float(np.max(np.abs(ub100 - ub0))),
        "global_bias_abs_delta": float(np.max(np.abs(gb100 - gb0))),
    }
    arrays = {"norm_p0": norm0, "norm_p100": norm100, "r": r, "cos": cos}
    return {"groups": group_stats, "table": table}, arrays


def _over_seeds(per_seed: Dict[int, Any]) -> Any:
    """TB of every number of a nested per-seed structure (same keys at every seed)."""
    first = per_seed[SEEDS[0]]
    if isinstance(first, dict):
        return {key: _over_seeds({seed: per_seed[seed][key] for seed in SEEDS}) for key in first}
    if isinstance(first, (int, float)) or first is None:
        return _mean3([per_seed[seed] for seed in SEEDS])
    return None


# ---------------------------------------------------------------------------
# Block B (README section 3)
# ---------------------------------------------------------------------------


def derangement(groups: Sequence[str]) -> np.ndarray:
    """S3 donors: within each group, every user receives the row of the next user of a seeded cycle.

    ``rng = np.random.default_rng(42)`` is created here; for sparse, medium, dense in this order,
    ``perm = rng.permutation(the group's users, ascending)`` and ``perm[k]`` receives the row of
    ``perm[(k + 1) % m]`` (one cycle, no fixed point).

    Parameters
    ----------
    groups : Sequence[str]
        Group of every user.

    Returns
    -------
    numpy.ndarray
        int64 ``donor[u]``.

    Raises
    ------
    ValueError
        If a group holds exactly one user (no derangement exists) or a user has no known group.
    """
    rng = np.random.default_rng(DERANGEMENT_SEED)
    labels = np.asarray(list(groups))
    donor = np.full(labels.size, -1, dtype=np.int64)
    for group in GROUPS:
        members = np.flatnonzero(labels == group)
        if members.size == 0:
            continue
        if members.size == 1:
            raise ValueError(f"group {group} has one user: no derangement exists")
        perm = rng.permutation(members)
        donor[perm] = perm[(np.arange(perm.size) + 1) % perm.size]
    if (donor < 0).any():
        raise ValueError("a user has no known group")
    return donor


def donor_sha256(donor: np.ndarray) -> str:
    """sha256 of the little-endian int64 bytes of the donor array (C order)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(donor, dtype="<i8")).tobytes()).hexdigest()


def mean_row_table(final_users: torch.Tensor) -> torch.Tensor:
    """S1: every row = the plain mean of all rows of the final user table, in float64, then float32."""
    rows = final_users.detach().cpu().numpy()
    mean = rows.astype(np.float64).mean(axis=0).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(np.broadcast_to(mean, rows.shape)))


def substituted_tables(entry: SeedInputs, final_round: int, donor: np.ndarray) -> Dict[str, torch.Tensor]:
    """The user tables of S1 (mean row), S2 (initial rows) and S3 (donor rows) of one seed, checked finite (T5).

    Built and checked before Block A is computed [m4]; their scores are checked when Block B scores them.

    Raises
    ------
    CheckFailed
        T5 if a table holds a non-finite value.
    """
    final = entry.states[final_round]
    tables = {"s1": mean_row_table(final["user_embeddings.weight"]),
              "s2": entry.initial["user_embeddings.weight"],
              "s3": final["user_embeddings.weight"][torch.as_tensor(donor, dtype=torch.long)].clone()}
    for variant, table in tables.items():
        if not bool(torch.isfinite(table).all()):
            raise CheckFailed("T5", f"seed {entry.seed}: the substituted user table of {variant.upper()} is not finite")
    return tables


def block_b_seed(entry: SeedInputs, bundle: BundleV2, final_round: int, tables: Dict[str, torch.Tensor],
                 own: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Block B of one seed: the ranks under S1 (both lists), S2 and S3 (test); OWN is reused from T3.

    One substituted state is built per variant from ``tables`` (``substituted_tables``) and every user is scored
    inside it (``client_scores`` rebuilds its model whenever a tensor object changes).
    """
    final = entry.states[final_round]
    users = list(range(bundle.split.num_users))
    ranks: Dict[str, np.ndarray] = {"own_valid": own["own_valid"], "own_test": own["own_test"]}
    for variant, targets in (("s1", ("valid", "test")), ("s2", ("test",)), ("s3", ("test",))):
        state = dict(final)
        state["user_embeddings.weight"] = tables[variant]
        for target in targets:
            ranks[f"{variant}_{target}"] = score_ranks(entry.method, state, bundle, target, users,
                                                       f"{variant.upper()} seed {entry.seed}")
    return ranks


def _metric(ranks: np.ndarray, metric: str) -> np.ndarray:
    if metric == "ndcg10":
        return np.asarray([ndcg_at_k(int(r)) for r in ranks], dtype=np.float64)
    if metric == "hr10":
        return np.asarray([hit_at_k(int(r)) for r in ranks], dtype=np.float64)
    return 1.0 / np.asarray(ranks, dtype=np.float64)


def block_b_statistics(ranks: Dict[int, Dict[str, np.ndarray]], groups: np.ndarray) -> Dict[str, Any]:
    """Means, the 16 comparisons X - OWN (``v2_final.paired_quantities``), the counts and the rank change.

    Parameters
    ----------
    ranks : Dict[int, Dict[str, numpy.ndarray]]
        Per seed, the ranks of the six scored lists (``SCORED`` keys).
    groups : numpy.ndarray

    Returns
    -------
    Dict[str, Any]
        ``means``, ``comparisons``, ``counts``, ``rank_change``.

    Raises
    ------
    CheckFailed
        ``counts`` if n_nonzero of ``paired_quantities`` is not up + down.
    """
    masks = {"all": np.ones(groups.size, dtype=bool)}
    masks.update({g: groups == g for g in GROUPS})
    scores = {seed: {key: {m: _metric(ranks[seed][key], m) for m in METRICS} for key, _, _ in SCORED}
              for seed in SEEDS}

    means: Dict[str, Any] = {}
    for key, _, _ in SCORED:
        means[key] = {}
        for scope, mask in masks.items():
            per_seed = {seed: float(scores[seed][key]["ndcg10"][mask].mean()) if mask.any() else None for seed in SEEDS}
            means[key][scope] = {**{f"seed{seed}": per_seed[seed] for seed in SEEDS},
                                 "mean_over_seeds": _mean3(list(per_seed.values()))}

    comparisons: Dict[str, Any] = {}
    counts: Dict[str, Any] = {}
    for name, variant, target in COMPARISONS:
        comparisons[name], counts[name] = {}, {}
        for scope, mask in masks.items():
            a = {m: np.stack([scores[seed][f"{variant}_{target}"][m][mask] for seed in SEEDS]) for m in METRICS}
            x = {m: np.stack([scores[seed][f"own_{target}"][m][mask] for seed in SEEDS]) for m in METRICS}
            quantities = v2_final.paired_quantities(a, x)
            d = v2_final._seed_mean(a["ndcg10"]) - v2_final._seed_mean(x["ndcg10"])
            up, tied, down = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
            n_nonzero = quantities.get("n_nonzero")
            if n_nonzero != up + down:                  # no count in the message: they are Block B numbers [m5]
                raise CheckFailed("counts", f"{name} {scope}: n_nonzero of paired_quantities is not up + down")
            comparisons[name][scope] = dict(quantities)
            counts[name][scope] = {"up": up, "tied": tied, "down": down, "n_nonzero": n_nonzero,
                                   "n_nonzero_equals_up_plus_down": True}

    rank_change: Dict[str, Any] = {}
    for scope, mask in masks.items():
        share = {seed: float(np.mean(ranks[seed]["s1_test"][mask] != ranks[seed]["own_test"][mask]))
                 if mask.any() else None for seed in SEEDS}
        median = {seed: float(np.median(np.abs(ranks[seed]["s1_test"][mask] - ranks[seed]["own_test"][mask])))
                  if mask.any() else None for seed in SEEDS}
        rank_change[scope] = {
            "share_changed": {**{f"seed{s}": share[s] for s in SEEDS}, "mean_over_seeds": _mean3(list(share.values()))},
            "median_abs_change": {**{f"seed{s}": median[s] for s in SEEDS},
                                  "mean_over_seeds": _mean3(list(median.values()))}}
    return {"means": means, "comparisons": comparisons, "counts": counts, "rank_change": rank_change}


# ---------------------------------------------------------------------------
# Reporting rule (section 5) and predictions (section 7)
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(float(value))


def reporting_case(low: Optional[float], high: Optional[float], d_seed: Sequence[Optional[float]]) -> str:
    """The case of README section 5 for S1 - OWN, test, all users.

    Parameters
    ----------
    low, high : Optional[float]
        The binding interval [L, U].
    d_seed : Sequence[Optional[float]]
        D_42, D_43, D_44.

    Returns
    -------
    str
        ``"i"`` (L > -0.01 and U < +0.01), ``"ii+"`` (U <= -0.01 and every D_S < 0: the deviation helps),
        ``"ii-"`` (L >= +0.01 and every D_S > 0: the deviation harms), else ``"iii"``. A missing or non-finite
        value gives ``"iii"``.
    """
    if not (_finite(low) and _finite(high) and len(d_seed) == len(SEEDS) and all(_finite(v) for v in d_seed)):
        return "iii"
    if low > -MARGIN and high < MARGIN:
        return "i"
    if high <= -MARGIN and all(v < 0 for v in d_seed):
        return "ii+"
    if low >= MARGIN and all(v > 0 for v in d_seed):
        return "ii-"
    return "iii"


def reporting(comparisons: Dict[str, Any], means: Dict[str, Any]) -> Dict[str, Any]:
    """The quantities of README section 5 (no sentence is generated)."""
    row = comparisons["S1_test"]["all"]
    low, high, d_bar = row.get("ci95_bind_low"), row.get("ci95_bind_high"), row.get("mean_diff_ndcg")
    d_seed = [row.get("d_seed42"), row.get("d_seed43"), row.get("d_seed44")]
    case = reporting_case(low, high, d_seed)
    outside: Optional[List[Dict[str, Any]]] = None
    if case == "i":
        outside = []
        for group in GROUPS:
            g = comparisons["S1_test"][group]
            if _finite(g.get("ci95_bind_low")) and g["ci95_bind_low"] >= MARGIN:
                outside.append({"group": group, "side": "above", "d_bar": g["mean_diff_ndcg"],
                                "low": g["ci95_bind_low"], "high": g["ci95_bind_high"]})
            elif _finite(g.get("ci95_bind_high")) and g["ci95_bind_high"] <= -MARGIN:
                outside.append({"group": group, "side": "below", "d_bar": g["mean_diff_ndcg"],
                                "low": g["ci95_bind_low"], "high": g["ci95_bind_high"]})
    finite = _finite(low) and _finite(high)
    return {
        "comparison": "S1 - OWN, test, all users", "case": case, "d_bar": d_bar, "low": low, "high": high,
        "d_seed": d_seed, "c": -d_bar if _finite(d_bar) else None,
        "c_interval": [-high, -low] if finite else None,
        "interval_includes_zero": bool(low <= 0.0 <= high) if finite else None,
        "own_test_all_mean_over_seeds": means["own_test"]["all"]["mean_over_seeds"],
        "group_outside_margin": outside,
    }


def _threshold(value: Optional[float], true_if: Callable[[float], bool], false_if: Callable[[float], bool]) -> str:
    if not _finite(value):
        return "indistinguishable"
    return "true" if true_if(value) else "false" if false_if(value) else "indistinguishable"


def _central_side(value: Optional[float], centre: float) -> Optional[str]:
    if not _finite(value):
        return None
    return "below" if value < centre else "above" if value > centre else "on"


def _a2_region(value: Optional[float]) -> Optional[str]:
    if not _finite(value):
        return None
    return "below" if value <= 0.1 else "above" if value >= 0.6 else "inside"


def predictions(block_a: Dict[str, Any], comparisons: Dict[str, Any], case: str) -> Dict[str, Any]:
    """Outcomes of A1-A5 and B1-B3 of README section 7 (decided on TB, the mean over seeds).

    Codes: ``true`` (Đúng), ``false`` (Sai), ``indistinguishable`` (Không phân biệt).
    """
    per_seed, tb = block_a["per_seed"], block_a["mean_over_seeds"]
    out: Dict[str, Any] = {}

    def a_row(name: str, path: Tuple[str, ...], rule: str, true_if: Callable[[float], bool],
              false_if: Callable[[float], bool], side: Callable[[Optional[float]], Optional[str]]) -> None:
        def get(tree: Dict[str, Any]) -> Optional[float]:
            for key in path:
                tree = tree[key]
            return tree  # type: ignore[return-value]

        values = {f"seed{s}": get(per_seed[str(s)]) for s in SEEDS}
        sides = [side(v) for v in values.values()]
        same = all(s is not None and s != "on" for s in sides) and len(set(sides)) == 1
        value = get(tb)
        out[name] = {"quantity": value, "per_seed": values, "rule": rule,
                     "sides": sides, "same_side_of_central_threshold": same,
                     "verdict": _threshold(value, true_if, false_if)}

    a_row("A1", ("groups", "sparse", "r_median"), "median r_u, sparse < 0.2 (true < 0.18; false > 0.22)",
          lambda v: v < 0.18, lambda v: v > 0.22, lambda v: _central_side(v, 0.2))
    a_row("A2", ("groups", "medium", "r_median"), "median r_u, medium in (0.1, 0.6) (true in [0.12, 0.58]; "
          "false < 0.08 or > 0.62)", lambda v: 0.12 <= v <= 0.58, lambda v: v < 0.08 or v > 0.62, _a2_region)
    a_row("A3", ("groups", "dense", "r_median"), "median r_u, dense > 0.5 (true > 0.52; false < 0.48)",
          lambda v: v > 0.52, lambda v: v < 0.48, lambda v: _central_side(v, 0.5))
    a_row("A4", ("table", "mean_abs_ratio"), "mean|P^100| / mean|P^0| > 1.15 (true > 1.2; false < 1.1)",
          lambda v: v > 1.2, lambda v: v < 1.1, lambda v: _central_side(v, 1.15))

    deltas = {f"seed{s}": {"user_bias_max_abs_delta": per_seed[str(s)]["table"]["user_bias_max_abs_delta"],
                           "global_bias_abs_delta": per_seed[str(s)]["table"]["global_bias_abs_delta"]} for s in SEEDS}
    numbers = [v for d in deltas.values() for v in d.values()]
    a5 = "indistinguishable" if not all(_finite(v) for v in numbers) else \
        "true" if all(v == 0.0 for v in numbers) else "false"
    out["A5"] = {"quantities": deltas, "rule": "both exactly 0 at the three seeds (true); non-zero at a seed (false)",
                 "verdict": a5}

    out["B1"] = {"case": case, "rule": "true (i); false (ii+) or (ii-); indistinguishable (iii)",
                 "verdict": {"i": "true", "ii+": "false", "ii-": "false"}.get(case, "indistinguishable")}
    b2 = comparisons["S3_test"]["dense"]
    b2_d = [b2.get("d_seed42"), b2.get("d_seed43"), b2.get("d_seed44")]
    if all(_finite(v) for v in [b2.get("mean_diff_ndcg"), b2.get("ci95_bind_low"), b2.get("ci95_bind_high")] + b2_d):
        if b2["mean_diff_ndcg"] < -B2_MARGIN and b2["ci95_bind_high"] < 0 and all(v < 0 for v in b2_d):
            b2_verdict = "true"
        elif b2["ci95_bind_low"] >= -B2_MARGIN:
            b2_verdict = "false"
        else:
            b2_verdict = "indistinguishable"
    else:
        b2_verdict = "indistinguishable"
    out["B2"] = {"quantity": b2.get("mean_diff_ndcg"), "low": b2.get("ci95_bind_low"), "high": b2.get("ci95_bind_high"),
                 "d_seed": b2_d, "rule": "S3 - OWN, test, dense: true d-bar < -0.001, U < 0 and every D_S < 0; "
                                         "false L >= -0.001", "verdict": b2_verdict}
    b3 = comparisons["S2_test"]["all"]
    b3_low, b3_high = b3.get("ci95_bind_low"), b3.get("ci95_bind_high")
    if _finite(b3_low) and _finite(b3_high):
        b3_verdict = "true" if (b3_low > -MARGIN and b3_high < MARGIN) else \
            "false" if (b3_high <= -MARGIN or b3_low >= MARGIN) else "indistinguishable"
    else:
        b3_verdict = "indistinguishable"
    out["B3"] = {"quantity": b3.get("mean_diff_ndcg"), "low": b3_low, "high": b3_high,
                 "rule": "S2 - OWN, test, all: true L > -0.01 and U < 0.01; false U <= -0.01 or L >= 0.01",
                 "verdict": b3_verdict}
    return out


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def per_user_frame(groups: np.ndarray, n_train: np.ndarray, participations: Dict[int, np.ndarray],
                   arrays: Dict[int, Dict[str, np.ndarray]], ranks: Dict[int, Dict[str, np.ndarray]],
                   donor: np.ndarray) -> pd.DataFrame:
    """``PER_USER.csv.gz``: one row per (seed, user), columns ``PER_USER_COLUMNS``."""
    parts: List[pd.DataFrame] = []
    n = groups.size
    for seed in SEEDS:
        parts.append(pd.DataFrame({
            "seed": np.full(n, seed, dtype=np.int64), "user_idx": np.arange(n, dtype=np.int64),
            "user_group": groups.astype(str), "n_train": n_train.astype(np.int64),
            "participations": participations[seed].astype(np.int64),
            "norm_p0": arrays[seed]["norm_p0"], "norm_p100": arrays[seed]["norm_p100"],
            "r": arrays[seed]["r"], "cos": arrays[seed]["cos"],
            "own_valid_rank": ranks[seed]["own_valid"], "own_test_rank": ranks[seed]["own_test"],
            "s1_valid_rank": ranks[seed]["s1_valid"], "s1_test_rank": ranks[seed]["s1_test"],
            "s2_test_rank": ranks[seed]["s2_test"], "s3_test_rank": ranks[seed]["s3_test"],
            "s3_donor": donor.astype(np.int64)}))
    return pd.concat(parts, ignore_index=True)[list(PER_USER_COLUMNS)]


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    text = json.dumps(v2_final._clean(payload), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def _write_temp(out: Path, name: str, data: bytes) -> Path:
    """Write ``data`` to a new temporary file next to ``out / name`` and return its path."""
    fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=str(out))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return Path(tmp)


def _publish(tmp: Path, final: Path) -> None:
    """Give the temporary file its final name without ever replacing an existing file."""
    try:
        os.link(str(tmp), str(final))                   # fails when ``final`` exists
    except FileExistsError:
        raise Refused("outputs", f"{final} appeared while writing: a registered output is never overwritten") from None
    except OSError:                                     # a file system without hard links
        if final.exists():
            raise Refused("outputs", f"{final} appeared while writing: never overwritten") from None
        os.rename(str(tmp), str(final))
        return
    try:
        os.unlink(str(tmp))
    except OSError:
        pass


def write_outputs(out: Path, payload: Dict[str, Any], frame: pd.DataFrame) -> List[Path]:
    """Write ``PER_USER.csv.gz`` (gzip mtime 0) and ``ANALYSIS.json`` (sorted keys); never overwrite.

    Both files are first written to temporary names in ``out`` and only then published under their names; on
    any exception the temporaries and a file already published by this call are removed, so the folder holds
    both files or neither [m9].

    Raises
    ------
    Refused
        If either file already exists.
    """
    out = Path(out)
    existing = [name for name in OUTPUT_FILES if (out / name).exists()]
    if existing:
        raise Refused("outputs", f"{', '.join(existing)} already in {out}: a registered output is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    csv_bytes = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    blobs = {"PER_USER.csv.gz": gzip.compress(csv_bytes, mtime=0), "ANALYSIS.json": _json_bytes(payload)}
    order = OUTPUT_FILES[::-1]                          # the per-user table first, ANALYSIS.json last
    temps: Dict[str, Path] = {}
    published: List[Path] = []
    try:
        for name in order:
            temps[name] = _write_temp(out, name, blobs[name])
        for name in order:
            _publish(temps[name], out / name)
            published.append(out / name)
    except BaseException:
        for path in list(temps.values()) + published:
            if path.exists():
                path.unlink()
        raise
    return [out / name for name in OUTPUT_FILES]


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------


def _participations(selected: Sequence[Sequence[int]], n: int) -> np.ndarray:
    counts = np.zeros(n, dtype=np.int64)
    for users in selected:
        counts[np.asarray(list(users), dtype=np.int64)] += 1
    return counts


def _load_bundle(path: Optional[Path]) -> BundleV2:
    try:
        return load_bundle_v2(path, expected_contract=None)
    except RuntimeError as error:
        raise Refused("inputs", f"the bundle does not load: {error}") from None


def bundle_dir(cfg: AnalyseConfig) -> Path:
    """The bundle directory that is loaded: ``cfg.bundle`` or ``data/derived_v2`` (recorded in ``inputs``)."""
    return Path(cfg.bundle if cfg.bundle is not None else derived_v2_dir()).resolve()


def check_bundle_override(cfg: AnalyseConfig) -> None:
    """Refuse ``FEDREC_FOUNDATION_V2_DATA_DIR`` with the registered settings: it would redirect the bundle [m10].

    Raises
    ------
    Refused
        If the variable is set (non-empty) and the settings are the registered ones.
    """
    if cfg.registered() and os.environ.get(BUNDLE_ENV, ""):
        raise Refused("precondition", f"{BUNDLE_ENV} is set ({os.environ[BUNDLE_ENV]}): it redirects the bundle away "
                                      "from data/derived_v2; unset it for the registered run")


def run_checks(cfg: AnalyseConfig, say: Callable[[str], None] = _say) -> Tuple[
        Dict[str, Any], Dict[int, SeedInputs], BundleV2, Dict[str, Any], Dict[int, Dict[str, np.ndarray]]]:
    """Preconditions, then T4, T1, T2, T5, T3 (README section 6). Computes no Block A / Block B quantity.

    Returns
    -------
    Tuple
        The preconditions found, the per-seed inputs (states loaded), the bundle, the trust-check records
        (with ``order``) and the OWN ranks per seed.

    Raises
    ------
    Refused
        A precondition is not met (before any state is read).
    CheckFailed
        A trust check failed.
    """
    torch.set_num_threads(int(cfg.threads))
    check_bundle_override(cfg)
    found = check_preconditions(cfg.preconditions)
    found["bundle_env_override"] = os.environ.get(BUNDLE_ENV) or None
    inputs = locate_inputs(cfg)
    found["committed_inputs"] = check_committed_inputs(inputs) if cfg.preconditions.committed_inputs else None
    say("preconditions: PASS")
    for entry in inputs.values():
        entry.run_json = _load_json(entry.item_dir / "RUN.json")
        entry.crosscheck = _load_json(entry.item_dir / "CROSSCHECK.json")
        entry.results = _load_json(entry.flower_dir / "results.json")
        entry.per_user = pd.read_csv(entry.flower_dir / "per_user.csv")
    bundle = _load_bundle(cfg.bundle)

    checks: Dict[str, Any] = {"order": list(CHECK_ORDER)}
    final_round = cfg.registration.final_round
    steps: Tuple[Tuple[str, str, Callable[[], Any]], ...] = (
        ("T4", "bundle contract, client selection", lambda: check_t4(inputs, bundle, cfg.registration)),
        ("T1", "identity by hash, manifest, RUN.json, CROSSCHECK.json", lambda: check_t1(cfg, inputs)),
        ("T2", "rows of users not in round 1 = rebuilt initial rows", lambda: check_t2(inputs, bundle)),
        ("T5", "finite tensors", lambda: check_t5(inputs, final_round)),
        ("T3", "OWN reproduces valid_rank and test_rank of per_user.csv",
         lambda: check_t3(inputs, bundle, final_round, cfg.limit_users)),
    )
    own: Dict[int, Dict[str, np.ndarray]] = {}
    for name, what, step in steps:
        tick = time.time()
        try:
            outcome = step()
        except CheckFailed as error:          # a non-finite OWN score during T3 is a T5 failure
            say(f"{name} ({what}): FAIL" + ("" if error.check == name else f" ({error.check})"))
            raise
        if name == "T3":
            outcome, own = outcome
        outcome["seconds"] = round(time.time() - tick, 2)
        checks[name] = outcome
        scope = "" if name != "T3" else (", every user" if cfg.limit_users is None
                                         else f", the first {outcome['users_scored']} users")
        say(f"{name} ({what}{scope}): PASS ({outcome['seconds']:.1f} s)")
    return found, inputs, bundle, checks, own


def _probe(cfg: AnalyseConfig, say: Callable[[str], None]) -> Dict[str, Any]:
    started = time.time()
    found, _, bundle, checks, _ = run_checks(cfg, say)
    total = time.time() - started
    n = bundle.split.num_users
    scored = int(checks["T3"]["users_scored"])
    own_seconds = float(checks["T3"]["seconds"])
    full_own = own_seconds * n / max(1, scored)
    say(f"probe timing: OWN {own_seconds:.1f} s for {scored} users x 2 lists x {len(SEEDS)} seeds; estimated OWN on "
        f"every user {full_own:.0f} s; Block B about 3 x that = {3 * full_own:.0f} s; probe total {total:.1f} s")
    say("probe: PASS (nothing written)")
    return {"probe": True, "trust_checks": checks, "preconditions": found, "seconds": round(total, 2),
            "estimated_full_own_seconds": round(full_own, 1)}


def analyse(cfg: AnalyseConfig, say: Callable[[str], None] = _say) -> Dict[str, Any]:
    """Run the registered diagnostic (or the probe) and write its two files.

    Parameters
    ----------
    cfg : AnalyseConfig
    say : Callable[[str], None]
        Status lines (PASS / FAIL, timings; never a Block A or Block B quantity).

    Returns
    -------
    Dict[str, Any]
        The content of ``ANALYSIS.json`` (the probe: its check records and timing).

    Raises
    ------
    Refused
        A precondition is not met, an input is missing or an output exists (nothing read beyond that).
    CheckFailed
        A trust check failed; nothing is written.
    """
    if cfg.no_write:
        return _probe(cfg, say)
    started = time.time()
    found, inputs, bundle, checks, own = run_checks(cfg, say)
    seconds: Dict[str, float] = {"checks": round(time.time() - started, 1)}

    split = bundle.split
    n = split.num_users
    groups = np.asarray(split.user_group).astype(str)
    n_train = np.diff(np.asarray(split.train_indptr)).astype(np.int64)
    final_round = cfg.registration.final_round
    participations = {seed: _participations(inputs[seed].results["selected_clients_per_round"], n) for seed in SEEDS}

    # The substituted tables of Block B are built and checked finite before Block A is computed [m4].
    tick = time.time()
    donor = derangement(groups)
    fixed_points = int((donor == np.arange(n)).sum())
    cross_group = int((groups[donor] != groups).sum())
    if fixed_points or cross_group:
        raise CheckFailed("derangement", f"the S3 derangement has {fixed_points} fixed points and {cross_group} "
                                         "cross-group donors (both must be 0)")
    tables = {seed: substituted_tables(inputs[seed], final_round, donor) for seed in SEEDS}
    seconds["substituted_tables"] = round(time.time() - tick, 1)
    say("substituted tables S1, S2, S3: finite")

    tick = time.time()
    per_seed_a: Dict[int, Dict[str, Any]] = {}
    arrays: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        per_seed_a[seed], arrays[seed] = block_a_seed(inputs[seed].initial, inputs[seed].states[final_round],
                                                      groups, n_train, participations[seed])
    block_a = {"per_seed": {str(seed): per_seed_a[seed] for seed in SEEDS},
               "mean_over_seeds": _over_seeds(per_seed_a),
               "population": {"users": n, **{g: int((groups == g).sum()) for g in GROUPS},
                              "users_heavy": int((n_train > HEAVY_ITEMS).sum()), "heavy_items": HEAVY_ITEMS}}
    seconds["block_a"] = round(time.time() - tick, 1)
    say("Block A: computed")

    tick = time.time()
    ranks = {seed: block_b_seed(inputs[seed], bundle, final_round, tables[seed], own[seed]) for seed in SEEDS}
    seconds["block_b_scoring"] = round(time.time() - tick, 1)
    say(f"Block B: scored ({seconds['block_b_scoring']:.1f} s)")

    tick = time.time()
    block_b = block_b_statistics(ranks, groups)
    seconds["statistics"] = round(time.time() - tick, 1)
    say("statistics: computed")
    report = reporting(block_b["comparisons"], block_b["means"])
    outcomes = predictions(block_a, block_b["comparisons"], report["case"])
    seconds["total"] = round(time.time() - started, 1)

    import scipy

    head = _git(REPO, "rev-parse", "HEAD")
    payload: Dict[str, Any] = {
        "tool": TOOL_REL,
        "tool_commit": head.stdout.strip() if head.returncode == 0 else None,
        "tool_sha256": _sha256_file(Path(__file__).resolve()),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": list(cfg.argv),
        "route": {"route": cfg.route,
                  "reexecuted": {str(seed): {_round_key(r): inputs[seed].sources[r] for r in (1, final_round)}
                                 for seed in SEEDS if seed in cfg.states_dirs} or None},
        "preconditions": found,
        "environment": {
            "hostname": socket.gethostname(), "python_version": platform.python_version(),
            "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
            "pandas_version": str(pd.__version__), "scipy_version": str(scipy.__version__),
            "torch_threads": int(torch.get_num_threads()),
            "code_sha256": {rel: _sha256_file(REPO / rel) for rel in
                            ("scripts/thesis/v2_final.py", "scripts/thesis/gate_stats.py",
                             "scripts/thesis/inspect_global_state.py")},
            "gate_stats_file": str(Path(gate_stats.__file__).resolve().relative_to(REPO)),
        },
        "inputs": {**{str(seed): checks["T1"][str(seed)] for seed in SEEDS},
                   "bundle_contract": str(bundle.index.get("contract_sha256")),
                   "bundle_dir": str(bundle_dir(cfg)),                                              # [m10]
                   "runs_dir": str(cfg.runs_dir), "states_root": str(cfg.states_root),
                   "final_round": final_round},
        "trust_checks": checks,
        "derangement": {"seed": DERANGEMENT_SEED, "construction": (
            "rng = np.random.default_rng(42) created inside the function; for sparse, medium, dense in this order: "
            "perm = rng.permutation(users of the group, ascending); perm[k] receives the row of perm[(k + 1) % m]; "
            "the same donors for the three seeds; donor_sha256 = sha256 of the little-endian int64 bytes of donor"),
            "donor_sha256": donor_sha256(donor), "fixed_points": fixed_points, "cross_group": cross_group},
        "block_a": block_a,
        "block_b": block_b,
        "reporting": report,
        "predictions": outcomes,
        "wall_clock_seconds": seconds,
    }
    frame = per_user_frame(groups, n_train, participations, arrays, ranks, donor)
    assert cfg.out is not None
    written = write_outputs(cfg.out, payload, frame)
    say(f"written: {', '.join(p.name for p in written)} in {cfg.out} (no number printed; read ANALYSIS.json)")
    return payload


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def _states_dirs(pairs: Sequence[str]) -> Dict[int, Path]:
    dirs: Dict[int, Path] = {}
    for pair in pairs:
        seed, sep, path = pair.partition("=")
        if not sep or not seed.strip().isdigit() or not path.strip():
            raise ValueError(f"--states-dir expects SEED=DIR, got {pair!r}")
        if int(seed) in dirs:
            raise ValueError(f"--states-dir names seed {seed} twice")
        dirs[int(seed)] = Path(path.strip())
    return dirs


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line ``analyse``; exit 0 done, 2 refused to run, 3 a trust check failed (nothing written)."""
    parser = argparse.ArgumentParser(prog="v2_baseline_user_rows.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("analyse", help="trust checks, Block A, Block B, ANALYSIS.json and PER_USER.csv.gz")
    run.add_argument("--route", choices=ROUTES, default="archive",
                     help="archive (the registered route) or reexecution (a missing or corrupted archived file only)")
    run.add_argument("--runs-dir", type=Path, required=True,
                     help="results/federated_v2/final_runs/runs/baseline (holds seed42/ seed43/ seed44/)")
    run.add_argument("--states-root", type=Path, required=True,
                     help="archive folder of the three items (holds seed<S>/MANIFEST.sha256)")
    run.add_argument("--states-dir", action="append", default=[], metavar="SEED=DIR",
                     help="reexecution only: the lean re-run directory of a seed (repeatable)")
    run.add_argument("--threads", type=int, default=1, help="torch threads (registered: 1)")
    run.add_argument("--limit-users", type=int, default=None, help="the probe: OWN on the first N users only")
    run.add_argument("--no-write", action="store_true", help="the probe: write nothing")
    run.add_argument("--out", type=Path, default=None, help="output folder (results/federated_v2/baseline_user_rows)")
    args = parser.parse_args(argv)
    recorded_argv = list(sys.argv) if argv is None else ["scripts/thesis/v2_baseline_user_rows.py"] + list(argv)
    try:
        cfg = AnalyseConfig(runs_dir=args.runs_dir, states_root=args.states_root, out=args.out, route=args.route,
                            states_dirs=_states_dirs(args.states_dir), threads=args.threads,
                            limit_users=args.limit_users, no_write=args.no_write, argv=recorded_argv)
    except (ValueError, Refused) as error:
        print(f"[user-rows] REFUSED {error}", file=sys.stderr, flush=True)
        return 2
    try:
        analyse(cfg)
    except Refused as error:
        print(f"[user-rows] REFUSED {error}", file=sys.stderr, flush=True)
        return 2
    except CheckFailed as error:
        print(f"[user-rows] FAIL {error}; nothing written", file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
