"""Queue runner of the registered final runs of protocol v2: fifteen items, one at a time, on the workstation.

    bash .bug-investigation/run_v2_final_runs.sh                # started by scripts/remote/start_run.sh
    python scripts/thesis/v2_final_queue.py run [--archive-root DIR]   # what the wrapper calls

Implements ``results/federated_v2/final_runs/README.md`` v1.1: section 3 (one item = a Flower run and a lean run of
the same configuration and seed; the classification (a)-(f); at most three attempts per path; the lean substitution
after three infrastructure aborts at any seed; the timeout T and the killing of the whole process group), sections
7.7 and 7.11 (stops; no test number on the terminal or in a commit before the fifteen items are classified), the
wrapper's part of section 8 (K0, K3, K4, K11, K12, K13), section 11 (what is committed when), section 12 (disk) and
section 14.3-14.7 (the four equivalence gates, the steps of the wrapper, restart).

Step 0 (every start): ``PLAN.json`` and the README exist and ``PLAN.json`` is committed; ``REG_RUN`` = the last commit
that changed a bound path; refused if a bound path is missing from HEAD, differs from ``REG_RUN`` or has uncommitted
changes; K3 (``CODE_PATHS`` at ``REG_RUN`` = the tuning commit), K0 (the commit that added the tuning table is not an
ancestor of ``REG``; ``REG`` is an ancestor of ``REG_RUN``); every item already run was run with code that does not
differ from ``REG_RUN`` at the bound paths (K11); an item stopped at (d)/(e)/(f) is redone only after the README
changed in a later commit (its section 15); no process of an earlier attempt is alive (K13); the four gates of
section 14.3 pass on this machine with this code, run again if not (K4). Then ``QUEUE.json``, committed with the
gate files. The wrapper holds the ``flock`` and checked the environment before this runs.

Per item: free disk of the private-state file system (K13: 10 GB for Adaptive, 3 GB otherwise); the lean run in the
background and the Flower run, each in a process group of its own under the timeout of ``PLAN.json``, their output
in ``flower.log`` / ``lean.log`` of the item; a Flower run succeeded only if its ``results.json`` has status ``ok``;
the classification, the re-runs and ``RUN.json`` (format read by ``v2_final.py analyse``); ``v2_final.crosscheck`` ->
``CROSSCHECK.json``; a commit of ``RUN.json`` and ``CROSSCHECK.json`` only; the archive of the private and global
states to the HDD (P6), then ``RUN.json`` again. After the fifteenth item: every ``results.json`` / ``per_user.csv``
(+ sidecar) of both paths and ``runs/RUNS_SHA256.txt`` in one commit. The terminal shows the item, the attempt, the
status and the classification only.

Exit codes: 0 done (or stopped by ``--max-items``); 1 the queue stopped at an item (``[CHECK]``); 2 the runner
crashed (traceback in ``runs/queue_crash.log`` only); 3 refused at step 0, nothing run; 130 interrupted (start the
wrapper again to continue).

Readings of README v1.1 where it is ambiguous, silent or not buildable as written (README line numbers; each was
reported to the coordinator). 13-18 are rules of the review of 2026-12-15, to be registered in README section 15.

1. Bound paths (l.225): the README list plus this runner (the wrapper's logic) and ``scripts/thesis/v2_tuning.py`` /
   ``scripts/thesis/__init__.py`` (imported by ``v2_final.py``). REG_RUN (l.609, l.858) is the last commit that changed
   any of them, so its definition is wider than the README's list.
2. Step 0 (l.858-859): "chưa commit" = a bound path missing from HEAD or with uncommitted changes; the
   ``git diff REG_RUN HEAD`` check is kept although REG_RUN's definition makes it empty.
3. Gates (l.847-848, l.862): only committed gates valid for this machine and code are reused (every K4 condition of
   l.617, the registered settings, ``save_states`` of each side, validation only, a clean tree). Any other existing
   gate directory is moved to ``GATE_WORKSTATION/superseded/<name>.<n>`` and run again; nothing is deleted. A refused
   step 0 commits nothing, so a failed gate is committed only later, under ``superseded/``.
4. A stopped item (l.865-866) is redone only after a commit of the README that follows the commit of its stopped
   RUN.json; it is first moved to ``superseded/runs/<c>/seed<S>.<n>`` in a commit of its own (K15: CROSSCHECK.json is
   never modified in place). A stop whose commit was cut off is committed by the queue itself.
5. K11 (l.476-479, l.624): an item other than a stopped one that was run with code differing from REG_RUN at the bound
   paths refuses the start: a fix outside CODE_PATHS re-runs all fifteen items under a new version.
6. K0 (l.613) with ``PLAN.json``'s ``readme_rules_sha256``: README sections 5-9 at HEAD and at REG_RUN must hash to it
   before item 1 (refused otherwise); after item 1 a change is recorded as a deviation and the queue goes on
   (l.583, l.597-603).
7. Classes (l.290-299): Flower never tried -> run it; (f) with three Flower attempts -> lean only; an unknown status
   -> (d); a crashed crosscheck is not an identity -> (d); (e)/(f) after three lean attempts keep their letter with
   ``stopped``; ``classification`` is null until final or stopped, the interim letters are in ``outcomes``.
8. Attempts (l.296, l.299, l.898): every attempt that ends without ``results.json`` counts towards the three, also one
   interrupted by the operator (Ctrl-C, kill, a closed tmux) or by a reboot; it is recorded as ``interrupted``.
9. The process group (l.266): SIGTERM, SIGKILL after a grace period, then SIGKILL to every process that still carries
   the attempt's environment marker (one that left the group); a survivor stops the queue (K13). The lean run has its
   own group and the same T; the timeout is implemented here, not with ``timeout``.
10. RUN.json (l.687): keys beyond the README's list (none contains ``test``); "aborted" (l.898) is
    ``results_status: null``. It is committed after every attempt (K17 allows RUN.json commits).
11. Archive (l.877-880): every original is replaced by a link, file by file, only after the whole sha256 manifest was
    verified by reading the copies back; one ``MANIFEST.sha256`` per item; the archive root is never created. A
    missing root, a wrong copy, an I/O error or too little free space keep the states, print ``[CHECK]`` and the
    queue goes on (P6, l.808, does not say stop). The private states of aborted attempts are archived only after the
    item is classified; those of a stopped item stay on the NVMe.
12. Step 10 (l.882-884, l.693): the tables of every Flower run directory, of ``lean/``, of ``lean.aborted.*`` and of
    ``superseded/runs/`` in the one commit; ``RUNS_SHA256.txt`` covers ``runs/`` only, in ``sha256sum -c`` format.
    Smaller: a failed push is reported, not fatal (l.876); GB = 1e9 bytes, checked before an item and before every
    attempt (l.868); PYTHONPATH as in section 3 and the wrapper's interpreter for ``python`` (l.258-273).
13. Same saved round (review 1d): three aborted Flower attempts that all created their run directory and saved the
    same highest ``global_state_round_NNN.pt``, with the lean run ``ok``, are deterministic -> (d), not a lean
    substitution (l.296 "hạ tầng" read as infrastructure only).
14. Before every Flower attempt (review 1a/1b): the W&B key (if the run logs to W&B), ``RAY_ADDRESS`` unset and no Ray
    cluster file (live or stale: ``ray.init()`` would join it); a failure stops the queue without counting an
    attempt. A fixed wait of ``RETRY_WAIT_SECONDS`` (30 min) precedes Flower attempts 2 and 3.
15. At every attempt (review 3, K10/K11): no bound path committed or edited since step 0; after it, the run's
    provenance keys are copied from ``results.json`` and another host, a dirty tree or other code stop the queue.
16. K13 (review 7, l.626): an (a) item whose private-state count is not the number of users stops the queue after
    its commit.
17. K10 (review 9, l.623): a start is refused when an item already run has another host or other library versions.
18. K2 (review 11, l.615): every item's Flower run configuration and lean command must be those ``v2_final.py`` builds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
for _entry in (REPO / "scripts" / "foundation", REPO / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from thesis import v2_final  # noqa: E402

# ---------------------------------------------------------------------------
# Registered constants (README sections 2.5, 3, 8, 11, 12, 14). Not command-line knobs.
# ---------------------------------------------------------------------------

F = v2_final.FINAL_ROOT
PLAN_REL = f"{F}/PLAN.json"
README_REL = v2_final.README_REL
QUEUE_REL = f"{F}/QUEUE.json"
RUNS_REL = f"{F}/runs"
GATES_REL = f"{F}/GATE_WORKSTATION"
SUPERSEDED_REL = f"{F}/superseded"
RUNS_SHA256_REL = f"{RUNS_REL}/RUNS_SHA256.txt"
WRAPPER_REL = ".bug-investigation/run_v2_final_runs.sh"
QUEUE_TOOL_REL = "scripts/thesis/v2_final_queue.py"
SELECTED_REL = "results/federated_v2/tuning_seed7/runs/SELECTED.json"
CODE_PATHS: Tuple[str, ...] = (
    "scripts/foundation/fedrec_foundation", "federated-baseline-cf/federated_baseline_cf",
    "federated-personalized-cf/federated_personalized_cf", "federated-pfedrec/federated_pfedrec",
    "federated-adaptive-personalized-cf/federated_adaptive_personalized_cf", "data/derived_v2")
# README 2.5 BOUND_PATHS, plus this runner (the wrapper's logic lives here) and the two files v2_final.py imports.
BOUND_PATHS: Tuple[str, ...] = CODE_PATHS + (
    "federated-v2", v2_final.TOOL_REL, "scripts/thesis/v2_equivalence_gate.py", v2_final.GATE_STATS_REL,
    WRAPPER_REL, QUEUE_TOOL_REL, PLAN_REL, "scripts/thesis/v2_tuning.py", "scripts/thesis/__init__.py")
TUNING_COMMIT = v2_final.TUNING_REGISTERED_COMMIT
ARCHIVE_ROOT_DEFAULT = Path("/mnt/nfs-data/vinh_dataset/movie-rec")      # as scripts/remote/finish_run.sh
ARCHIVE_SUBDIR = "federated_v2/final_runs"
STATE_PATTERNS: Tuple[str, ...] = ("global_state_round_*.pt", "server_state_round_*.npz")
MIN_FREE_GB_ADAPTIVE = 10.0                # K13
MIN_FREE_GB_OTHER = 3.0
MAX_ATTEMPTS = v2_final.MAX_ATTEMPTS       # README section 3
MIN_REPEATS = v2_final.MIN_REPEATS         # K4 / K12
KNOWN_STATUSES: Tuple[str, ...] = ("ok", "invalid_nonfinite")
STOP_LETTERS: Tuple[str, ...] = ("d", "e", "f")
QUEUE_MARKER = "V2FINAL_QUEUE"             # in the environment of every process this queue starts
ATTEMPT_MARKER = "V2FINAL_ATTEMPT"         # one value per attempt
GATE_TIMEOUT_SECONDS = 4 * 3600
RETRY_WAIT_SECONDS = 1800                  # before Flower attempts 2 and 3: a transient failure gets time to clear
RUN_ENVIRONMENT_KEYS: Tuple[str, ...] = (  # copied from a run's results.json into its attempt (no score among them)
    "git_commit", "git_dirty", "hostname", "source_sha256", "torch_threads", "torch_version", "numpy_version",
    "python_version", "flwr_version", "ray_version")
GATE_FILES: Tuple[str, ...] = ("GATE.json", "results.json")
GATE_METHODS: Tuple[str, ...] = ("baseline", "personalized", "pfedrec", "adaptive")
FINAL_MESSAGE = "chore(results): protocol v2 final runs — per-user tables (all fifteen items classified)"


@dataclass(frozen=True)
class GateSpec:
    """One equivalence gate of README section 14.3: its directory name, its arguments and what GATE.json must show."""

    name: str
    args: Tuple[str, ...]
    methods: Tuple[str, ...]
    item_aggregation: str = "mean"
    sets: Tuple[str, ...] = ()
    flower_config: Tuple[str, ...] = ()
    flower_save_states: str = "none"          # the lean side never saves states


FINAL_KEYS = ('save-states="all" wandb-enabled=true wandb-project="federated-cf-protocol-v2" '
              'wandb-entity="vinh-federated-learning"')
GATE_SPECS: Tuple[GateSpec, ...] = (
    GateSpec("default", (), GATE_METHODS),
    GateSpec("adaptive_sum", ("--methods", "adaptive", "--set", "fusion_init=sum"), ("adaptive",),
             sets=("fusion_init=sum",)),
    GateSpec("rowwise", ("--item-aggregation", "rowwise", "--set", "local_epochs=2", "--set", "lr=0.05"), GATE_METHODS,
             item_aggregation="rowwise", sets=("local_epochs=2", "lr=0.05")),
    GateSpec("final_keys", ("--flower-config", FINAL_KEYS), GATE_METHODS, flower_config=(FINAL_KEYS,),
             flower_save_states="all"),
)
GATE_DEFAULTS: Dict[str, Any] = {"seed": 38, "rounds": 3, "fraction_train": 0.02, "min_repeats": MIN_REPEATS}


class Refusal(RuntimeError):
    """A check of step 0 failed: nothing is run (exit code 3). Never holds a test-item number."""

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check = check


class QueueStop(RuntimeError):
    """The queue stops at an item (``[CHECK]``, exit code 1). Never holds a test-item number."""

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check = check


class Interrupted(KeyboardInterrupt):
    """SIGTERM / SIGHUP reached the runner: every process of the running attempts is killed, then it stops."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


@dataclass
class QueueConfig:
    """Inputs of ``run``.

    Attributes
    ----------
    repo : Path
        The git checkout holding ``PLAN.json``; results are written and committed here.
    code_root : Path
        Where ``federated-v2`` and ``scripts/foundation`` are run from (the same checkout in a registered run).
    archive_root : Optional[Path]
        HDD archive root (must exist; never created); None keeps the states where they are.
    private_root : Path
        Root of ``FEDREC_V2_PRIVATE_DIR`` per item (``<private_root>/<configuration>/seed<S>``), on the NVMe.
    python, flwr : str
        Interpreter of the lean runs and of the gates; the ``flwr`` command.
    push : bool
        Push after every commit (the registered flow); a failed push is reported, not fatal.
    tuning_commit : str
        K3: the commit the tuning wrapper bound ``CODE_PATHS`` to (tests only: another commit).
    gate_command : Optional[List[str]]
        The gate command without ``--out`` (tests only: a fake); default ``python v2_equivalence_gate.py``.
    flower_extra_args : Tuple[str, ...]
        Further ``flwr run`` arguments (tests only, e.g. a smaller federation).
    expected_users : Optional[int]
        Number of users (private-state files of a valid item, K13); None reads the pinned bundle.
    max_items : Optional[int]
        Stop after this many items were worked on (tests only).
    poll_seconds, kill_grace_seconds : float
        Polling interval; time between SIGTERM and SIGKILL of a process group.
    """

    repo: Path
    code_root: Path
    archive_root: Optional[Path]
    private_root: Path
    python: str
    flwr: str
    push: bool = True
    tuning_commit: str = TUNING_COMMIT
    gate_command: Optional[List[str]] = None
    flower_extra_args: Tuple[str, ...] = ()
    expected_users: Optional[int] = None
    max_items: Optional[int] = None
    poll_seconds: float = 5.0
    kill_grace_seconds: float = 60.0
    unregistered_options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.repo, self.code_root, self.private_root = Path(self.repo), Path(self.code_root), Path(self.private_root)
        self.archive_root = Path(self.archive_root) if self.archive_root is not None else None
        if not self.repo.is_dir():
            raise ValueError(f"--repo {self.repo} is not a directory")
        self.repo = self.repo.resolve()
        if not str(self.python).strip() or not str(self.flwr).strip():
            raise ValueError("--python and --flwr must name commands")
        if self.poll_seconds <= 0 or self.kill_grace_seconds < 0:
            raise ValueError("--poll-seconds must be positive and --kill-grace-seconds not negative")
        if self.max_items is not None and self.max_items < 0:
            raise ValueError("--max-items must not be negative")
        if self.expected_users is not None and self.expected_users < 1:
            raise ValueError("--expected-users must be positive")


@dataclass
class Context:
    """What step 0 established; shared by every step after it."""

    cfg: QueueConfig
    plan: Dict[str, Any]
    reg: str
    reg_run: str
    s_add: str
    host: str
    expected_users: int
    code_head: str = ""
    versions: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def say(message: str, log: Optional[Path] = None) -> None:
    """One status line on the terminal (and in the item's ``wrapper.log``). Never a number of a test item."""
    line = f"[final] {message}"
    print(line, flush=True)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as handle:
            handle.write(f"{_now()} {line}\n")


def _free_gb(path: Path) -> float:
    """Free space (GB, 1e9 bytes) of the file system holding ``path`` (or its nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return round(shutil.disk_usage(str(probe)).free / 1e9, 2)


def _sleep(seconds: float) -> None:
    """The wait before a Flower retry (a function, so that tests do not wait)."""
    time.sleep(seconds)


def _free_bytes(path: Path) -> int:
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(shutil.disk_usage(str(probe)).free)


def _wandb_key_present() -> bool:
    """A W&B key is configured on this machine (read locally, no network call)."""
    try:
        import wandb

        return bool(wandb.api.api_key)
    except Exception:  # no wandb, or no key: the run cannot log as asked
        return False


def _ray_cluster_file() -> Path:
    """Where Ray looks for the cluster ``ray.init()`` joins (``RAY_TMPDIR``, else ``TMPDIR``, else ``/tmp``)."""
    base = os.environ.get("RAY_TMPDIR") or (os.environ.get("TMPDIR") if sys.platform.startswith("linux") else None)
    return Path(base or "/tmp") / "ray" / "ray_current_cluster"


def _ray_problem() -> Optional[str]:
    """Why a Flower simulation started now would not get a Ray instance of its own, or None.

    ``ray.init()`` without an address joins the cluster named by ``RAY_ADDRESS`` or by the cluster file of
    ``ray start``; a live one is somebody else's cluster, a stale one makes ``ray.init()`` fail.
    """
    if os.environ.get("RAY_ADDRESS"):
        return "RAY_ADDRESS is set: Ray would join that cluster instead of starting its own"
    path = _ray_cluster_file()
    if not path.exists():
        return None
    try:
        address = path.read_text().strip()
    except OSError:
        address = ""
    host, _, port = address.rpartition(":")
    live = False
    try:
        with socket.create_connection((host or "127.0.0.1", int(port)), timeout=2):
            live = True
    except (OSError, ValueError):
        pass
    return (f"a {'live' if live else 'stale'} Ray cluster file {path} ({address or 'empty'}): ray.init() would join "
            f"it; stop that Ray cluster (ray stop) or remove the stale file, then start the wrapper again")


def _saved_round(run_dir: Optional[Path]) -> Optional[int]:
    """The highest round of the ``global_state_round_NNN.pt`` files a Flower run saved (None if none)."""
    if run_dir is None or not run_dir.is_dir():
        return None
    rounds = [int(m.group(1)) for m in (re.fullmatch(r"global_state_round_(\d+)\.pt", p.name) for p in run_dir.iterdir())
              if m]
    return max(rounds) if rounds else None


def _run_environment(results: Path) -> Optional[Dict[str, Any]]:
    """The provenance keys of a run's ``results.json`` (no score is read), or None if there is none."""
    if not results.is_file():
        return None
    try:
        environment = v2_final._load(results).get("environment") or {}
    except (OSError, ValueError):
        return {"unreadable": True}
    return {key: environment.get(key) for key in RUN_ENVIRONMENT_KEYS}


def _status(path: Path) -> Optional[str]:
    """The ``status`` of a ``results.json`` (the only key the wrapper reads from it); None if there is none."""
    if not path.is_file():
        return None
    try:
        return str(v2_final._load(path).get("status"))
    except (OSError, ValueError):
        return "unreadable"


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    leaked = v2_final._keys_with_test(payload)
    if leaked:                       # K17: RUN.json / QUEUE.json never hold a key with "test"
        raise QueueStop("K17", f"{path.name} would hold test keys {sorted(set(leaked))}; nothing written")
    v2_final._write_atomic(path, v2_final._json_bytes(payload))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return v2_final._git(repo, *args)


def _rel(ctx: Context, path: Path) -> str:
    return Path(path).resolve().relative_to(ctx.cfg.repo).as_posix()


# ---------------------------------------------------------------------------
# git: REG_RUN, bound paths, commits
# ---------------------------------------------------------------------------


def reg_run_of(repo: Path) -> str:
    """``REG_RUN``: the last commit that changed a path of ``BOUND_PATHS`` (README section 8)."""
    return _git(repo, "log", "-1", "--format=%H", "--", *BOUND_PATHS).strip()


def bound_paths_differ(repo: Path, older: str, newer: str, paths: Sequence[str] = BOUND_PATHS) -> bool:
    """True if ``paths`` differ between two commits (``git diff --quiet``)."""
    done = v2_final._run_git(repo, ["diff", "--quiet", older, newer, "--", *paths])
    if done.returncode not in (0, 1):
        raise Refusal("K11", f"git diff {older[:12]} {newer[:12]} failed: "
                             f"{done.stderr.decode(errors='replace').strip()}")
    return done.returncode == 1


def _uncommitted(repo: Path, paths: Sequence[str]) -> List[str]:
    status = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all", "--", *paths)
    return [entry[3:] for entry in status.split("\0") if len(entry) > 3]


def _in_head(repo: Path, rel: str) -> bool:
    return v2_final._run_git(repo, ["cat-file", "-e", f"HEAD:{rel}"]).returncode == 0


def _changed_under(repo: Path, rel: str) -> List[str]:
    """Paths under ``rel`` that differ from HEAD: staged, unstaged (deletions too) or untracked."""
    found: List[str] = []
    for args in (("diff", "--cached", "--name-only", "--no-renames", "-z", "--", rel),
                 ("diff", "--name-only", "--no-renames", "-z", "--", rel),
                 ("ls-files", "--others", "--exclude-standard", "-z", "--", rel)):
        found += [p for p in _git(repo, *args).split("\0") if p]
    return sorted(set(found))


def _known_to_git(repo: Path, rel: str) -> bool:
    """In the index or in HEAD (a path deleted or moved away still has to be committed)."""
    return v2_final._run_git(repo, ["ls-files", "--error-unmatch", "--", rel]).returncode == 0 or _in_head(repo, rel)


def _forbidden(rel: str) -> bool:
    return rel.endswith((".pt", ".npz", ".log", ".pth"))


def commit_files(ctx: Context, rels: Sequence[str], message: str, allowed: Callable[[str], bool]) -> bool:
    """Commit exactly ``rels`` (additions, changes, deletions), after checking each against ``allowed``.

    Returns
    -------
    bool
        False if there was nothing to commit.

    Raises
    ------
    QueueStop
        K17 if a path is not allowed in this commit, or the commit holds another file.
    """
    repo = ctx.cfg.repo
    rels = sorted(r for r in set(rels) if (repo / r).exists() or _known_to_git(repo, r))
    bad = [r for r in rels if _forbidden(r) or not allowed(r)]
    if bad:
        raise QueueStop("K17", f"refusing to commit {bad[:5]} here (README section 11)")
    if not rels:
        return False
    present = [r for r in rels if (repo / r).exists()]
    if present:
        _git(repo, "add", "-A", "--", *present)
    gone = [r for r in rels if not (repo / r).exists()
            and v2_final._run_git(repo, ["ls-files", "--error-unmatch", "--", r]).returncode == 0]
    if gone:                                       # deleted on disk, still in the index
        _git(repo, "rm", "-q", "--cached", "--", *gone)
    if v2_final._run_git(repo, ["diff", "--cached", "--quiet", "--", *rels]).returncode == 0:
        return False
    _git(repo, "commit", "-q", "-m", message, "--", *rels)
    holds = [p for p in _git(repo, "show", "--name-only", "--format=", "HEAD").split("\n") if p]
    extra = sorted(set(holds) - set(rels))
    if extra:
        raise QueueStop("K17", f"the commit {message!r} holds other files: {extra[:5]}")
    return True


def push(ctx: Context) -> None:
    """``git push`` (the branch tracks its remote, as ``start_run.sh`` requires); a failure is reported only."""
    if not ctx.cfg.push:
        return
    done = v2_final._run_git(ctx.cfg.repo, ["push", "-q"])
    if done.returncode != 0:
        say("[CHECK] git push failed; the commit is kept here and goes with the next push "
            f"({done.stderr.decode(errors='replace').strip()[:200]})")


# ---------------------------------------------------------------------------
# processes: groups, markers, timeouts
# ---------------------------------------------------------------------------


def processes_with_marker(name: str, value: str) -> List[int]:
    """Live processes whose environment holds ``name=value`` (Linux ``/proc``; zombies excluded)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    needle = f"{name}={value}".encode()
    me = os.getpid()
    found: List[int] = []
    for entry in os.listdir(str(proc)):
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            environ = (proc / entry / "environ").read_bytes()
            stat = (proc / entry / "stat").read_text()
        except OSError:
            continue
        if needle not in environ.split(b"\0"):
            continue
        state = stat.rsplit(")", 1)[-1].split()[:1]
        if state and state[0] in ("Z", "X"):
            continue
        found.append(int(entry))
    return sorted(found)


def kill_marked(name: str, value: str, wait_seconds: float = 10.0) -> List[int]:
    """SIGKILL every process carrying the marker until none is left; returns the survivors (normally [])."""
    deadline = time.time() + wait_seconds
    while True:
        pids = processes_with_marker(name, value)
        if not pids:
            return []
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if time.time() > deadline:
            return processes_with_marker(name, value)
        time.sleep(0.2)


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


@dataclass
class Job:
    """One process (and its process group) started by the queue: a Flower run, a lean run or a gate."""

    kind: str
    command: List[str]
    cwd: Path
    env: Dict[str, str]
    log: Path
    timeout: float
    marker: str = field(default_factory=lambda: uuid.uuid4().hex)
    proc: Any = None
    started: float = 0.0
    timed_out: bool = False
    killed: bool = False
    exit_code: Optional[int] = None
    stray: int = 0
    leftover: List[int] = field(default_factory=list)
    on_end: Optional[Callable[["Job"], None]] = None


def _start(job: Job, queue_value: str) -> None:
    env = dict(job.env)
    env[QUEUE_MARKER] = queue_value
    env[ATTEMPT_MARKER] = job.marker
    job.log.parent.mkdir(parents=True, exist_ok=True)
    with open(job.log, "ab") as handle:
        handle.write(f"\n===== {job.kind} started {_now()} (marker {job.marker}) =====\n".encode())
        handle.flush()
        job.proc = subprocess.Popen(job.command, cwd=str(job.cwd), env=env, stdin=subprocess.DEVNULL,
                                    stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
    job.started = time.time()


def _kill(job: Job, grace: float) -> None:
    """SIGTERM to the whole process group, SIGKILL after ``grace`` seconds, then wait for the leader."""
    pgid = job.proc.pid                      # leader of its own session and process group
    _signal_group(pgid, signal.SIGTERM)
    try:
        job.proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(pgid, signal.SIGKILL)
    job.proc.wait()
    job.killed = True


def _finish(job: Job) -> None:
    """Record the exit, then kill whatever of this attempt is still alive (a process that left the group too)."""
    job.exit_code = job.proc.returncode
    job.stray = len(processes_with_marker(ATTEMPT_MARKER, job.marker))
    job.leftover = kill_marked(ATTEMPT_MARKER, job.marker)


def run_jobs(jobs: Sequence[Job], queue_value: str, grace: float, poll: float) -> None:
    """Run the jobs side by side, each under its timeout; on any exception kill every job still running."""
    for job in jobs:
        _start(job, queue_value)
    pending = list(jobs)
    try:
        while pending:
            for job in list(pending):
                if job.proc.poll() is None and time.time() - job.started > job.timeout:
                    job.timed_out = True
                    _kill(job, grace)
                if job.proc.poll() is not None:
                    _finish(job)
                    pending.remove(job)
                    if job.on_end is not None:
                        job.on_end(job)
            if pending:
                time.sleep(poll)
    finally:
        for job in pending:
            if job.proc is not None and job.proc.poll() is None:
                _kill(job, grace)
            if job.proc is not None:
                _finish(job)


# ---------------------------------------------------------------------------
# the decision of README section 3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """The classification so far and what to do next.

    ``action``: ``run_both`` / ``run_flower`` / ``run_lean`` (another attempt), ``crosscheck`` (both ``ok``: the
    comparison decides (a) or (d)), ``final`` ((b)), ``substitute`` ((c) after three Flower attempts: the lean run
    replaces the item) or ``stop`` ((d), or (e)/(f) after three lean attempts: the queue stops).
    """

    letter: Optional[str]
    action: str
    reason: str = ""


def decide_item(flower: Optional[str], lean: Optional[str], flower_attempts: int, lean_attempts: int,
                flower_aborts: Optional[Sequence[Tuple[bool, Optional[int]]]] = None) -> Decision:
    """Classify one item from the status of its two paths (README section 3, table of the classes).

    Parameters
    ----------
    flower, lean : Optional[str]
        ``status`` of the path's ``results.json`` (``ok`` / ``invalid_nonfinite``), None if there is none.
    flower_attempts, lean_attempts : int
        Attempts made so far on each path (an interrupted attempt counts).
    flower_aborts : Optional[Sequence[Tuple[bool, Optional[int]]]]
        ``(run directory created, highest saved round)`` of every aborted Flower attempt. Three aborts that all
        created their run directory and saved the same highest round are deterministic, not infrastructure:
        (d) instead of the lean substitution (reading 13 of the module docstring).

    Returns
    -------
    Decision
    """
    if (flower is not None and flower not in KNOWN_STATUSES) or (lean is not None and lean not in KNOWN_STATUSES):
        return Decision("d", "stop")
    if flower is None and flower_attempts == 0 and lean is None and lean_attempts == 0:
        return Decision(None, "run_both")
    if flower is None and flower_attempts == 0:
        return Decision(None, "run_flower")
    if lean is None and lean_attempts == 0:
        return Decision(None, "run_lean")
    if lean == "invalid_nonfinite" and flower in (None, "invalid_nonfinite"):
        return Decision("b", "final")                                      # diverged: never re-run
    if flower is not None and lean is not None:
        if flower == "ok" and lean == "ok":
            return Decision("a", "crosscheck")
        return Decision("d", "stop")                                       # one ok, one invalid
    if flower is None and lean == "ok":
        if flower_attempts < MAX_ATTEMPTS:
            return Decision("c", "run_flower")
        aborts = list(flower_aborts or [])
        if len(aborts) >= MAX_ATTEMPTS and all(created for created, _ in aborts) \
                and len({saved for _, saved in aborts}) == 1:
            return Decision("d", "stop", "three Flower attempts aborted at the same saved round: deterministic, "
                                         "not infrastructure")
        return Decision("c", "substitute")
    if lean is None:
        if flower is not None:
            return Decision("e", "run_lean" if lean_attempts < MAX_ATTEMPTS else "stop")
        if lean_attempts >= MAX_ATTEMPTS:
            return Decision("f", "stop")
        return Decision("f", "run_lean" if flower_attempts >= MAX_ATTEMPTS else "run_both")
    return Decision("d", "stop")


# ---------------------------------------------------------------------------
# step 0
# ---------------------------------------------------------------------------


def _check_plan(cfg: QueueConfig, plan: Dict[str, Any]) -> None:
    """Every item's directory and lean ``--out`` are the registered ones; its timeout is positive (K2)."""
    for entry in plan["runs"]:
        rel = f"{RUNS_REL}/{entry['configuration']}/seed{entry['seed']}"
        if entry.get("results_dir") != rel:
            raise Refusal("K2", f"item {entry['index']}: results_dir {entry.get('results_dir')!r} is not {rel!r}")
        tokens = shlex.split(str(entry.get("lean_command", "")))
        if not tokens or tokens[0] != "python" or "--out" not in tokens or \
                tokens[tokens.index("--out") + 1] != f"<repo>/{rel}/lean":
            raise Refusal("K2", f"item {entry['index']}: the lean command does not write to <repo>/{rel}/lean")
        if not isinstance(entry.get("flower_run_config"), str) or not entry["flower_run_config"].strip():
            raise Refusal("K2", f"item {entry['index']}: no Flower run configuration")
        timeout = entry.get("timeout_seconds")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise Refusal("K2", f"item {entry['index']}: no positive timeout_seconds")


def _check_registered_commands(plan: Dict[str, Any]) -> None:
    """K2: every item's Flower run configuration and lean command are those ``v2_final.py plan`` builds (README 3)."""
    for entry in plan["runs"]:
        configuration, seed, aggregation = entry["configuration"], entry["seed"], entry["item_aggregation"]
        settings, hparams = entry.get("settings"), str(entry.get("hparams", ""))
        if not isinstance(settings, dict) or v2_final.parse_overrides(hparams.split()) != settings:
            raise Refusal("K2", f"item {entry['index']}: hparams {hparams!r} is not the settings {settings!r}")
        if entry["flower_run_config"] != v2_final.flower_run_config(configuration, seed, aggregation, hparams):
            raise Refusal("K2", f"item {entry['index']}: the Flower run configuration is not the registered one "
                                "(README section 3)")
        if entry["lean_command"] != v2_final.lean_command(configuration, seed, aggregation, settings):
            raise Refusal("K2", f"item {entry['index']}: the lean command is not the registered one (README section 3)")


@dataclass
class ItemState:
    """What is on disk and in git for one item at a start."""

    entry: Dict[str, Any]
    rel: str
    run: Optional[Dict[str, Any]]

    @property
    def classification(self) -> Optional[str]:
        return None if self.run is None else self.run.get("classification")

    @property
    def final(self) -> bool:
        letter = self.classification
        return letter in ("a", "b") or (letter == "c" and self.run is not None and self.run.get("lean_substituted") is True)

    @property
    def stopped(self) -> bool:
        return self.classification in STOP_LETTERS

    @property
    def name(self) -> str:
        return f"#{self.entry['index']} {self.entry['configuration']} seed {self.entry['seed']}"


def item_state(repo: Path, entry: Dict[str, Any]) -> ItemState:
    """Read the item's ``RUN.json`` (written by this runner; never a test number)."""
    rel = f"{RUNS_REL}/{entry['configuration']}/seed{entry['seed']}"
    path = repo / rel / "RUN.json"
    return ItemState(entry=entry, rel=rel, run=v2_final._load(path) if path.is_file() else None)


def _check_items(ctx: Context, states: Sequence[ItemState]) -> None:
    """K11 for items already run, and the rule for an item stopped at (d)/(e)/(f) (README 7.7, 14.5 step 1)."""
    repo = ctx.cfg.repo
    for state in states:
        if state.run is None:
            continue
        if state.stopped:
            rel = f"{state.rel}/RUN.json"
            files = [f"{state.rel}/{n}" for n in ("RUN.json", "CROSSCHECK.json") if (repo / state.rel / n).is_file()]
            if v2_final._not_committed(repo, files):      # the stop was cut off before its commit: commit it now
                commit_files(ctx, files, f"chore(results): protocol v2 final run {state.entry['configuration']} seed "
                                         f"{state.entry['seed']} classified", _item_allowed(state.rel))
                push(ctx)
            stop_commit = _git(repo, "log", "-1", "--format=%H", "--", rel).strip()
            later = _git(repo, "rev-list", f"{stop_commit}..HEAD", "--", README_REL).strip() if stop_commit else ""
            if not later:
                raise Refusal("K6", f"item {state.name} stopped at ({state.classification}); it is redone only after "
                                    f"its cause is recorded in README section 15 (a commit of {README_REL} after "
                                    "the stop), README 7.7")
            continue                       # superseded and run again with the code of this start
        if state.run.get("host") not in (None, ctx.host):
            raise Refusal("K10", f"item {state.name} was run on {state.run.get('host')!r}, this is {ctx.host!r}: "
                                 "all thirty runs and the gates are made on one machine (README 2.2, K10)")
        if state.run.get("versions") not in (None, ctx.versions):
            changed = sorted(k for k in set(state.run["versions"]) | set(ctx.versions)
                             if state.run["versions"].get(k) != ctx.versions.get(k))
            raise Refusal("K10", f"item {state.name} was run with other library versions ({changed}): one library "
                                 "build for all items (README 2.2, K10)")
        commits = {state.run.get("reg_run")} | {a.get("reg_run") for a in state.run.get("attempts", [])}
        for commit in sorted(c for c in commits if c):
            if commit == ctx.reg_run:
                continue
            if v2_final._commit(repo, commit) is None or bound_paths_differ(repo, commit, ctx.reg_run):
                raise Refusal("K11", f"item {state.name} was run with the code of {commit[:12]}, which differs from "
                                     f"REG_RUN {ctx.reg_run[:12]} at the bound paths. README 7.7: a fix outside "
                                     "CODE_PATHS re-runs all fifteen items under a new version of the registration; "
                                     "move runs/ aside first")


def gate_files(ctx: Context, spec: GateSpec, gate_dir: Path) -> Tuple[bool, str, List[str]]:
    """K4 for one gate directory: (valid, reason, the files to commit)."""
    repo = ctx.cfg.repo
    path = gate_dir / "GATE.json"
    if not path.is_file():
        return False, "no GATE.json", []
    try:
        gate = v2_final._load(path)
    except (OSError, ValueError):
        return False, "GATE.json is not readable", []
    if gate.get("passed") is not True:
        return False, "GATE.json says it did not pass", []
    settings = gate.get("settings") or {}
    expected = dict(GATE_DEFAULTS)
    expected.update({"methods": list(spec.methods), "item_aggregation": spec.item_aggregation,
                     "set": list(spec.sets), "flower_config": list(spec.flower_config)})
    wrong = [key for key, value in expected.items() if settings.get(key) != value]
    if wrong:
        return False, f"GATE.json settings {wrong} are not those of the registered gate", []
    methods = gate.get("methods") or {}
    if sorted(methods) != sorted(spec.methods):
        return False, f"GATE.json covers {sorted(methods)}, registered {list(spec.methods)}", []
    for method, report in methods.items():
        if report.get("identical") is not True or int(report.get("users_trained_more_than_once") or 0) < MIN_REPEATS:
            return False, f"{method} is not identical with at least {MIN_REPEATS} repeated users", []
    files = [_rel(ctx, path)]
    for method in spec.methods:
        flowers = sorted((gate_dir / "flower" / method).glob("*/results.json"))
        lean = gate_dir / "lean" / method / "results.json"
        if not lean.is_file() or len(flowers) != 1:
            return False, f"{method}: not one lean and one Flower results.json", []
        for result_path in (lean, flowers[0]):
            result = v2_final._load(result_path)
            environment = result.get("environment") or {}
            commit = str(environment.get("git_commit"))
            if environment.get("hostname") != ctx.host:
                return False, f"{method}: run on {environment.get('hostname')!r}, not on this machine", []
            if environment.get("git_dirty") is not False:
                return False, f"{method}: run from a dirty tree", []
            if v2_final._commit(repo, commit) is None or (commit != ctx.reg_run
                                                           and bound_paths_differ(repo, commit, ctx.reg_run)):
                return False, f"{method}: run with code that differs from REG_RUN at the bound paths", []
            if result.get("status") != "ok" or (result.get("config") or {}).get("targets") != "valid" \
                    or v2_final._keys_with_test(result):
                return False, f"{method}: not a validation-only run with status ok", []
            saves = spec.flower_save_states if result_path != lean else "none"
            if (result.get("config") or {}).get("save_states") != saves:
                return False, f"{method}: save_states of the {'lean' if result_path == lean else 'Flower'} run is " \
                              f"{(result.get('config') or {}).get('save_states')!r}, registered {saves!r}", []
            files.append(_rel(ctx, result_path))
    return True, "", files


def _supersede_gate(ctx: Context, gate_dir: Path) -> None:
    repo = ctx.cfg.repo
    base = repo / GATES_REL / "superseded"
    n = 1
    while (base / f"{gate_dir.name}.{n}").exists():
        n += 1
    target = base / f"{gate_dir.name}.{n}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if _git(repo, "ls-files", "--", _rel(ctx, gate_dir)).strip():
        _git(repo, "mv", _rel(ctx, gate_dir), _rel(ctx, target))
    else:
        os.rename(str(gate_dir), str(target))
    say(f"gate {gate_dir.name}: the earlier one is not valid for this machine and code; moved to "
        f"{_rel(ctx, target)}")


def ensure_gates(ctx: Context) -> Dict[str, Any]:
    """K4: reuse a committed gate valid for this machine and code, else run it; any failure refuses."""
    cfg = ctx.cfg
    report: Dict[str, Any] = {}
    command = cfg.gate_command or [cfg.python, str(cfg.code_root / "scripts" / "thesis" / "v2_equivalence_gate.py")]
    for spec in GATE_SPECS:
        gate_dir = cfg.repo / GATES_REL / spec.name
        valid, reason, files = gate_files(ctx, spec, gate_dir)
        if valid and not v2_final._not_committed(cfg.repo, files):
            report[spec.name] = {"status": "reused", "passed": True}
            say(f"gate {spec.name}: reused (committed, this machine, same code)")
            continue
        if gate_dir.exists():
            _supersede_gate(ctx, gate_dir)
        say(f"gate {spec.name}: running")
        job = Job("gate", [*command, "--out", str(gate_dir), *spec.args], cfg.repo, dict(os.environ),
                  cfg.repo / GATES_REL / f"{spec.name}.log", GATE_TIMEOUT_SECONDS)
        run_jobs([job], str(cfg.repo), cfg.kill_grace_seconds, cfg.poll_seconds)
        if job.leftover:
            raise Refusal("K13", f"gate {spec.name}: processes {job.leftover} survive the gate")
        valid, reason, files = gate_files(ctx, spec, gate_dir)
        if not valid:
            raise Refusal("K4", f"gate {spec.name} failed: {reason} (log: {GATES_REL}/{spec.name}.log)")
        report[spec.name] = {"status": "ran", "passed": True, "timed_out": job.timed_out}
        say(f"gate {spec.name}: PASSED")
    return report


def _versions() -> Dict[str, str]:
    from importlib import metadata

    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "numpy", "pandas", "flwr", "ray", "wandb", "scipy"):
        try:
            versions[name] = metadata.version(name)
        except Exception:  # provenance, not a requirement here (the wrapper checked the imports)
            versions[name] = "unknown"
    return versions


def _memory_gb() -> Dict[str, Optional[float]]:
    values: Dict[str, Optional[float]] = {"total": None, "available": None}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values["total" if key == "MemTotal" else "available"] = round(int(rest.split()[0]) / 1048576, 1)
    except OSError:
        pass
    return values


def preflight(cfg: QueueConfig) -> Tuple[Context, List[ItemState]]:
    """Step 0 up to the gates (README 14.5, step 0). Raises ``Refusal``; writes and runs nothing."""
    repo = cfg.repo
    for rel in (PLAN_REL, README_REL):
        if not (repo / rel).is_file():
            raise Refusal("K2", f"{rel} does not exist (wrong branch, or the plan is not built: P8)")
    try:
        plan = v2_final.load_plan(repo / PLAN_REL)
    except v2_final.Refused as error:
        raise Refusal(error.check, str(error)) from None
    lock = Path(_git(repo, "rev-parse", "--git-path", "index.lock").strip())
    if (lock if lock.is_absolute() else repo / lock).exists():
        raise Refusal("GIT", f"the git index is locked ({lock}): another git command runs here, or one crashed and "
                             "left its lock; nothing can be committed until it is gone")
    if v2_final._not_committed(repo, [PLAN_REL]):
        raise Refusal("K2", f"{PLAN_REL} is not committed as it is on disk")
    _check_plan(cfg, plan)
    _check_registered_commands(plan)
    ray = _ray_problem()
    if ray:
        raise Refusal("ENV", ray)
    missing = [rel for rel in BOUND_PATHS if not _in_head(repo, rel)]
    if missing:
        raise Refusal("K11", f"bound paths missing from HEAD: {missing}")
    reg_run = reg_run_of(repo)
    if not reg_run:
        raise Refusal("K11", "no commit holds the bound paths")
    if bound_paths_differ(repo, reg_run, "HEAD"):
        raise Refusal("K11", f"the bound paths differ between REG_RUN {reg_run[:12]} and HEAD")
    dirty = _uncommitted(repo, BOUND_PATHS)
    if dirty:
        raise Refusal("K11", f"uncommitted changes in the bound paths: {dirty[:10]}")
    tuning = v2_final._commit(repo, cfg.tuning_commit)
    if tuning is None:
        raise Refusal("K3", f"the tuning commit {cfg.tuning_commit[:12]} is not in this repository")
    if bound_paths_differ(repo, tuning, reg_run, CODE_PATHS):
        raise Refusal("K3", f"CODE_PATHS differ between the tuning commit {tuning[:12]} and REG_RUN {reg_run[:12]}")
    reg = v2_final._commit(repo, str(plan.get("registration_commit")))
    if reg is None:
        raise Refusal("K0", f"PLAN.json names a registration commit {plan.get('registration_commit')!r} "
                            "that is not in this repository")
    added = _git(repo, "log", "--reverse", "--diff-filter=A", "--format=%H", "--", SELECTED_REL).split()
    if not added:
        raise Refusal("K0", f"no commit adds {SELECTED_REL}: the tuning table is not committed (K1)")
    s_add = added[0]
    if plan.get("selected_added_commit") and plan["selected_added_commit"] != s_add:
        raise Refusal("K0", "PLAN.json names another commit as the one that added the tuning table")
    if v2_final._is_ancestor(repo, s_add, reg):
        raise Refusal("K0", f"the commit that added the tuning table ({s_add[:12]}) is an ancestor of REG "
                            f"({reg[:12]}): the registration was written after the table (README 7.12)")
    if not v2_final._is_ancestor(repo, reg, reg_run):
        raise Refusal("K0", f"REG ({reg[:12]}) is not an ancestor of REG_RUN ({reg_run[:12]})")
    if cfg.expected_users is not None:
        expected_users = cfg.expected_users
    else:
        from fedrec_foundation.v2.bundle import load_bundle_v2

        expected_users = int(load_bundle_v2().split.num_users)
    ctx = Context(cfg=cfg, plan=plan, reg=reg, reg_run=reg_run, s_add=s_add, host=socket.gethostname(),
                  expected_users=expected_users, code_head=_git(cfg.code_root, "rev-parse", "HEAD").strip(),
                  versions=_versions())
    states = [item_state(repo, entry) for entry in plan["runs"]]
    changed_rules = []
    for commit in ("HEAD", reg_run):
        try:
            if v2_final._rules_sha256_at(repo, commit, "K0") != plan["readme_rules_sha256"]:
                changed_rules.append(commit[:12])
        except v2_final.Refused as error:
            raise Refusal("K0", str(error)) from None
    if changed_rules:
        started = any(s.run is not None for s in states) or (repo / SUPERSEDED_REL / "runs").exists()
        if not started:
            raise Refusal("K0", f"README sections 5-9 at {changed_rules} differ from those PLAN.json was built at; "
                                "REG is no longer the version in force at item 1: rebuild PLAN.json (README 7.12, K2)")
        ctx.notes.append("README sections 5-9 changed after item 1 started: a deviation (README 7.12); the runs go on "
                         "(README 7.11) and the verdict of the original rules is reported first")
        say(f"[CHECK] {ctx.notes[-1]}")
    _check_items(ctx, states)
    alive = processes_with_marker(QUEUE_MARKER, str(repo))
    if alive:
        raise Refusal("K13", f"processes of an earlier attempt of this queue are still running: {alive}; "
                             "stop them first (one Flower run at a time)")
    return ctx, states


def step_0(cfg: QueueConfig) -> Tuple[Context, List[ItemState]]:
    """Every check of step 0, the gates, then ``QUEUE.json`` committed with the gate files (README 14.5, step 0)."""
    ctx, states = preflight(cfg)
    say(f"step 0: host {ctx.host}, REG {ctx.reg[:12]}, REG_RUN {ctx.reg_run[:12]}: K0 pass, K3 pass, K11 pass")
    gates = ensure_gates(ctx)
    remaining = [s for s in states if not s.final]
    queue = {
        "written_at": _now(), "host": ctx.host, "python_executable": cfg.python, "versions": _versions(),
        "cores": os.cpu_count(), "memory_gb": _memory_gb(),
        "free_gb": {"repository": _free_gb(cfg.repo), "private_root": _free_gb(cfg.private_root),
                    "archive_root": _free_gb(cfg.archive_root) if cfg.archive_root and cfg.archive_root.is_dir() else None},
        "reg": ctx.reg, "reg_run": ctx.reg_run, "code_head": ctx.code_head, "selected_added_commit": ctx.s_add,
        "tuning_commit": cfg.tuning_commit,
        "checks": {"K0": "pass" if not ctx.notes else "pass; " + "; ".join(ctx.notes), "K3": "pass", "K4": gates,
                   "K11": "pass"},
        "items": [{"index": s.entry["index"], "configuration": s.entry["configuration"], "seed": s.entry["seed"],
                   "classification": s.classification,
                   "lean_substituted": bool(s.run and s.run.get("lean_substituted"))} for s in states],
        "remaining_items": len(remaining),
        "expected_minutes_remaining": round(sum(float(s.entry.get("expected_minutes") or 0.0) for s in remaining), 1),
        "private_root": str(cfg.private_root), "archive_root": str(cfg.archive_root) if cfg.archive_root else None,
        "unregistered_options": cfg.unregistered_options,
    }
    _write_json(cfg.repo / QUEUE_REL, queue)
    changed = [p for p in _changed_under(cfg.repo, GATES_REL) if p.rsplit("/", 1)[-1] in GATE_FILES]
    for rel in changed:
        path = cfg.repo / rel
        if path.is_file() and path.name == "results.json" and v2_final._keys_with_test(v2_final._load(path)):
            raise Refusal("K17", f"{rel} holds a test key; nothing committed")
    commit_files(ctx, [QUEUE_REL, *changed], f"chore(results): protocol v2 final runs — queue start on {ctx.host} "
                                             "(K0/K3/K4)", _step0_allowed)
    push(ctx)
    say(f"step 0 done: {len(remaining)} item(s) to run, about {queue['expected_minutes_remaining']} min expected")
    return ctx, states


def _step0_allowed(rel: str) -> bool:
    return rel == QUEUE_REL or (rel.startswith(GATES_REL + "/") and rel.rsplit("/", 1)[-1] in GATE_FILES)


# ---------------------------------------------------------------------------
# one item
# ---------------------------------------------------------------------------


def _item_allowed(rel_dir: str) -> Callable[[str], bool]:
    return lambda rel: rel in (f"{rel_dir}/RUN.json", f"{rel_dir}/CROSSCHECK.json")


def _superseded_allowed(rel: str) -> bool:
    return rel.rsplit("/", 1)[-1] in ("RUN.json", "CROSSCHECK.json") and \
        (rel.startswith(RUNS_REL + "/") or rel.startswith(SUPERSEDED_REL + "/"))


def supersede_item(ctx: Context, state: ItemState) -> None:
    """Move a stopped item aside (``superseded/runs/<c>/seed<S>.<n>``) in a commit of its own, so it is redone."""
    repo = ctx.cfg.repo
    base = f"{SUPERSEDED_REL}/runs/{state.entry['configuration']}/seed{state.entry['seed']}"
    n = 1
    while (repo / f"{base}.{n}").exists():
        n += 1
    target = f"{base}.{n}"
    (repo / target).parent.mkdir(parents=True, exist_ok=True)
    tracked = [p for p in _git(repo, "ls-files", "--", state.rel).split("\n") if p]
    _git(repo, "mv", state.rel, target)
    moved = tracked + [target + p[len(state.rel):] for p in tracked]
    commit_files(ctx, moved, f"chore(results): protocol v2 final run {state.entry['configuration']} seed "
                             f"{state.entry['seed']} stopped at ({state.classification}) moved aside; redone",
                 _superseded_allowed)
    push(ctx)
    say(f"item {state.name}: stopped at ({state.classification}) earlier; moved to {target}, redone now")


def _attempts(run: Dict[str, Any], path: str) -> List[Dict[str, Any]]:
    return [a for a in run["attempts"] if a.get("path") == path]


def _flower_dirs(item_dir: Path, method: str) -> List[Path]:
    method_dir = item_dir / "flower" / method
    return sorted(p for p in method_dir.iterdir() if p.is_dir()) if method_dir.is_dir() else []


def reconcile(ctx: Context, entry: Dict[str, Any], run: Dict[str, Any], item_dir: Path) -> None:
    """Record what an earlier start left unfinished as interrupted (aborted) attempts (README 14.7)."""
    rel_dir = _rel(ctx, item_dir)
    lean_rel = f"{rel_dir}/lean"
    private_item = ctx.cfg.private_root / entry["configuration"] / f"seed{entry['seed']}"
    referenced = {Path(a["run_dir"]).name for a in _attempts(run, "flower") if a.get("run_dir")}
    for attempt in run["attempts"]:
        if attempt.get("end") is not None or attempt.get("interrupted"):
            continue
        attempt["interrupted"] = True
        if attempt["path"] == "flower":
            if not attempt.get("run_dir"):
                new = [d for d in _flower_dirs(item_dir, entry["method"])
                       if d.name not in referenced and d.name not in attempt.get("dirs_before", [])]
                if len(new) == 1:
                    attempt["run_dir"] = _rel(ctx, new[0])
                    attempt["private_dir"] = str(private_item / new[0].name)
                    referenced.add(new[0].name)
            run_dir = attempt.get("run_dir")
            attempt["results_status"] = _status(ctx.cfg.repo / run_dir / "results.json") if run_dir else None
            attempt["run_dir_created"] = bool(run_dir)
            attempt["highest_saved_round"] = _saved_round(ctx.cfg.repo / run_dir) if run_dir else None
        else:
            attempt["results_status"] = _status(ctx.cfg.repo / attempt["run_dir"] / "results.json")
    for directory in _flower_dirs(item_dir, entry["method"]):
        if directory.name not in referenced:
            run["attempts"].append(_blank_attempt("flower", run, interrupted=True, run_dir=_rel(ctx, directory),
                                                  private_dir=str(private_item / directory.name),
                                                  results_status=_status(directory / "results.json"),
                                                  run_dir_created=True, highest_saved_round=_saved_round(directory)))
    if (item_dir / "lean").exists() and not any(a.get("run_dir") == lean_rel for a in _attempts(run, "lean")):
        run["attempts"].append(_blank_attempt("lean", run, interrupted=True, run_dir=lean_rel,
                                              results_status=_status(item_dir / "lean" / "results.json")))


def _blank_attempt(path: str, run: Dict[str, Any], **values: Any) -> Dict[str, Any]:
    attempt: Dict[str, Any] = {
        "path": path, "attempt": len(_attempts(run, path)) + 1, "start": None, "end": None, "exit_code": None,
        "timed_out": False, "process_group_killed": False, "stray_processes_killed": 0, "leftover_processes": [],
        "interrupted": False, "results_status": None, "run_dir": None, "private_dir": None,
        "free_gb_before": None, "free_gb_after": None, "reg_run": None,
    }
    if path == "flower":
        attempt.update({"run_dir_created": False, "highest_saved_round": None})
    attempt.update(values)
    return attempt


def _prepare_lean_dir(ctx: Context, run: Dict[str, Any], item_dir: Path) -> None:
    """A lean directory without ``results.json`` is renamed ``lean.aborted.<n>`` before the next lean attempt."""
    lean = item_dir / "lean"
    if not lean.exists() or (lean / "results.json").exists():
        return
    n = 1
    while (item_dir / f"lean.aborted.{n}").exists():
        n += 1
    target = item_dir / f"lean.aborted.{n}"
    os.rename(str(lean), str(target))
    for attempt in _attempts(run, "lean"):
        if attempt.get("run_dir") == _rel(ctx, lean) and attempt.get("results_status") is None:
            attempt["run_dir"] = _rel(ctx, target)


def _lean_command(ctx: Context, entry: Dict[str, Any]) -> List[str]:
    tokens = [t.replace("<repo>", str(ctx.cfg.repo)) for t in shlex.split(entry["lean_command"])]
    tokens[0] = ctx.cfg.python
    return tokens


def _check_disk(ctx: Context, entry: Dict[str, Any], private_item: Path) -> float:
    """Step 2 / K13: free space of the private-state file system against the threshold of the item's method."""
    free = _free_gb(private_item)
    need = MIN_FREE_GB_ADAPTIVE if entry["method"] == "adaptive" else MIN_FREE_GB_OTHER
    if free < need:
        raise QueueStop("K13", f"item #{entry['index']} {entry['configuration']} seed {entry['seed']}: "
                               f"{free} GB free on the private-state file system, {need} GB needed")
    return free


def _check_code_unchanged(ctx: Context) -> None:
    """K11 at every attempt: no bound path committed or edited since step 0 of this start."""
    repo = ctx.cfg.repo
    current = reg_run_of(repo)
    if current != ctx.reg_run or bound_paths_differ(repo, ctx.reg_run, "HEAD"):
        raise QueueStop("K11", f"a bound path was committed since step 0 (REG_RUN {ctx.reg_run[:12]} -> {current[:12]}); "
                               "no attempt is made with other code (README 7.7)")
    dirty = _uncommitted(repo, BOUND_PATHS)
    if dirty:
        raise QueueStop("K11", f"uncommitted changes in the bound paths since step 0: {dirty[:5]}")


def _flower_environment_problem(entry: Dict[str, Any]) -> Optional[str]:
    """The environment of a Flower attempt: the W&B key when the run logs to W&B, and Ray (review 1a)."""
    if "wandb-enabled=true" in entry["flower_run_config"] and not _wandb_key_present():
        return "no W&B key on this machine (wandb login): the run would stop at its start"
    return _ray_problem()


def _code_commit_ok(ctx: Context, commit: Any) -> bool:
    """The code a run recorded is this start's code: HEAD of the code checkout at step 0, or a commit of this
    repository that does not differ from REG_RUN at the bound paths (the queue's own result commits)."""
    if commit == ctx.code_head:
        return True
    if ctx.cfg.code_root.resolve() != ctx.cfg.repo or not isinstance(commit, str):
        return False
    return v2_final._commit(ctx.cfg.repo, commit) is not None and not bound_paths_differ(ctx.cfg.repo, commit, ctx.reg_run)


def _check_run_environments(ctx: Context, run: Dict[str, Any], name: str) -> bool:
    """K10/K11 for every run of the item that wrote results.json: this host, a clean tree, this start's code.

    Returns True if a ``run_environment`` was added to an attempt (RUN.json must be written again).
    """
    added = False
    for attempt in run["attempts"]:
        if attempt.get("results_status") is None or not attempt.get("run_dir"):
            continue
        if "run_environment" not in attempt:
            attempt["run_environment"] = _run_environment(ctx.cfg.repo / attempt["run_dir"] / "results.json")
            added = True
        environment = attempt["run_environment"] or {}
        where = f"item {name}, {attempt['path']} attempt {attempt.get('attempt')}"
        if environment.get("hostname") != ctx.host:
            raise QueueStop("K10", f"{where} ran on another machine ({environment.get('hostname')!r})")
        if environment.get("git_dirty") is not False:
            raise QueueStop("K11", f"{where} ran from a dirty tree (git_dirty {environment.get('git_dirty')!r})")
        if not _code_commit_ok(ctx, environment.get("git_commit")):
            raise QueueStop("K11", f"{where} ran with other code (git_commit {str(environment.get('git_commit'))[:12]} "
                                   f"differs from REG_RUN {ctx.reg_run[:12]} at the bound paths)")
    return added


def _attempt_runs(ctx: Context, entry: Dict[str, Any], run: Dict[str, Any], item_dir: Path, action: str,
                  run_path: Path) -> None:
    """Run the next attempt(s) of an item: lean in the background, Flower in the foreground, both timed."""
    cfg = ctx.cfg
    name = f"#{entry['index']} {entry['configuration']} seed {entry['seed']}"
    log = item_dir / "wrapper.log"
    private_item = cfg.private_root / entry["configuration"] / f"seed{entry['seed']}"
    flower_wanted = action in ("run_both", "run_flower")
    tried = len(_attempts(run, "flower"))
    if flower_wanted and tried >= 1:
        say(f"item {name}: waiting {RETRY_WAIT_SECONDS} s before Flower attempt {tried + 1}", log)
        _sleep(RETRY_WAIT_SECONDS)
    free = _check_disk(ctx, entry, private_item)
    _check_code_unchanged(ctx)
    if flower_wanted:
        problem = _flower_environment_problem(entry)
        if problem:
            raise QueueStop("ENV", f"item {name}: {problem}; no attempt is counted")
    timeout = float(entry["timeout_seconds"])
    jobs: List[Job] = []
    records: Dict[str, Dict[str, Any]] = {}
    if action in ("run_both", "run_lean"):
        _prepare_lean_dir(ctx, run, item_dir)
        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": "1", "PYTHONPATH": str(cfg.code_root / "scripts" / "foundation")})
        jobs.append(Job("lean", _lean_command(ctx, entry), cfg.code_root / "scripts" / "foundation", env,
                        item_dir / "lean.log", timeout))
        records["lean"] = _blank_attempt("lean", run, run_dir=_rel(ctx, item_dir / "lean"), reg_run=ctx.reg_run)
    if action in ("run_both", "run_flower"):
        env = dict(os.environ)
        env.update({"FEDREC_V2_RESULTS_DIR": str(item_dir / "flower"), "FEDREC_V2_PRIVATE_DIR": str(private_item),
                    "PYTHONPATH": os.pathsep.join([str(cfg.code_root / "scripts" / "foundation"),
                                                   str(cfg.code_root / "federated-v2")])})
        command = [cfg.flwr, "run", str(cfg.code_root / "federated-v2"), "local-simulation",
                   *cfg.flower_extra_args, "--run-config", entry["flower_run_config"]]
        jobs.append(Job("flower", command, cfg.repo, env, item_dir / "flower.log", timeout))
        records["flower"] = _blank_attempt("flower", run, private_dir=str(private_item), reg_run=ctx.reg_run,
                                           dirs_before=[d.name for d in _flower_dirs(item_dir, entry["method"])])
    for job in jobs:
        record = records[job.kind]
        record.update({"start": _now(), "free_gb_before": free, "marker": job.marker})
        run["attempts"].append(record)

    def ended(job: Job) -> None:
        record = records[job.kind]
        record.update({"end": _now(), "exit_code": job.exit_code, "timed_out": job.timed_out,
                       "process_group_killed": job.killed, "stray_processes_killed": job.stray,
                       "leftover_processes": job.leftover, "free_gb_after": _free_gb(private_item)})
        if job.kind == "flower":
            new = [d for d in _flower_dirs(item_dir, entry["method"]) if d.name not in record["dirs_before"]]
            if len(new) > 1:
                raise QueueStop("K15", f"item {name}: one Flower attempt made {len(new)} run directories")
            if new:
                record["run_dir"] = _rel(ctx, new[0])
                record["private_dir"] = str(private_item / new[0].name)
            record["results_status"] = _status(new[0] / "results.json") if new else None
            record["run_dir_created"] = bool(new)
            record["highest_saved_round"] = _saved_round(new[0]) if new else None
            record["run_environment"] = _run_environment(new[0] / "results.json") if new else None
        else:
            record["results_status"] = _status(item_dir / "lean" / "results.json")
            record["run_environment"] = _run_environment(item_dir / "lean" / "results.json")
        _write_json(run_path, run)
        state = record["results_status"] or "aborted (no results.json)"
        if job.timed_out:
            state = f"timed out after {int(timeout)} s, process group killed; {state}"
        say(f"item {name}: {job.kind} attempt {record['attempt']} finished: {state}", log)

    _write_json(run_path, run)                    # the attempts are on record before anything starts
    for job in jobs:
        job.on_end = ended
        say(f"item {name}: {job.kind} attempt {records[job.kind]['attempt']} started "
            f"(timeout {int(timeout)} s; output in {job.log.name})", log)
    message = f"chore(results): protocol v2 final run {entry['configuration']} seed {entry['seed']} attempt recorded"
    try:
        run_jobs(jobs, str(cfg.repo), cfg.kill_grace_seconds, cfg.poll_seconds)
    except BaseException:
        for job in jobs:
            record = records[job.kind]
            if record.get("end") is None:
                record.update({"interrupted": True, "end": _now(), "exit_code": job.exit_code,
                               "process_group_killed": job.killed, "leftover_processes": job.leftover})
        _write_json(run_path, run)
        try:                                       # best effort: the history of an interrupted attempt into git
            commit_files(ctx, [_rel(ctx, run_path)], message, _item_allowed(_rel(ctx, item_dir)))
        except Exception:
            pass
        raise
    commit_files(ctx, [_rel(ctx, run_path)], message, _item_allowed(_rel(ctx, item_dir)))
    push(ctx)
    survivors = [pid for job in jobs for pid in job.leftover]
    if survivors:
        raise QueueStop("K13", f"item {name}: processes {survivors} of the last attempt survive SIGKILL; "
                               "no next attempt next to them")


def _crosscheck(ctx: Context, entry: Dict[str, Any], run: Dict[str, Any], item_dir: Path) -> Optional[bool]:
    """``v2_final.crosscheck`` of the item's Flower run (the last one with a directory) and its lean run (K12)."""
    flower = [a for a in _attempts(run, "flower") if a.get("run_dir")]
    flower_dir = ctx.cfg.repo / flower[-1]["run_dir"] if flower else item_dir / "flower" / entry["method"]
    try:
        report = v2_final.crosscheck(v2_final.CrosscheckConfig(flower_dir, item_dir / "lean",
                                                               item_dir / "CROSSCHECK.json"))
    except Exception as error:      # a crash of the comparison is not an identity
        run["crosscheck_error"] = f"{type(error).__name__}: {error}"[:500]
        return None
    return bool(report["identical"])


def process_item(ctx: Context, state: ItemState) -> str:
    """Run one item to a classification (README section 3 and 14.5 steps 2-7); returns its letter.

    Raises
    ------
    QueueStop
        On (d), on (e)/(f) after three lean attempts (after ``RUN.json`` and ``CROSSCHECK.json`` are committed),
        on a disk below the threshold, or a process that survives an attempt.
    """
    cfg, entry = ctx.cfg, state.entry
    item_dir = cfg.repo / state.rel
    _check_disk(ctx, entry, cfg.private_root / entry["configuration"] / f"seed{entry['seed']}")   # step 2
    item_dir.mkdir(parents=True, exist_ok=True)
    run_path = item_dir / "RUN.json"
    log = item_dir / "wrapper.log"
    name = state.name
    run = state.run if state.run is not None and not state.stopped else {
        "configuration": entry["configuration"], "seed": entry["seed"], "index": entry["index"],
        "method": entry["method"], "results_dir": state.rel, "reg_run": ctx.reg_run, "host": ctx.host,
        "timeout_seconds": entry["timeout_seconds"], "private_root": str(cfg.private_root), "created_at": _now(),
        "attempts": [], "outcomes": [], "classification": None, "lean_substituted": False,
        "crosscheck_identical": None, "stopped": False, "private_state": None, "versions": ctx.versions}
    run.setdefault("outcomes", [])
    run["versions"] = ctx.versions
    reconcile(ctx, entry, run, item_dir)
    _write_json(run_path, run)
    while True:
        if _check_run_environments(ctx, run, name):
            _write_json(run_path, run)
        flower = [a for a in _attempts(run, "flower") if a.get("results_status") is not None]
        aborts = [(bool(a.get("run_dir_created", bool(a.get("run_dir")))), a.get("highest_saved_round"))
                  for a in _attempts(run, "flower") if a.get("results_status") is None]
        decision = decide_item(flower[-1]["results_status"] if flower else None,
                               _status(item_dir / "lean" / "results.json"),
                               len(_attempts(run, "flower")), len(_attempts(run, "lean")), aborts)
        if decision.letter is not None and decision.action != "crosscheck":
            run["outcomes"].append(decision.letter)
        if decision.action.startswith("run_"):
            if decision.letter is not None:
                say(f"item {name}: ({decision.letter}) so far; next: {decision.action.replace('_', ' ')}", log)
            _attempt_runs(ctx, entry, run, item_dir, decision.action, run_path)
            continue
        break
    letter = decision.letter or "d"
    identical = _crosscheck(ctx, entry, run, item_dir)
    if decision.action == "crosscheck":
        letter = "a" if identical else "d"
        run["outcomes"].append(letter)
    stop = decision.action == "stop" or letter == "d"
    run.update({"classification": letter, "lean_substituted": decision.action == "substitute",
                "crosscheck_identical": identical, "stopped": stop, "reg_run": ctx.reg_run, "host": ctx.host,
                "classified_at": _now(), "stop_reason": decision.reason or None})
    _write_json(run_path, run)
    commit_files(ctx, [f"{state.rel}/RUN.json", f"{state.rel}/CROSSCHECK.json"],
                 f"chore(results): protocol v2 final run {entry['configuration']} seed {entry['seed']} classified",
                 _item_allowed(state.rel))
    push(ctx)
    if stop:
        why = f" ({decision.reason})" if decision.reason else ""
        raise QueueStop("K6" if letter != "d" else "K12",
                        f"item {name} classified ({letter}){why}: the queue stops; no cell is filled until the cause is "
                        "recorded in README section 15 (README 7.7)")
    words = {"a": "valid", "b": "diverged (no re-run)", "c": "replaced by its lean run after three aborted Flower runs"}
    say(f"item {name}: classified ({letter}) {words[letter]}", log)
    return letter


# ---------------------------------------------------------------------------
# P6: the archive step
# ---------------------------------------------------------------------------


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f".{dst.name}.part")
    shutil.copyfile(str(src), str(part))
    os.replace(str(part), str(dst))


def archive_files(sources: Sequence[Tuple[Path, str]], dest_root: Path, manifest: Path,
                  say: Callable[[str], None]) -> Dict[str, Any]:
    """Copy ``sources`` under ``dest_root``, verify a sha256 manifest, and only then replace each original by a link.

    Parameters
    ----------
    sources : Sequence[Tuple[Path, str]]
        ``(original file, path relative to dest_root)``. An original that already is a link to its archived copy
        counts as archived.
    dest_root : Path
        Archive directory (created below an existing archive root).
    manifest : Path
        Where the manifest (``<sha256>  <relative path>`` per file, ``sha256sum -c`` format) is written.
    say : Callable[[str], None]
        Status lines.

    Returns
    -------
    Dict[str, Any]
        ``action`` (``archived`` or ``archive_failed``), ``archive_path``, ``manifest_sha256``, ``files``,
        ``bytes``; on failure ``problems``. A failure replaces and deletes nothing, on either side.
    """
    problems: List[str] = []
    entries: List[Tuple[Path, Path, str, bool]] = []
    for src, rel in sources:
        dest = dest_root / rel
        if src.is_symlink():
            if Path(os.readlink(str(src))) == dest and dest.is_file():
                entries.append((src, dest, rel, True))
            else:
                problems.append(f"{src} is a link that does not point to {dest}")
            continue
        if not src.is_file():
            problems.append(f"{src} is not a file")
            continue
        entries.append((src, dest, rel, False))
    def failed(path: Path, error: OSError) -> str:
        return f"{path}: {type(error).__name__} errno {error.errno}"

    digests: Dict[str, str] = {}
    if not problems:                                             # room for every copy, before the first one
        try:
            needed = sum(src.stat().st_size for src, dest, _, done in entries
                         if not done and not (dest.is_file() and dest.stat().st_size == src.stat().st_size))
            free = _free_bytes(dest_root)
        except OSError as error:
            problems.append(failed(dest_root, error))
        else:
            if needed > free:
                problems.append(f"not enough free space on the archive file system: {needed / 1e9:.2f} GB needed, "
                                f"{free / 1e9:.2f} GB free")
    if not problems:
        for src, dest, rel, done in entries:
            try:
                digests[rel] = _sha256_file(dest if done else src)
                if not done and not (dest.is_file() and _sha256_file(dest) == digests[rel]):
                    _copy_file(src, dest)
            except OSError as error:
                problems.append(failed(src, error))
        if not problems:
            try:
                manifest.parent.mkdir(parents=True, exist_ok=True)
                text = "".join(f"{digests[rel]}  {rel}\n" for _, _, rel, _ in sorted(entries, key=lambda e: e[2]))
                v2_final._write_atomic(manifest, text.encode("utf-8"))
            except OSError as error:
                problems.append(failed(manifest, error))
        if not problems:
            for _, dest, rel, _ in entries:                      # read every copy back against the manifest
                try:
                    if not dest.is_file() or _sha256_file(dest) != digests[rel]:
                        problems.append(f"{dest} does not match the manifest")
                except OSError as error:
                    problems.append(failed(dest, error))
    if problems:
        say(f"[CHECK] archive to {dest_root}: {len(problems)} problem(s), e.g. {problems[0]}; nothing deleted, "
            "the originals are kept")
        return {"action": "archive_failed", "archive_path": str(dest_root), "problems": problems[:20],
                "files": len(entries), "bytes": None, "manifest_sha256": None}
    total, linked = 0, 0
    try:
        for src, dest, _, done in entries:                        # verified: replace file by file
            total += dest.stat().st_size
            if done:
                continue
            link = src.with_name(f".{src.name}.archive-link")
            os.symlink(str(dest), str(link))
            os.replace(str(link), str(src))
            linked += 1
        manifest_sha256 = _sha256_file(manifest)
    except OSError as error:
        say(f"[CHECK] archive to {dest_root}: {failed(dest_root, error)} after {linked} link(s); every link made "
            "points to a verified copy, the other originals are kept")
        return {"action": "archive_failed", "archive_path": str(dest_root), "problems": [failed(dest_root, error)],
                "files": len(entries), "bytes": None, "manifest_sha256": None, "links_made": linked}
    return {"action": "archived", "archive_path": str(dest_root), "manifest_sha256": manifest_sha256,
            "files": len(entries), "bytes": total}


def _private_count(directory: Path, users: int) -> Tuple[int, int]:
    """(files ``user_<u>.pt`` with u < users, other entries) of a private-state directory."""
    found = other = 0
    if directory.is_dir():
        for path in directory.iterdir():
            match = re.fullmatch(r"user_(\d+)\.pt", path.name)
            if match and int(match.group(1)) < users:
                found += 1
            else:
                other += 1
    return found, other


def archive_item(ctx: Context, state: ItemState) -> None:
    """Step 8: archive the private and global states of every Flower attempt of a classified item (P6)."""
    cfg, entry = ctx.cfg, state.entry
    item_dir = cfg.repo / state.rel
    run_path = item_dir / "RUN.json"
    run = v2_final._load(run_path)
    log = item_dir / "wrapper.log"
    private_item = cfg.private_root / entry["configuration"] / f"seed{entry['seed']}"
    run_ids = [Path(a["run_dir"]).name for a in _attempts(run, "flower") if a.get("run_dir")]
    report: Dict[str, Any] = {"runs": run_ids}
    if run.get("classification") == "a":
        ok_runs = [Path(a["run_dir"]).name for a in _attempts(run, "flower") if a.get("results_status") == "ok"]
        found, other = _private_count(private_item / ok_runs[-1], ctx.expected_users) if ok_runs else (0, 0)
        report.update({"private_files_expected": ctx.expected_users, "private_files_found": found,
                       "complete": found == ctx.expected_users and other == 0})
        if not report["complete"]:
            say(f"[CHECK] item {state.name}: {found} private states of {ctx.expected_users} users (K13)", log)
    dest_root = (cfg.archive_root / ARCHIVE_SUBDIR / entry["configuration"] / f"seed{entry['seed']}") \
        if cfg.archive_root is not None else None
    if dest_root is None or not cfg.archive_root.is_dir():
        report.update({"action": "kept", "reason": f"archive root {cfg.archive_root} is not there (not mounted?)"})
        say(f"[CHECK] item {state.name}: archive root {cfg.archive_root} is not there; the states stay on this disk", log)
    elif processes_with_marker(QUEUE_MARKER, str(cfg.repo)):
        report.update({"action": "kept", "reason": "a process of this queue is running; a running state is never archived"})
        say(f"[CHECK] item {state.name}: a process of this queue still runs; nothing archived", log)
    else:
        sources: List[Tuple[Path, str]] = []
        try:
            for run_id in run_ids:
                run_dir = item_dir / "flower" / entry["method"] / run_id
                for pattern in STATE_PATTERNS:
                    sources += [(p, f"{run_id}/global/{p.name}") for p in sorted(run_dir.glob(pattern))]
                private = private_item / run_id
                if private.is_dir():
                    sources += [(p, f"{run_id}/private/{p.name}") for p in sorted(private.iterdir())]
        except OSError as error:
            report.update({"action": "archive_failed", "problems": [f"listing the states: {type(error).__name__} "
                                                                    f"errno {error.errno}"]})
            say(f"[CHECK] item {state.name}: the states could not be listed; nothing archived", log)
        else:
            report.update(archive_files(sources, dest_root, dest_root / "MANIFEST.sha256",
                                        say=lambda line: say(f"item {state.name}: {line}", log)))
        if report["action"] == "archived":
            say(f"item {state.name}: {report['files']} state files archived to {dest_root}, manifest verified", log)
    run["private_state"] = report
    _write_json(run_path, run)
    commit_files(ctx, [f"{state.rel}/RUN.json"],
                 f"chore(results): protocol v2 final run {entry['configuration']} seed {entry['seed']} states archived",
                 _item_allowed(state.rel))
    push(ctx)


# ---------------------------------------------------------------------------
# step 10 and the queue
# ---------------------------------------------------------------------------


def _test_files(repo: Path, state: ItemState) -> List[str]:
    item_dir = repo / state.rel
    found: List[str] = []
    for run_dir in _flower_dirs(item_dir, state.entry["method"]) + [item_dir / "lean"] + \
            sorted(item_dir.glob("lean.aborted.*")):
        found += [f"{state.rel}/{(run_dir / n).relative_to(item_dir).as_posix()}"
                  for n in v2_final.TEST_FILES if (run_dir / n).is_file()]
    return found


def final_commit(ctx: Context) -> None:
    """Step 10: every file holding test numbers of both paths and ``RUNS_SHA256.txt`` in one commit."""
    repo = ctx.cfg.repo
    states = [item_state(repo, entry) for entry in ctx.plan["runs"]]
    if not all(s.final for s in states):
        raise QueueStop("K17", "not all fifteen items are classified; the per-user tables stay uncommitted")
    test_files = sorted(f for s in states for f in _test_files(repo, s))
    listed = sorted(set(test_files + [f"{s.rel}/{n}" for s in states for n in ("RUN.json", "CROSSCHECK.json")
                                      if (repo / s.rel / n).is_file()]))
    text = "".join(f"{_sha256_file(repo / rel)}  {rel[len(RUNS_REL) + 1:]}\n" for rel in listed)
    current = (repo / RUNS_SHA256_REL).read_text() if (repo / RUNS_SHA256_REL).is_file() else None
    if current != text:
        v2_final._write_atomic(repo / RUNS_SHA256_REL, text.encode("utf-8"))

    superseded = sorted(_rel(ctx, p) for name in v2_final.TEST_FILES for p in (repo / SUPERSEDED_REL).rglob(name)
                        if p.is_file()) if (repo / SUPERSEDED_REL).is_dir() else []

    def allowed(rel: str) -> bool:
        return rel == RUNS_SHA256_REL or (rel.startswith((RUNS_REL + "/", SUPERSEDED_REL + "/runs/"))
                                          and rel.rsplit("/", 1)[-1] in v2_final.TEST_FILES)

    if commit_files(ctx, test_files + superseded + [RUNS_SHA256_REL], FINAL_MESSAGE, allowed):
        push(ctx)
    say(f"[DONE] {len(states)}/{len(states)} classified")


def run_queue(cfg: QueueConfig) -> int:
    """Step 0, then the items in the order of ``PLAN.json``, then step 10 (README 14.5). Returns the exit code."""
    try:
        ctx, states = step_0(cfg)
    except (Refusal, QueueStop) as error:
        say(f"[CHECK] REFUSED at step 0, nothing run: {error}")
        return 3
    worked = 0
    try:
        for state in states:
            state = item_state(cfg.repo, state.entry)
            if state.final:          # skipped; only an unfinished commit (step 7) or archive (step 8) is done again
                files = [f"{state.rel}/{n}" for n in ("RUN.json", "CROSSCHECK.json") if (cfg.repo / state.rel / n).is_file()]
                if v2_final._not_committed(cfg.repo, files):
                    commit_files(ctx, files, f"chore(results): protocol v2 final run {state.entry['configuration']} "
                                             f"seed {state.entry['seed']} classified", _item_allowed(state.rel))
                    push(ctx)
                if ((state.run or {}).get("private_state") or {}).get("action") != "archived":
                    archive_item(ctx, state)
                continue
            if cfg.max_items is not None and worked >= cfg.max_items:
                say(f"stopping after {worked} item(s) (--max-items, tests only)")
                return 0
            if state.stopped:
                supersede_item(ctx, state)
                state = item_state(cfg.repo, state.entry)
            process_item(ctx, state)
            worked += 1
            archive_item(ctx, item_state(cfg.repo, state.entry))
            done = item_state(cfg.repo, state.entry)
            private = (done.run or {}).get("private_state") or {}
            if done.classification == "a" and private.get("complete") is False:
                raise QueueStop("K13", f"item {done.name}: {private.get('private_files_found')} private states for "
                                       f"{private.get('private_files_expected')} users after a valid run (committed)")
        final_commit(ctx)
    except QueueStop as error:
        say(f"[CHECK] the queue stops: {error}")
        return 1
    return 0


def _interrupt(signum: int, frame: Any) -> None:
    raise Interrupted(f"signal {signum}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line: ``run`` (the queue). Exit codes: 0 done, 1 stopped at an item, 2 crashed, 3 refused, 130 interrupted."""
    parser = argparse.ArgumentParser(prog="v2_final_queue.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the fifteen items of PLAN.json (README 14.5)")
    run.add_argument("--repo", type=Path, default=REPO, help="the checkout with PLAN.json (default: this one)")
    run.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT_DEFAULT,
                     help=f"HDD archive root; must exist (default {ARCHIVE_ROOT_DEFAULT})")
    run.add_argument("--private-root", type=Path, default=None,
                     help="root of the private states (default <repo>/federated-v2/.private_state/final_runs)")
    run.add_argument("--python", default=sys.executable, help="interpreter of the lean runs and gates")
    run.add_argument("--flwr", default=None, help="the flwr command (default: flwr on PATH)")
    run.add_argument("--poll-seconds", type=float, default=5.0)
    run.add_argument("--kill-grace-seconds", type=float, default=60.0,
                     help="seconds between SIGTERM and SIGKILL of a timed-out process group")
    tests = run.add_argument_group("tests only (refused on this tool's own checkout)")
    tests.add_argument("--no-push", action="store_true")
    tests.add_argument("--tuning-commit", default=TUNING_COMMIT)
    tests.add_argument("--gate-command", default=None)
    tests.add_argument("--flower-arg", action="append", default=[])
    tests.add_argument("--expected-users", type=int, default=None)
    tests.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args(argv)
    unregistered = {k: v for k, v in (("no_push", args.no_push), ("tuning_commit", args.tuning_commit),
                                      ("gate_command", args.gate_command), ("flower_arg", args.flower_arg),
                                      ("expected_users", args.expected_users), ("max_items", args.max_items))
                    if v not in (False, None, []) and not (k == "tuning_commit" and v == TUNING_COMMIT)}
    if unregistered and args.repo.resolve() == REPO:
        parser.error(f"{sorted(unregistered)} are for tests only and are refused on the tool's own checkout")
    flwr = args.flwr or shutil.which("flwr") or "flwr"
    private_root = args.private_root or args.repo / "federated-v2" / ".private_state" / "final_runs"
    try:
        cfg = QueueConfig(repo=args.repo, code_root=REPO, archive_root=args.archive_root, private_root=private_root,
                          python=args.python, flwr=flwr, push=not args.no_push, tuning_commit=args.tuning_commit,
                          gate_command=shlex.split(args.gate_command) if args.gate_command else None,
                          flower_extra_args=tuple(args.flower_arg), expected_users=args.expected_users,
                          max_items=args.max_items, poll_seconds=args.poll_seconds,
                          kill_grace_seconds=args.kill_grace_seconds, unregistered_options=unregistered)
    except ValueError as error:
        parser.error(str(error))
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    for sig in previous:
        signal.signal(sig, _interrupt)
    try:
        return run_queue(cfg)
    except KeyboardInterrupt:
        say("[CHECK] interrupted: the running attempts were killed and recorded; start the wrapper again to continue")
        return 130
    except Exception as error:     # never mistaken for a registered stop; the message may hold anything: log only
        log = cfg.repo / RUNS_REL / "queue_crash.log"
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as handle:
                handle.write(f"\n===== {_now()} =====\n{traceback.format_exc()}")
        except OSError:
            pass
        say(f"[CHECK] crashed: {type(error).__name__} (traceback in {RUNS_REL}/queue_crash.log, not shown here); "
            "find the cause before starting the wrapper again")
        return 2
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
