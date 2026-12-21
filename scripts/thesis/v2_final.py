"""Tool of the registered final runs of protocol v2: five configurations x three seeds on the test item.

    python scripts/thesis/v2_final.py plan --selected results/federated_v2/tuning_seed7/runs/SELECTED.json \\
        --table results/federated_v2/tuning_seed7/runs/TUNING_TABLE.csv --registration <REG> \\
        --out results/federated_v2/final_runs/PLAN.json
    python scripts/thesis/v2_final.py crosscheck --flower <R>/flower/<method>/<run_id> --lean <R>/lean \\
        --out <R>/CROSSCHECK.json
    python scripts/thesis/v2_final.py analyse --plan results/federated_v2/final_runs/PLAN.json \\
        --runs results/federated_v2/final_runs/runs --out results/federated_v2/final_runs/analysis

Implements ``results/federated_v2/final_runs/README.md`` v1.1 (section 14.1, P1, P4 and P5).

``plan`` copies ``selected.<configuration>.settings`` and ``.item_aggregation`` of the committed
``SELECTED.json`` mechanically into the fifteen items of README section 4, with the Flower run
configuration and the lean command of section 3, the flags of the tuning and the expected time of
section 12. It refuses a selection that is not committed in HEAD, lacks a configuration or has an
unknown one, and a registration commit ``REG`` that has the tuning table as an ancestor, is not an
ancestor of HEAD, has other README sections 5-9 than HEAD, or is not on
``origin/registration/v2-final-runs`` (K0). The output holds no timestamp: built twice, it is the
same file byte for byte (K2).

``crosscheck`` runs ``v2_equivalence_gate.compare`` on the Flower and the lean run of one item and
writes ``CROSSCHECK.json`` with the sha256 of both per-user tables (K12). It holds no test number.

``analyse`` reads ``RUN.json`` first and refuses to read any file that holds a test number until the
fifteen items are classified and those files are committed, all in one commit, with no test key in a
``RUN.json`` / ``CROSSCHECK.json`` and no tracked log (K17); README sections 5-9 at item 1's REG_RUN must
be those of the plan (K0) and the running tool must be the one committed there (K16). It then checks the
classification against the runs (K6), re-runs ``compare`` on the committed files (K12), the configuration
of every run (K5), the per-user tables (K7), the bundle (K8) and ItemPop (K14), and only then computes the
tables of README section 11. Every refusal writes nothing and prints no number.

Exit codes: 0 done; 1 ``crosscheck`` found the two runs not identical; 3 a registered check refused.

Codes in ``COMPARISONS.csv`` and ``ANALYSIS.json`` (README section 7 -> code): "được ủng hộ" =
``supported``, "bị bác bỏ" = ``refuted``, "PFedRec cao hơn / thấp hơn" = ``pfedrec_higher`` /
``pfedrec_lower``, "trên / thấp hơn ItemPop" = ``above_itempop`` / ``below_itempop``, "không kết luận" =
``inconclusive``, "không hợp lệ" = ``invalid``; H1 overall: "không được ủng hộ — Adaptive phân kỳ" =
``not_supported_adaptive_diverged``, "không phân định" = ``undecided``. Predictions: "Đúng" = ``true``,
"Sai" = ``false``, "Không phân biệt" = ``indistinguishable``. Descriptive rows have no verdict.

``RUN.json`` as read here (written by the wrapper, README P3): ``configuration``, ``seed``, ``index``,
``reg_run``, ``classification`` (one letter ``a``..``f``), ``lean_substituted`` (true only with ``c``),
``crosscheck_identical``, and ``attempts`` with ``path`` (``flower`` / ``lean``), ``results_status`` (the
``status`` of the run's ``results.json``, null when there is none) and ``run_dir``. An item is classified
when its letter is ``a`` or ``b``, or ``c`` with the lean substitution. No key of ``RUN.json`` may contain
``test`` (K17).

Readings of README v1.1 where it is ambiguous or not implementable as written (line numbers of the
README; each was reported to the coordinator):

1. K5 (l.618) needs the ``hp_*`` of the selected ``TUNING_TABLE.csv`` row, but ``analyse`` takes no table
   (l.807, l.890) and the PLAN schema (l.684) has no field for it. ``plan`` adds per item
   ``tuning_hparams``, ``tuning_point`` and ``difference_to_itempop`` (the last asked for by l.194), and at
   top level ``table_file``, ``table_sha256``, ``selected_added_commit`` (S_ADD, l.608) and
   ``readme_rules_sha256`` (reading 5).
2. ``selected_commit`` (l.684) is not defined: the last commit that changed ``SELECTED.json``; S_ADD, the
   first commit that added it, is ``selected_added_commit``.
3. The lean command (l.271-273) holds ``<repo>``, environment variables and ``timeout <T>``. PLAN keeps
   the literal ``<repo>`` (machine-independent, so that the K2 rebuild of l.615 is byte-identical on any
   machine) and stores the command from ``python -m`` on; ``flower_run_config`` is the ``--run-config``
   value of l.262 without the outer quotes. The wrapper adds the environment, the timeout and its
   interpreter.
4. T (l.265, l.702-703): ``timeout_seconds = max(86400, ceil(3 x wall_clock_seconds x 883 / 505))``;
   ``expected_minutes`` is rounded to 0.1.
5. K0 (l.613) in ``plan``: (a) S_ADD is not an ancestor of REG, REG is an ancestor of HEAD, and README
   sections 5-9 (from the line starting ``## 5.`` up to the line starting ``## 10.``) are the same at REG
   and HEAD - their sha256 is ``readme_rules_sha256``, which ``analyse`` re-checks at item 1's REG_RUN and
   at the HEAD it runs at (a rule edited later in a commit that touches no bound path is refused too);
   the check of every commit that changed sections 5-9 follows by transitivity; (b) REG is an ancestor of
   the local ``origin/registration/v2-final-runs`` (fetch it first). Push times, "no rebase" and "REG is an
   ancestor of REG_RUN" (wrapper step 0, l.858-861) are not checked here.
6. "failed_conditions in the direction of d-bar" (l.427) is undefined for d-bar = 0: a condition is
   listed only if it fails in both directions.
7. ``label`` of MAIN_TABLE: l.694 says "lean (hạ tầng)" or empty, section 7.7 (l.471-475) asks for the
   divergence: ``lean (hạ tầng): seed S``, ``phân kỳ ở seed S (vòng r)`` and ``trên < 3 seed``, joined by
   "; ".
8. The value format of ``RUN.json`` (l.687; classification table l.290-299) is not given: the paragraph
   above is the contract this tool reads.
9. K6 (l.619) and K12 (l.625) are the analyst's and the wrapper's checks; ``analyse`` enforces them because
   the classification decides which per-user table is analysed: (a) exactly one Flower ``results.json``
   with status ``ok``, named by the successful attempt's ``run_dir``, lean ``ok``, CROSSCHECK identical and
   ``compare`` re-run identical; (b) lean ``invalid_nonfinite`` and every Flower results file
   ``invalid_nonfinite``; lean substitution: lean ``ok``, no Flower results file, exactly three aborted
   Flower attempts; at most three attempts per path.
10. Encodings not given (l.489-553, l.695): the verdict codes above; ``binding`` is ``yes``, ``reported``
    (H2 by group) or ``no``; descriptive rows (``binding = no``) have no verdict.
11. A configuration without three valid seeds in F2, F4 and F7: the general rule of l.639 ("Không phân
    biệt") takes precedence over "Sai if at least one is reversed" (l.654, l.656, l.659); only F6 (l.658)
    states an exception.
12. LEARNING_CURVES (l.697, l.666-669): valid items only (a diverged run has fewer than 100 rounds);
    ``n``, the in-loop scores and ItemPop only at scored rounds. ItemPop rows of MAIN_TABLE (l.694): empty
    ``valid_seeds``, three equal values, sd 0.
13. ``analyse --bundle`` / ``--unpinned`` are for tests only (K14, l.627): with ``--unpinned`` K14 is not
    applicable and the population comes from the given bundle; ``--unpinned`` on the pinned bundle is
    refused.
14. K16 (l.629) records hashes; ``analyse`` also refuses unless ``v2_final.py`` and ``gate_stats.py`` exist
    at item 1's REG_RUN and are the running files (run the tool of REG_RUN, l.890-891).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for _entry in (REPO / "scripts" / "foundation", REPO / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from fedrec_foundation.v2.bundle import EXPECTED_CONTRACT_SHA256, BundleV2, load_bundle_v2  # noqa: E402
from fedrec_foundation.v2.itempop import itempop_ranks  # noqa: E402
from fedrec_foundation.v2.lean_run import parse_overrides  # noqa: E402
from fedrec_foundation.v2.ranking import PER_USER_COLUMNS, per_user_frame, summarise  # noqa: E402
from thesis import gate_stats  # noqa: E402
from thesis import v2_equivalence_gate  # noqa: E402
from thesis.v2_tuning import _format, _sha256  # noqa: E402

# ---------------------------------------------------------------------------
# Registered constants (README sections 2-8). Not command-line knobs.
# ---------------------------------------------------------------------------

FINAL_ROOT = "results/federated_v2/final_runs"
README_REL = f"{FINAL_ROOT}/README.md"
TOOL_REL = "scripts/thesis/v2_final.py"
GATE_STATS_REL = "scripts/thesis/gate_stats.py"
TUNING_REGISTERED_COMMIT = "5a91cac64f4bc2a3af7cdf4bfba4ca2801709d1f"
REGISTRATION_BRANCH = "origin/registration/v2-final-runs"
RULES_START, RULES_END = "## 5.", "## 10."   # README sections 5-9: scoring, statistics, rules, checks, predictions

CONFIGURATIONS: Tuple[str, ...] = ("baseline", "personalized", "pfedrec", "adaptive_sum", "adaptive_module")
METHOD_OF: Dict[str, str] = {"baseline": "baseline", "personalized": "personalized", "pfedrec": "pfedrec",
                             "adaptive_sum": "adaptive", "adaptive_module": "adaptive"}
SEEDS: Tuple[int, ...] = (42, 43, 44)
SETTING_KEYS: Dict[str, Tuple[str, ...]] = {
    "baseline": ("local_epochs", "lr"),
    "personalized": ("local_epochs", "lr"),
    "pfedrec": ("local_epochs", "lr", "lr_eta"),
    "adaptive_sum": ("fusion_init", "local_epochs", "lr"),
    "adaptive_module": ("fusion_init", "local_epochs", "lr"),
}
FUSION_INIT: Dict[str, str] = {"adaptive_sum": "sum", "adaptive_module": "module"}
WEIGHT_POLICY: Dict[str, str] = {"baseline": "num_positives", "personalized": "num_positives",
                                 "pfedrec": "uniform", "adaptive": "num_positives"}

ROUNDS = 100
FRACTION_TRAIN = 0.1
EVAL_EVERY = 5
MESSAGE_TIMEOUT = 1800
WANDB_PROJECT = "federated-cf-protocol-v2"
WANDB_ENTITY = "vinh-federated-learning"
FLOWER_OVER_LEAN = 883.0 / 505.0          # README section 12 (E8)
MIN_TIMEOUT_SECONDS = 24 * 3600           # T = max(24 h, 3 x the expected time)
MIN_REPEATS = 5                           # K12: users trained more than once
MAX_ATTEMPTS = 3                          # README section 3, (c)/(e)/(f)

GROUPS: Tuple[str, ...] = ("sparse", "medium", "dense")
SCOPES: Tuple[str, ...] = ("all",) + GROUPS
METRICS: Tuple[str, ...] = ("ndcg10", "hr10", "mrr")
TARGETS: Tuple[str, ...] = ("test", "valid")
REGISTERED_USERS = 6040
REGISTERED_GROUP_SIZES: Dict[str, int] = {"sparse": 809, "medium": 2322, "dense": 2909}
# K14: (summary key, declared value, digits it is rounded to)
ITEMPOP_REGISTERED: Tuple[Tuple[str, float, int], ...] = (
    ("test_ndcg10", 0.2397, 4), ("test_hr10", 0.4444, 4), ("valid_ndcg10", 0.24960448, 8), ("valid_hr10", 0.461093, 6),
)

P_LEVEL = 0.05
Z_95 = 1.96
WORDING_MARGIN = 0.01                     # README 7.8: wording only, never the verdict
PREDICTION_MARGIN = 0.001                 # README section 9
TEST_FILES: Tuple[str, ...] = ("results.json", "per_user.csv", "per_user.csv.meta.json")
CLASSIFICATIONS: Tuple[str, ...] = ("a", "b", "c", "d", "e", "f")

MAIN_COLUMNS: Tuple[str, ...] = (
    "configuration", "method", "target", "group", "metric", "n_users", "valid_seeds", "value_seed42",
    "value_seed43", "value_seed44", "mean_over_seeds", "sd_over_seeds", "label")
COMPARISON_COLUMNS: Tuple[str, ...] = (
    "family", "comparison", "a", "b", "group", "n", "binding", "sided", "mean_diff_ndcg", "se_user", "s_d",
    "ci95_bind_low", "ci95_bind_high", "ci95_boot_ndcg_low", "ci95_boot_ndcg_high", "mean_diff_hr",
    "ci95_boot_hr_low", "ci95_boot_hr_high", "mean_diff_mrr", "ci95_boot_mrr_low", "ci95_boot_mrr_high",
    "n_nonzero", "w_plus", "w_minus", "rank_biserial_r", "p_greater", "p_less", "p_two_sided", "p_pratt_greater",
    "holm_family_size", "holm_greater", "holm_less", "holm_two_sided", "d_seed42", "d_seed43", "d_seed44",
    "t_over_seeds", "p_t_over_seeds", "failed_conditions", "within_margin", "verdict")
CURVE_COLUMNS: Tuple[str, ...] = (
    "configuration", "seed", "round", "train_loss", "n", "valid_ndcg10", "valid_hr10",
    "itempop_valid_ndcg10", "itempop_valid_hr10")

# Holm families (README section 6): family -> (size, sidedness of p). Only these rows get a verdict.
HOLM_FAMILIES: Dict[str, Tuple[int, str]] = {
    "H1": (6, "one"), "H2": (1, "one"), "H2_group": (3, "one"), "placement": (2, "two"),
    "floor_all": (5, "two"), "floor_sparse": (5, "two"),
}
VERDICT_WORDS: Dict[str, Tuple[str, str]] = {
    "H1": ("supported", "refuted"), "H2": ("supported", "refuted"), "H2_group": ("supported", "refuted"),
    "placement": ("pfedrec_higher", "pfedrec_lower"),
    "floor_all": ("above_itempop", "below_itempop"), "floor_sparse": ("above_itempop", "below_itempop"),
}


class Refused(RuntimeError):
    """A registered check failed; the command writes nothing (README section 8).

    Parameters
    ----------
    check : str
        The check of README section 8 (``K0`` ... ``K17``).
    message : str
        What failed. Never holds a test-item number.
    """

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check = check


# ---------------------------------------------------------------------------
# Small helpers: git, files
# ---------------------------------------------------------------------------


def _run_git(repo: Path, args: Sequence[str]) -> "subprocess.CompletedProcess[bytes]":
    return subprocess.run(["git", "--literal-pathspecs", *args], cwd=str(repo), capture_output=True)


def _git(repo: Path, *args: str) -> str:
    done = _run_git(repo, args)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} ... failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout.decode()


def _repo_root(path: Path, check: str) -> Path:
    start = path if path.is_dir() else path.parent
    done = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(start), capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(check, f"{path} is not inside a git checkout; what was committed cannot be checked")
    return Path(done.stdout.strip()).resolve()


def _relative(repo: Path, path: Path, check: str) -> str:
    try:
        return Path(path).resolve().relative_to(repo).as_posix()
    except ValueError:
        raise Refused(check, f"{path} is outside the repository {repo}") from None


def _commit(repo: Path, revision: str) -> Optional[str]:
    done = _run_git(repo, ["rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"])
    return done.stdout.decode().strip() if done.returncode == 0 else None


def _is_ancestor(repo: Path, older: str, newer: str) -> bool:
    done = _run_git(repo, ["merge-base", "--is-ancestor", older, newer])
    if done.returncode not in (0, 1):
        raise RuntimeError(f"git merge-base failed: {done.stderr.decode(errors='replace').strip()}")
    return done.returncode == 0


def _committed_as_on_disk(repo: Path, rel: str, path: Path) -> bool:
    done = _run_git(repo, ["show", f"HEAD:{rel}"])
    return done.returncode == 0 and done.stdout == Path(path).read_bytes()


def _not_committed(repo: Path, rels: Sequence[str]) -> List[str]:
    """The paths among ``rels`` that git does not track or that differ from HEAD (staged or not)."""
    if not rels:
        return []
    tracked = set(_git(repo, "ls-files", "-z", "--", *rels).split("\0"))
    status = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all", "--", *rels)
    changed = {entry[3:] for entry in status.split("\0") if len(entry) > 3}
    return [rel for rel in rels if rel not in tracked or rel in changed]


def _blob_sha256(repo: Path, commit: Optional[str], rel: str) -> Optional[str]:
    if not commit:
        return None
    done = _run_git(repo, ["show", f"{commit}:{rel}"])
    return hashlib.sha256(done.stdout).hexdigest() if done.returncode == 0 else None


def readme_rules(text: str) -> str:
    """README sections 5-9: from the line starting ``## 5.`` up to, not including, the line starting ``## 10.``.

    Raises
    ------
    ValueError
        If either heading is missing.
    """
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.startswith(RULES_START)), None)
    end = next((i for i, line in enumerate(lines) if start is not None and i > start and line.startswith(RULES_END)), None)
    if start is None or end is None:
        raise ValueError(f"the README has no '{RULES_START}' ... '{RULES_END}' headings")
    return "".join(lines[start:end])


def _rules_sha256_at(repo: Path, commit: str, check: str) -> str:
    """sha256 of README sections 5-9 as committed at ``commit``."""
    done = _run_git(repo, ["show", f"{commit}:{README_REL}"])
    if done.returncode != 0:
        raise Refused(check, f"{README_REL} does not exist at {commit}")
    try:
        rules = readme_rules(done.stdout.decode("utf-8"))
    except ValueError as error:
        raise Refused(check, f"{README_REL} at {commit}: {error}") from None
    return hashlib.sha256(rules.encode("utf-8")).hexdigest()


def _added_in(repo: Path, rels: Sequence[str]) -> Dict[str, List[str]]:
    """The commit that last added each path (git history of HEAD), grouped by commit."""
    if not rels:
        return {}
    log = _git(repo, "-c", "core.quotepath=off", "log", "--diff-filter=A", "--format=commit %H", "--name-only",
               "--", *rels)
    latest: Dict[str, str] = {}
    commit: Optional[str] = None
    for line in log.splitlines():
        if line.startswith("commit "):
            commit = line[len("commit "):].strip()
        elif line.strip() and commit is not None and line not in latest:
            latest[line] = commit
    grouped: Dict[str, List[str]] = {}
    for rel in rels:
        grouped.setdefault(latest.get(rel, "never added"), []).append(rel)
    return grouped


def _write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, str(path))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _clean(value: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, NaN and infinity to None."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _json_bytes(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(_clean(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _load(path: Path) -> Dict[str, Any]:
    with open(path, "r") as handle:
        return json.load(handle)


def _same_value(value: Any, text: Any) -> bool:
    """A recorded hyper-parameter against the text of the tuning table; numbers compare as numbers."""
    left, right = _format(value), str(text)
    if left == right:
        return True
    try:
        return float(left) == float(right)
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# plan (P1)
# ---------------------------------------------------------------------------


@dataclass
class PlanConfig:
    """Inputs of ``plan`` (README P1, K0, K2).

    Attributes
    ----------
    selected : Path
        The committed ``SELECTED.json`` of the tuning.
    table : Path
        The committed ``TUNING_TABLE.csv`` of the tuning (wall-clock time and every ``hp_*`` of the
        selected rows).
    registration : str
        ``REG``: the commit of the README version in force when item 1 starts.
    out : Path
        Destination ``PLAN.json``.
    registration_branch : str
        The remote-tracking branch that must hold ``REG`` (K0 b).
    """

    selected: Path
    table: Path
    registration: str
    out: Path
    registration_branch: str = REGISTRATION_BRANCH

    def __post_init__(self) -> None:
        self.selected, self.table, self.out = Path(self.selected), Path(self.table), Path(self.out)
        for name in ("selected", "table"):
            if not getattr(self, name).is_file():
                raise FileNotFoundError(f"--{name}: {getattr(self, name)} does not exist")
        if not str(self.registration).strip():
            raise ValueError("--registration must name a commit")


def _plan_configuration(name: str, entry: Dict[str, Any], table: pd.DataFrame) -> Dict[str, Any]:
    """Check one ``selected.<configuration>`` against README section 2.3 and its tuning row."""
    settings = entry.get("settings")
    if not isinstance(settings, dict) or tuple(settings) != SETTING_KEYS[name]:
        raise Refused("K2", f"{name}: settings {list(settings or {})} are not the registered keys "
                            f"{list(SETTING_KEYS[name])} (README 2.3)")
    if name in FUSION_INIT and settings["fusion_init"] != FUSION_INIT[name]:
        raise Refused("K2", f"{name}: fusion_init is {settings['fusion_init']!r}, README 2.3 registers "
                            f"{FUSION_INIT[name]!r}")
    aggregation = entry.get("item_aggregation")
    if aggregation not in ("mean", "rowwise"):
        raise Refused("K2", f"{name}: unknown item_aggregation {aggregation!r}")
    rows = table[(table["configuration"] == name) & (table["point"] == str(entry.get("point")))]
    if len(rows) != 1:
        raise Refused("K2", f"{name}: the selected point {entry.get('point')!r} is not one row of the tuning table")
    row = rows.iloc[0]
    if row["method"] != METHOD_OF[name] or row["status"] != "ok" or row["item_aggregation"] != aggregation:
        raise Refused("K2", f"{name}: the tuning row of {entry.get('point')!r} has method {row['method']!r}, "
                            f"status {row['status']!r}, aggregation {row['item_aggregation']!r}")
    tuning_hparams = {column[3:]: str(row[column]) for column in table.columns
                      if column.startswith("hp_") and str(row[column]) != ""}
    for key, value in settings.items():
        if key not in tuning_hparams or not _same_value(value, tuning_hparams[key]):
            raise Refused("K2", f"{name}: setting {key}={value!r} is not the tuning row's {tuning_hparams.get(key)!r}")
    try:
        wall = float(row["wall_clock_seconds"])
    except ValueError:
        wall = float("nan")
    if not (math.isfinite(wall) and wall > 0):
        raise Refused("K2", f"{name}: the tuning row has no wall-clock time")
    hparams = " ".join(f"{key}={_format(value)}" for key, value in settings.items())
    if parse_overrides(hparams.split()) != settings:
        raise Refused("K2", f"{name}: the hyper-parameter string {hparams!r} does not parse back to the settings")
    return {"settings": settings, "item_aggregation": aggregation, "hparams": hparams, "wall": wall,
            "tuning_hparams": tuning_hparams, "point": str(entry["point"]),
            "flags": {"edge": entry.get("edge"), "axes": entry.get("axes"), "above_itempop": entry.get("above_itempop")},
            "difference_to_itempop": entry.get("difference_to_itempop")}


def flower_run_config(configuration: str, seed: int, item_aggregation: str, hparams: str) -> str:
    """The ``--run-config`` of one Flower run (README section 3)."""
    return (f'method="{METHOD_OF[configuration]}" run-seed={seed} num-server-rounds={ROUNDS} '
            f'fraction-train={FRACTION_TRAIN} eval-every={EVAL_EVERY} weight-policy="" '
            f'item-aggregation="{item_aggregation}" targets="both" save-states="all" hparams="{hparams}" '
            f'torch-threads=1 run-label="final_runs/{configuration}/seed{seed}" unpinned=false '
            f'message-timeout={MESSAGE_TIMEOUT} wandb-enabled=true wandb-project="{WANDB_PROJECT}" '
            f'wandb-entity="{WANDB_ENTITY}"')


def lean_command(configuration: str, seed: int, item_aggregation: str, settings: Dict[str, Any]) -> str:
    """The lean command of one item (README section 3); ``<repo>`` is replaced by the wrapper."""
    parts = ["python", "-m", "fedrec_foundation.v2.lean_run", "--method", METHOD_OF[configuration],
             "--seed", str(seed), "--rounds", str(ROUNDS), "--fraction-train", str(FRACTION_TRAIN),
             "--eval-every", str(EVAL_EVERY), "--item-aggregation", item_aggregation, "--targets", "both",
             "--save-states", "none", "--threads", "1",
             "--out", f"<repo>/{FINAL_ROOT}/runs/{configuration}/seed{seed}/lean"]
    for key, value in settings.items():
        parts += ["--set", f"{key}={_format(value)}"]
    return " ".join(parts)


def build_plan(cfg: PlanConfig) -> Dict[str, Any]:
    """Build the content of ``PLAN.json`` (README P1, section 11).

    Raises
    ------
    Refused
        K2 if ``SELECTED.json`` or the tuning table is not committed in HEAD as it is on disk, lacks a
        registered configuration, has an unknown one, or disagrees with its tuning row; K0 if ``REG`` is
        not a commit holding the README, has the commit that added ``SELECTED.json`` as an ancestor, or
        is not on the registration branch.
    """
    repo = _repo_root(cfg.selected, "K2")
    selected_rel = _relative(repo, cfg.selected, "K2")
    table_rel = _relative(repo, cfg.table, "K2")
    for rel, path in ((selected_rel, cfg.selected), (table_rel, cfg.table)):
        if not _committed_as_on_disk(repo, rel, path):
            raise Refused("K2", f"{rel} is not committed in HEAD as it is on disk")

    reg = _commit(repo, str(cfg.registration))
    if reg is None:
        raise Refused("K0", f"--registration {cfg.registration!r} is not a commit of this repository")
    if _run_git(repo, ["cat-file", "-e", f"{reg}:{README_REL}"]).returncode != 0:
        raise Refused("K0", f"{README_REL} does not exist at {reg}")
    head = _commit(repo, "HEAD")
    if head is None or not _is_ancestor(repo, reg, head):
        raise Refused("K0", f"REG ({reg}) is not an ancestor of HEAD ({head})")
    rules_sha256 = _rules_sha256_at(repo, reg, "K0")
    if _rules_sha256_at(repo, head, "K0") != rules_sha256:
        raise Refused("K0", f"README sections 5-9 at HEAD differ from REG ({reg}): a rule changed after the "
                            "registration (README 7.12); register a new version instead")
    added = _git(repo, "log", "--reverse", "--diff-filter=A", "--format=%H", "--", selected_rel).split()
    if not added:
        raise Refused("K2", f"no commit adds {selected_rel}")
    s_add = added[0]
    if _is_ancestor(repo, s_add, reg):
        raise Refused("K0", f"the commit that added the tuning table ({s_add}) is an ancestor of REG ({reg}): "
                            "the registration was written after the table (README 7.12)")
    branch = _commit(repo, cfg.registration_branch)
    if branch is None:
        raise Refused("K0", f"{cfg.registration_branch} does not exist here (fetch it first)")
    if not _is_ancestor(repo, reg, branch):
        raise Refused("K0", f"REG ({reg}) is not on {cfg.registration_branch}")
    selected_commit = _git(repo, "log", "-1", "--format=%H", "--", selected_rel).strip()

    selection = _load(cfg.selected)
    entries = selection.get("selected") or {}
    missing = [name for name in CONFIGURATIONS if name not in entries]
    unknown = [name for name in entries if name not in CONFIGURATIONS]
    if missing or unknown:
        raise Refused("K2", f"SELECTED.json must hold exactly {list(CONFIGURATIONS)}: missing {missing}, unknown {unknown}")
    table = pd.read_csv(cfg.table, dtype=str, keep_default_na=False)
    chosen = {name: _plan_configuration(name, entries[name], table) for name in CONFIGURATIONS}

    runs: List[Dict[str, Any]] = []
    for seed in SEEDS:                                    # README section 4: every configuration at 42, then 43, 44
        for name in CONFIGURATIONS:
            info = chosen[name]
            flower_seconds = info["wall"] * FLOWER_OVER_LEAN
            runs.append({
                "index": len(runs) + 1, "configuration": name, "method": METHOD_OF[name], "seed": seed,
                "item_aggregation": info["item_aggregation"], "settings": info["settings"], "hparams": info["hparams"],
                "flags": info["flags"],
                "flower_run_config": flower_run_config(name, seed, info["item_aggregation"], info["hparams"]),
                "lean_command": lean_command(name, seed, info["item_aggregation"], info["settings"]),
                "results_dir": f"{FINAL_ROOT}/runs/{name}/seed{seed}",
                "tuning_wall_clock_seconds": info["wall"],
                "expected_minutes": round(flower_seconds / 60.0, 1),
                "timeout_seconds": max(MIN_TIMEOUT_SECONDS, int(math.ceil(3.0 * flower_seconds))),
                "tuning_point": info["point"], "difference_to_itempop": info["difference_to_itempop"],
                "tuning_hparams": info["tuning_hparams"],
            })
    return {
        "registration_commit": reg, "readme_rules_sha256": rules_sha256,
        "selected_file": selected_rel, "selected_sha256": _sha256(cfg.selected),
        "selected_commit": selected_commit, "selected_added_commit": s_add,
        "table_file": table_rel, "table_sha256": _sha256(cfg.table),
        "tuning_registered_commit": TUNING_REGISTERED_COMMIT,
        "itempop_valid": selection.get("itempop"), "runs": runs,
        "extension_sides": selection.get("extension_sides"), "selection_on_edge": selection.get("selection_on_edge"),
    }


# ---------------------------------------------------------------------------
# crosscheck (P4)
# ---------------------------------------------------------------------------


@dataclass
class CrosscheckConfig:
    """Inputs of ``crosscheck`` (README P4, K12).

    Attributes
    ----------
    flower, lean : Path
        The run directory of the Flower run and of the lean run of one item.
    out : Path
        Destination ``CROSSCHECK.json``.
    min_repeats : int
        Users that must have trained more than once (registered: 5).
    """

    flower: Path
    lean: Path
    out: Path
    min_repeats: int = MIN_REPEATS

    def __post_init__(self) -> None:
        self.flower, self.lean, self.out = Path(self.flower), Path(self.lean), Path(self.out)
        if self.min_repeats < 1:
            raise ValueError(f"min_repeats must be at least 1, got {self.min_repeats}")


def _keys_with_test(value: Any) -> List[str]:
    found: List[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if "test" in str(key):
                found.append(str(key))
            found.extend(_keys_with_test(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_keys_with_test(item))
    return found


def crosscheck(cfg: CrosscheckConfig) -> Dict[str, Any]:
    """Compare the two runs of one item and write ``CROSSCHECK.json`` (no test number in it).

    Returns
    -------
    Dict[str, Any]
        The output of ``v2_equivalence_gate.compare`` plus ``missing_results`` and the sha256 of the two
        per-user tables. ``identical`` is False when a ``results.json`` is missing.
    """
    missing = [str(d) for d in (cfg.flower, cfg.lean) if not (d / "results.json").is_file()]
    if missing:
        report: Dict[str, Any] = {"lean_dir": str(cfg.lean), "flower_dir": str(cfg.flower), "identical": False}
    else:
        report = v2_equivalence_gate.compare(cfg.lean, cfg.flower, cfg.min_repeats)
    report["missing_results"] = missing
    report["per_user_csv_sha256"] = {
        name: _sha256(d / "per_user.csv") if (d / "per_user.csv").is_file() else None
        for name, d in (("flower", cfg.flower), ("lean", cfg.lean))}
    leaked = _keys_with_test(report)
    if leaked:
        raise RuntimeError(f"CROSSCHECK.json would hold test keys {leaked}; nothing written")
    _write_atomic(cfg.out, _json_bytes(report))
    return report


# ---------------------------------------------------------------------------
# analyse (P5): statistics on arrays (README sections 5-7)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComparisonSpec:
    """One row of ``COMPARISONS.csv``: A - B on a user group, in a family."""

    family: str
    a: str
    b: str
    group: str
    binding: str      # "yes" (binding verdict), "reported" (verdict reported, H2 by group), "no" (descriptive)
    sided: str        # "one" or "two"


def comparison_specs() -> List[ComparisonSpec]:
    """Every comparison of README section 6, in the order of the ``RESULT.md`` tables."""
    specs: List[ComparisonSpec] = []
    rivals = ("baseline", "personalized", "pfedrec")
    specs += [ComparisonSpec("H1", "adaptive_sum", b, g, "yes", "one") for b in rivals for g in ("all", "sparse")]
    specs += [ComparisonSpec("H1", "adaptive_sum", b, g, "no", "one") for b in rivals for g in ("medium", "dense")]
    specs.append(ComparisonSpec("H2", "personalized", "baseline", "all", "yes", "one"))
    specs += [ComparisonSpec("H2_group", "personalized", "baseline", g, "reported", "one") for g in GROUPS]
    specs += [ComparisonSpec("placement", "pfedrec", b, "all", "yes", "two") for b in ("personalized", "baseline")]
    specs += [ComparisonSpec("placement_group", "pfedrec", b, g, "no", "two")
              for b in ("personalized", "baseline") for g in GROUPS]
    specs += [ComparisonSpec("floor_all", c, "itempop", "all", "yes", "two") for c in CONFIGURATIONS]
    specs += [ComparisonSpec("floor_sparse", c, "itempop", "sparse", "yes", "two") for c in CONFIGURATIONS]
    specs += [ComparisonSpec("floor_group", c, "itempop", g, "no", "two") for c in CONFIGURATIONS for g in ("medium", "dense")]
    specs += [ComparisonSpec("descriptive", "adaptive_sum", "adaptive_module", g, "no", "two") for g in SCOPES]
    return specs


def _seed_mean(values: np.ndarray) -> np.ndarray:
    """s(m, u) = [n_42(m, u) + n_43(m, u) + n_44(m, u)] / 3 (README section 1).

    The three values are added in sorted order, so that two methods whose per-seed values of a user are
    the same three numbers in another order get bit-identical means (a difference of exactly 0, which the
    Wilcoxon zero rule drops) instead of float noise of about 1e-17.
    """
    array = np.sort(np.asarray(values, dtype=np.float64), axis=0)
    return (array[0] + array[1] + array[2]) / 3.0


def _t_over_seeds(per_seed: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """Paired t on the three per-seed differences, 2 degrees of freedom, two-sided p (descriptive only)."""
    from scipy.stats import t as student

    sd = float(np.std(per_seed, ddof=1))
    if not sd > 0:
        return None, None
    t = float(np.mean(per_seed) / (sd / math.sqrt(len(per_seed))))
    return t, float(2.0 * student.sf(abs(t), df=len(per_seed) - 1))


def paired_quantities(a: Dict[str, np.ndarray], x: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """The README section 6 quantities of one comparison A - X on one user group.

    Parameters
    ----------
    a, x : Dict[str, numpy.ndarray]
        ``{"ndcg10", "hr10", "mrr"}`` -> per-seed per-user scores, shape ``(3, n)``, seeds 42, 43, 44.

    Returns
    -------
    Dict[str, Any]
        ``mean_diff_ndcg`` (d-bar), ``se_user`` = sd(d, ddof 1) / sqrt(n), ``s_d`` = sd(D_42, D_43, D_44;
        ddof 1), the binding interval d-bar +- 1.96 sqrt(se_user^2 + s_d^2 / 3), the per-user bootstrap
        intervals (descriptive), the Wilcoxon block (``gate_stats.wilcoxon_block`` on d, and on -d for
        ``p_less``), the per-seed differences and the t over seeds (descriptive).
    """
    d = _seed_mean(a["ndcg10"]) - _seed_mean(x["ndcg10"])
    d_hr = _seed_mean(a["hr10"]) - _seed_mean(x["hr10"])
    d_mrr = _seed_mean(a["mrr"]) - _seed_mean(x["mrr"])
    n = int(d.size)
    mean = float(d.mean())
    se_user = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    a_ndcg, x_ndcg = np.asarray(a["ndcg10"], dtype=np.float64), np.asarray(x["ndcg10"], dtype=np.float64)
    per_seed = [float((a_ndcg[k] - x_ndcg[k]).mean()) for k in range(len(SEEDS))]
    s_d = float(np.std(per_seed, ddof=1))
    half = Z_95 * math.sqrt(se_user ** 2 + s_d ** 2 / 3.0)
    forward = gate_stats.wilcoxon_block(d)
    backward = gate_stats.wilcoxon_block(-d)
    boot = gate_stats.paired_bootstrap_ci(d, d_hr)
    boot_mrr = gate_stats.paired_bootstrap_ci(d_mrr, d_hr)
    ci_ndcg = boot.get("ci95_ndcg") or [None, None]
    ci_hr = boot.get("ci95_hr") or [None, None]
    ci_mrr = boot_mrr.get("ci95_ndcg") or [None, None]
    t, p_t = _t_over_seeds(per_seed)
    return {
        "n": n, "mean_diff_ndcg": mean, "se_user": se_user, "s_d": s_d,
        "ci95_bind_low": mean - half, "ci95_bind_high": mean + half,
        "ci95_boot_ndcg_low": ci_ndcg[0], "ci95_boot_ndcg_high": ci_ndcg[1],
        "mean_diff_hr": float(d_hr.mean()), "ci95_boot_hr_low": ci_hr[0], "ci95_boot_hr_high": ci_hr[1],
        "mean_diff_mrr": float(d_mrr.mean()), "ci95_boot_mrr_low": ci_mrr[0], "ci95_boot_mrr_high": ci_mrr[1],
        "n_nonzero": forward["n_nonzero"], "w_plus": forward["w_plus"], "w_minus": forward["w_minus"],
        "rank_biserial_r": forward["rank_biserial_r"],
        "p_greater": forward["p_one_sided"], "p_less": backward["p_one_sided"],
        "p_two_sided": forward["p_two_sided"], "p_pratt_greater": forward["p_pratt_one_sided"],
        "d_seed42": per_seed[0], "d_seed43": per_seed[1], "d_seed44": per_seed[2],
        "t_over_seeds": t, "p_t_over_seeds": p_t,
    }


def decide(p_plus: float, p_minus: float, low: float, high: float, per_seed: Sequence[float],
           mean: float) -> Tuple[str, str]:
    """The three conditions of README section 6 / 7.1 for one comparison.

    Parameters
    ----------
    p_plus, p_minus : float
        Adjusted p of A > X and of A < X (the same two-sided p for the two-sided families).
    low, high : float
        The binding interval.
    per_seed : Sequence[float]
        D_42, D_43, D_44.
    mean : float
        d-bar; the failed conditions are given in its direction (in both directions when it is 0).

    Returns
    -------
    Tuple[str, str]
        ``("positive" | "negative" | "inconclusive", failed_conditions)``, e.g. ``"(i)+(iii)"``.
    """
    # written as "not (p < level)": a NaN p fails (i)
    up = [("(i)", not p_plus < P_LEVEL), ("(ii)", not low > 0), ("(iii)", not all(v > 0 for v in per_seed))]
    down = [("(i)", not p_minus < P_LEVEL), ("(ii)", not high < 0), ("(iii)", not all(v < 0 for v in per_seed))]
    if not any(bad for _, bad in up):
        return "positive", ""
    if not any(bad for _, bad in down):
        return "negative", ""
    if mean > 0:
        failed = up
    elif mean < 0:
        failed = down
    else:
        failed = [(name, bad_up and bad_down) for (name, bad_up), (_, bad_down) in zip(up, down)]
    return "inconclusive", "+".join(name for name, bad in failed if bad)


def _holm(pvalues: Sequence[Optional[float]]) -> List[float]:
    """Holm over a whole family; a ``None`` p (every difference 0, or an invalid comparison) or a non-finite p
    counts as 1.0, so that the family keeps its registered size."""
    filled = [1.0 if p is None or not math.isfinite(float(p)) else float(p) for p in pvalues]
    return [float(p) for p in gate_stats.holm_adjust(filled)]


def build_comparisons(scores: Dict[str, Optional[Dict[str, np.ndarray]]], itempop: Dict[str, np.ndarray],
                      groups: Sequence[str]) -> List[Dict[str, Any]]:
    """Every row of ``COMPARISONS.csv`` with its Holm adjustment and verdict.

    Parameters
    ----------
    scores : Dict[str, Optional[Dict[str, numpy.ndarray]]]
        Per configuration, the test scores ``{"ndcg10", "hr10", "mrr"}`` of shape ``(3, n_users)``, or
        None if the configuration does not have three valid seeds (its comparisons are invalid).
    itempop : Dict[str, numpy.ndarray]
        ItemPop's test scores per user, shape ``(n_users,)``.
    groups : Sequence[str]
        The group of every user.

    Returns
    -------
    List[Dict[str, Any]]
        One dict per row, keys ``COMPARISON_COLUMNS``.
    """
    groups = np.asarray(groups)
    masks = {"all": np.ones(groups.size, dtype=bool)}
    masks.update({g: groups == g for g in GROUPS})
    reference = {m: np.broadcast_to(np.asarray(itempop[m], dtype=np.float64), (len(SEEDS), groups.size))
                 for m in METRICS}
    rows: List[Dict[str, Any]] = []
    for spec in comparison_specs():
        row: Dict[str, Any] = {column: None for column in COMPARISON_COLUMNS}
        row.update({"family": spec.family, "comparison": f"{spec.a} - {spec.b}", "a": spec.a, "b": spec.b,
                    "group": spec.group, "n": int(masks[spec.group].sum()), "binding": spec.binding,
                    "sided": spec.sided, "failed_conditions": ""})
        a = scores.get(spec.a)
        x = reference if spec.b == "itempop" else scores.get(spec.b)
        if a is None or x is None:
            row["verdict"] = "invalid"
        else:
            mask = masks[spec.group]
            row.update(paired_quantities({m: np.asarray(a[m])[:, mask] for m in METRICS},
                                         {m: np.asarray(x[m])[:, mask] for m in METRICS}))
        rows.append(row)
    for family, (size, sided) in HOLM_FAMILIES.items():
        members = [r for r in rows if r["family"] == family and r["binding"] in ("yes", "reported")]
        if len(members) != size:
            raise RuntimeError(f"family {family} has {len(members)} members, registered {size}")
        for member in members:
            member["holm_family_size"] = size
        pairs = (("holm_greater", "p_greater"), ("holm_less", "p_less")) if sided == "one" else \
            (("holm_two_sided", "p_two_sided"),)
        for target, source in pairs:
            for member, adjusted in zip(members, _holm([m[source] for m in members])):
                member[target] = adjusted
    for row in rows:
        _apply_verdict(row)
    return rows


def _apply_verdict(row: Dict[str, Any]) -> None:
    if row["verdict"] == "invalid":
        return
    low, high, mean = row["ci95_bind_low"], row["ci95_bind_high"], row["mean_diff_ndcg"]
    inside_margin = bool(-WORDING_MARGIN < low and high < WORDING_MARGIN)
    if row["binding"] == "no":                      # descriptive (incl. H1 on medium / dense): no verdict, never decisive
        row["verdict"] = ""
        row["within_margin"] = inside_margin
        return
    if HOLM_FAMILIES[row["family"]][1] == "one":
        p_plus, p_minus = row["holm_greater"], row["holm_less"]
    else:
        p_plus = p_minus = row["holm_two_sided"]
    outcome, failed = decide(p_plus, p_minus, low, high, [row["d_seed42"], row["d_seed43"], row["d_seed44"]], mean)
    positive, negative = VERDICT_WORDS[row["family"]]
    row["verdict"] = {"positive": positive, "negative": negative}.get(outcome, "inconclusive")
    row["failed_conditions"] = failed
    row["within_margin"] = bool(abs(mean) < WORDING_MARGIN) if outcome != "inconclusive" else inside_margin


def h1_overall(rows: Sequence[Dict[str, Any]], adaptive_diverged: bool) -> str:
    """README 7.2, in order: Adaptive diverged; refuted (one of six); supported (all six); undecided."""
    if adaptive_diverged:
        return "not_supported_adaptive_diverged"
    verdicts = [r["verdict"] for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    if len(verdicts) != 6:
        raise RuntimeError(f"H1 has {len(verdicts)} binding comparisons, registered 6")
    if "refuted" in verdicts:
        return "refuted"
    if all(v == "supported" for v in verdicts):
        return "supported"
    return "undecided"


def f10_quantities(scores: Dict[str, Optional[Dict[str, np.ndarray]]], groups: Sequence[str]) -> Dict[str, Any]:
    """F10 of README section 9: Delta, its own SE_Delta, s_Delta and the verdict (true if Delta > 2 SE)."""
    a, x = scores.get("adaptive_sum"), scores.get("personalized")
    if a is None or x is None:
        return {"delta": None, "se_delta": None, "s_delta": None, "verdict": "indistinguishable",
                "note": "a configuration of the prediction has fewer than three valid seeds"}
    groups = np.asarray(groups)
    sparse, dense = groups == "sparse", groups == "dense"
    a_ndcg, x_ndcg = np.asarray(a["ndcg10"], dtype=np.float64), np.asarray(x["ndcg10"], dtype=np.float64)
    d = _seed_mean(a_ndcg) - _seed_mean(x_ndcg)
    delta = float(d[sparse].mean() - d[dense].mean())
    per_seed = [float((a_ndcg[k] - x_ndcg[k])[sparse].mean() - (a_ndcg[k] - x_ndcg[k])[dense].mean())
                for k in range(len(SEEDS))]
    s_delta = float(np.std(per_seed, ddof=1))
    se = math.sqrt(float(d[sparse].var(ddof=1)) / int(sparse.sum()) + float(d[dense].var(ddof=1)) / int(dense.sum())
                   + s_delta ** 2 / 3.0)
    verdict = "true" if delta > 2 * se else "false" if delta < -2 * se else "indistinguishable"
    return {"delta": delta, "se_delta": se, "s_delta": s_delta, "per_seed": per_seed, "verdict": verdict}


# ---------------------------------------------------------------------------
# analyse (P5): inputs and their checks
# ---------------------------------------------------------------------------


@dataclass
class AnalyseConfig:
    """Inputs of ``analyse`` (README P5).

    Attributes
    ----------
    plan : Path
        ``PLAN.json``.
    runs : Path
        ``results/federated_v2/final_runs/runs`` (inside a git checkout: K17 is checked with git).
    out : Path
        Destination directory of the analysis files.
    bundle : Optional[Path]
        Bundle directory; ``data/derived_v2`` if None.
    unpinned : bool
        Accept a bundle other than the pinned one (tests only): the registered population sizes are
        then those of the given bundle.
    itempop_expected : Optional[Tuple[Tuple[str, float, int], ...]]
        K14 values; None skips K14 (recorded as not applicable).
    min_repeats : int
        K12, registered 5.
    """

    plan: Path
    runs: Path
    out: Path
    bundle: Optional[Path] = None
    unpinned: bool = False
    itempop_expected: Optional[Tuple[Tuple[str, float, int], ...]] = ITEMPOP_REGISTERED
    min_repeats: int = MIN_REPEATS

    def __post_init__(self) -> None:
        self.plan, self.runs, self.out = Path(self.plan), Path(self.runs), Path(self.out)
        self.bundle = Path(self.bundle) if self.bundle is not None else None
        if not self.plan.is_file():
            raise FileNotFoundError(f"--plan: {self.plan} does not exist")
        if not self.runs.is_dir():
            raise FileNotFoundError(f"--runs: {self.runs} is not a directory")
        if not self.unpinned and self.itempop_expected is None:
            raise ValueError("K14 can be skipped only for an unpinned (test) bundle")


@dataclass
class Item:
    """One of the fifteen items: its plan entry, its RUN.json and what the analysis reads from it."""

    entry: Dict[str, Any]
    directory: Path
    run: Dict[str, Any]
    source: str = ""                                   # "flower" or "lean" for a valid item
    run_dir: Optional[Path] = None                     # the run whose per-user table is analysed
    flower_dirs: List[Path] = field(default_factory=list)
    failed_round: Optional[int] = None

    @property
    def index(self) -> int:
        return int(self.entry["index"])

    @property
    def configuration(self) -> str:
        return str(self.entry["configuration"])

    @property
    def method(self) -> str:
        return str(self.entry["method"])

    @property
    def seed(self) -> int:
        return int(self.entry["seed"])

    @property
    def classification(self) -> str:
        return str(self.run.get("classification"))

    @property
    def lean_substituted(self) -> bool:
        return self.run.get("lean_substituted") is True

    @property
    def valid(self) -> bool:
        return self.classification == "a" or self.lean_substituted

    @property
    def diverged(self) -> bool:
        return self.classification == "b"

    @property
    def name(self) -> str:
        return f"item #{self.index} ({self.configuration}, seed {self.seed})"


def load_plan(path: Path) -> Dict[str, Any]:
    """Read ``PLAN.json`` and check it lists the fifteen registered items in order."""
    plan = _load(path)
    runs = plan.get("runs") or []
    expected = [(c, s) for s in SEEDS for c in CONFIGURATIONS]
    if [(r.get("configuration"), r.get("seed")) for r in runs] != expected or \
            [r.get("index") for r in runs] != list(range(1, len(expected) + 1)):
        raise Refused("K2", f"{path} does not hold the fifteen registered items in the order of README section 4")
    rules = plan.get("readme_rules_sha256")
    if not isinstance(rules, str) or len(rules) != 64:
        raise Refused("K2", f"{path} has no readme_rules_sha256 (built by an older plan command)")
    for run in runs:
        if run.get("method") != METHOD_OF[run["configuration"]] or run.get("item_aggregation") not in ("mean", "rowwise") \
                or not isinstance(run.get("tuning_hparams"), dict) or not run["tuning_hparams"]:
            raise Refused("K2", f"{path}: item {run['index']} has no registered method, aggregation or tuning row")
    return plan


def _classified_items(plan: Dict[str, Any], runs_dir: Path) -> List[Item]:
    """K17, first half: every item has a final classification. Reads RUN.json only (no test number)."""
    items: List[Item] = []
    open_items: List[str] = []
    for entry in plan["runs"]:
        directory = runs_dir / entry["configuration"] / f"seed{entry['seed']}"
        label = f"#{entry['index']} {entry['configuration']} seed {entry['seed']}"
        path = directory / "RUN.json"
        if not path.is_file():
            open_items.append(f"{label}: no RUN.json")
            continue
        run = _load(path)
        if (run.get("configuration"), run.get("seed"), run.get("index")) != \
                (entry["configuration"], entry["seed"], entry["index"]):
            raise Refused("K6", f"{path} describes another item than PLAN.json")
        classification = run.get("classification")
        if classification not in CLASSIFICATIONS:
            raise Refused("K6", f"{path}: unknown classification {classification!r}")
        if run.get("lean_substituted") is True and classification != "c":
            raise Refused("K6", f"{path}: a lean substitution must be classified (c)")
        if not (classification in ("a", "b") or (classification == "c" and run.get("lean_substituted") is True)):
            open_items.append(f"{label}: ({classification}) is not final")
            continue
        items.append(Item(entry=entry, directory=directory, run=run))
    if open_items:
        raise Refused("K17", "the fifteen items are not all classified, so no test number is read: "
                             + "; ".join(open_items))
    return items


def _require_committed(repo: Path, items: Sequence[Item]) -> List[str]:
    """K17, second half: RUN.json, CROSSCHECK.json and every file holding test numbers are committed."""
    paths: List[Path] = []
    for item in items:
        paths.append(item.directory / "RUN.json")
        if (item.directory / "CROSSCHECK.json").exists():
            paths.append(item.directory / "CROSSCHECK.json")
        for name in TEST_FILES:
            paths.extend(sorted(item.directory.rglob(name)))
    rels = [_relative(repo, p, "K17") for p in paths]
    missing = _not_committed(repo, rels)
    if missing:
        raise Refused("K17", f"{len(missing)} file(s) are not committed as they are on disk (no test number is "
                             f"read before they are): {', '.join(missing[:10])}")
    return rels


def _status(path: Path) -> Optional[str]:
    return _load(path).get("status") if path.is_file() else None


def _resolve_outcome(item: Item, min_repeats: int) -> None:
    """K6 (the classification matches the runs) and K12 (``compare`` again on the committed files)."""
    attempts = item.run.get("attempts") or []
    for kind in ("flower", "lean"):
        count = sum(1 for a in attempts if a.get("path") == kind)
        if count > MAX_ATTEMPTS:
            raise Refused("K6", f"{item.name}: {count} {kind} attempts, at most {MAX_ATTEMPTS}")
    flower_results = sorted((item.directory / "flower" / item.method).glob("*/results.json"))
    item.flower_dirs = [p.parent for p in flower_results]
    flower_status = [_status(p) for p in flower_results]
    lean_dir = item.directory / "lean"
    lean_status = _status(lean_dir / "results.json")
    if item.classification == "a":
        if lean_status != "ok" or flower_status != ["ok"]:
            raise Refused("K6", f"{item.name} is classified (a) but holds Flower results {flower_status} "
                                f"and lean {lean_status!r}")
        flower_dir = item.flower_dirs[0]
        succeeded = [a for a in attempts if a.get("path") == "flower" and a.get("results_status") == "ok"]
        if len(succeeded) != 1 or Path(str(succeeded[0].get("run_dir", ""))).name != flower_dir.name:
            raise Refused("K6", f"{item.name}: RUN.json does not name {flower_dir.name} as the one successful "
                                "Flower attempt")
        cross = item.directory / "CROSSCHECK.json"
        if item.run.get("crosscheck_identical") is not True or not cross.is_file() or _load(cross).get("identical") is not True:
            raise Refused("K12", f"{item.name}: CROSSCHECK.json / RUN.json do not record identical runs")
        report = v2_equivalence_gate.compare(lean_dir, flower_dir, min_repeats)
        if not report["identical"]:
            raise Refused("K12", f"{item.name}: the committed Flower and lean runs are not identical (per-user tables "
                                 f"identical: {report['per_user_csv_identical']}, differing keys "
                                 f"{report['different_result_keys']}, hparams equal: {report['hparams_equal']})")
        item.source, item.run_dir = "flower", flower_dir
    elif item.classification == "b":
        if lean_status != "invalid_nonfinite" or any(s != "invalid_nonfinite" for s in flower_status):
            raise Refused("K6", f"{item.name} is classified (b) but holds Flower results {flower_status} "
                                f"and lean {lean_status!r}")
        item.failed_round = _load(lean_dir / "results.json").get("failed_round")
    else:
        aborted = [a for a in attempts if a.get("path") == "flower" and a.get("results_status") is None]
        if lean_status != "ok" or flower_results or len(aborted) != MAX_ATTEMPTS:
            raise Refused("K6", f"{item.name} is replaced by its lean run, which needs a lean run 'ok', no Flower "
                                f"results and {MAX_ATTEMPTS} aborted Flower attempts on record (README 7.7); found lean "
                                f"{lean_status!r}, {len(flower_results)} Flower results, {len(aborted)} aborted attempts")
        item.source, item.run_dir = "lean", lean_dir


def itempop_reference(bundle_dir: Optional[Path], unpinned: bool,
                      expected: Optional[Sequence[Tuple[str, float, int]]]) -> Tuple[BundleV2, pd.DataFrame, str]:
    """ItemPop on the bundle's validation and test lists, and K14.

    Parameters
    ----------
    bundle_dir : Optional[Path]
        Bundle directory; ``data/derived_v2`` if None.
    unpinned : bool
        Accept a bundle other than the pinned one (tests only).
    expected : Optional[Sequence[Tuple[str, float, int]]]
        ``(summary key, declared value, digits)``; None skips the check.

    Returns
    -------
    Tuple[BundleV2, pandas.DataFrame, str]
        The bundle, ItemPop's per-user table (8 columns) and ``"pass"`` or ``"not_applicable"``.

    Raises
    ------
    Refused
        K8 if the bundle is not the pinned one; K14 if a declared value is not reproduced (the message
        names the key, not the value).
    """
    try:
        bundle = load_bundle_v2(bundle_dir, expected_contract=None if unpinned else EXPECTED_CONTRACT_SHA256)
    except RuntimeError as error:
        raise Refused("K8", str(error)) from None
    if unpinned and bundle.index.get("contract_sha256") == EXPECTED_CONTRACT_SHA256:
        raise Refused("K14", "--unpinned is for test bundles only: the pinned bundle is analysed with K14 and the "
                             "registered population")
    split = bundle.split
    valid_ranks, test_ranks = itempop_ranks(split, bundle.lists)
    frame = per_user_frame(np.arange(split.num_users), split.user_group, valid_ranks, test_ranks, split.num_users)
    if expected is None:
        return bundle, frame, "not_applicable"
    overall = summarise(frame)["overall"]
    wrong = [key for key, value, digits in expected if f"{overall[key]:.{digits}f}" != f"{value:.{digits}f}"]
    if wrong:
        raise Refused("K14", f"ItemPop on this bundle does not reproduce the declared {', '.join(wrong)}")
    return bundle, frame, "pass"


def _check_run(result: Dict[str, Any], entry: Dict[str, Any], flower: bool, path: Path, contract: str) -> None:
    """K5 (configuration against PLAN and the tuning row) and K8 (bundle) for one ``results.json``."""
    config = result.get("config") or {}
    expected = {"method": entry["method"], "run_seed": entry["seed"], "num_rounds": ROUNDS,
                "fraction_train": FRACTION_TRAIN, "eval_every": EVAL_EVERY, "targets": "both",
                "item_aggregation": entry["item_aggregation"], "weight_policy": WEIGHT_POLICY[entry["method"]],
                "device": "cpu", "save_states": "all" if flower else "none",
                "transport": "flower" if flower else "in_process"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise Refused("K5", f"{path}: config.{key} is {config.get(key)!r}, the registration has {value!r}")
    if result.get("method") != entry["method"]:
        raise Refused("K5", f"{path}: method is {result.get('method')!r}, PLAN has {entry['method']!r}")
    hparams = config.get("hparams") or {}
    tuning = entry["tuning_hparams"]
    if set(hparams) != set(tuning):
        raise Refused("K5", f"{path}: hyper-parameters {sorted(set(hparams) ^ set(tuning))} are not those of the "
                            "selected tuning row")
    for key, text in tuning.items():
        if not _same_value(hparams[key], text):
            raise Refused("K5", f"{path}: hyper-parameter {key} is {hparams[key]!r}, the selected tuning row has {text!r}")
    if result.get("bundle_contract") != contract:
        raise Refused("K8", f"{path}: bundle_contract is not the contract of the analysed bundle")


def _same_summary(rebuilt: Dict[str, Dict[str, float]], recorded: Any) -> bool:
    if not isinstance(recorded, dict) or set(recorded) != set(rebuilt):
        return False
    for part, values in rebuilt.items():
        if not isinstance(recorded[part], dict) or set(recorded[part]) != set(values):
            return False
        for key, value in values.items():
            other = recorded[part][key]
            if isinstance(value, float) and math.isnan(value):
                if other is not None:
                    return False
            elif other is None or not math.isclose(float(value), float(other), rel_tol=0.0, abs_tol=1e-12):
                return False
    return True


def _per_user(run_dir: Path, result: Dict[str, Any], groups: np.ndarray, contract: str,
              widths: Dict[str, int]) -> pd.DataFrame:
    """K7 and K8 for one per-user table; returns the table rebuilt from its rank columns."""
    path = run_dir / "per_user.csv"
    meta_path = Path(str(path) + ".meta.json")
    if not path.is_file() or not meta_path.is_file():
        raise Refused("K7", f"{path} or its .meta.json is missing")
    if _load(meta_path).get("bundle_contract") != contract:
        raise Refused("K8", f"{meta_path}: bundle_contract is not the contract of the analysed bundle")
    raw = pd.read_csv(path)
    n = int(groups.size)
    if tuple(raw.columns) != PER_USER_COLUMNS:
        raise Refused("K7", f"{path}: columns {list(raw.columns)}, registered {list(PER_USER_COLUMNS)}")
    if len(raw) != n:
        raise Refused("K7", f"{path}: {len(raw)} rows for {n} users")
    if bool(raw.isna().any().any()):
        raise Refused("K7", f"{path}: missing values")
    if not np.array_equal(raw["user_idx"].to_numpy(), np.arange(n)):
        raise Refused("K7", f"{path}: user_idx is not 0..{n - 1} once each in order (a missing or duplicated user)")
    if not np.array_equal(raw["user_group"].astype(str).to_numpy(), groups.astype(str)):
        raise Refused("K7", f"{path}: user_group is not the bundle's group of every user")
    for target in ("valid", "test"):
        ranks = raw[f"{target}_rank"].to_numpy()
        if not np.issubdtype(ranks.dtype, np.integer) or ranks.min() < 1 or ranks.max() > widths[target]:
            raise Refused("K7", f"{path}: {target}_rank is not an integer in 1..{widths[target]}")
    rebuilt = per_user_frame(raw["user_idx"].to_numpy(), list(groups.astype(str)), raw["valid_rank"].to_numpy(),
                             raw["test_rank"].to_numpy(), n)
    for column in ("valid_hr10", "valid_ndcg10", "test_hr10", "test_ndcg10"):
        if not np.allclose(raw[column].to_numpy(dtype=np.float64), rebuilt[column].to_numpy(dtype=np.float64),
                           rtol=0.0, atol=1e-12):
            raise Refused("K7", f"{path}: {column} is not the metric of its rank column")
    if not _same_summary(summarise(rebuilt), result.get("summary")):
        raise Refused("K7", f"{run_dir / 'results.json'}: summary is not the mean of the per-user table")
    return rebuilt


def _metric(frame: pd.DataFrame, target: str, metric: str) -> np.ndarray:
    """Per-user metric; MRR = 1 / rank without cut-off (README section 5)."""
    if metric == "mrr":
        return 1.0 / frame[f"{target}_rank"].to_numpy(dtype=np.float64)
    return frame[f"{target}_{metric}"].to_numpy(dtype=np.float64)


def _label(items: Sequence[Item]) -> str:
    parts: List[str] = []
    lean = [str(i.seed) for i in items if i.lean_substituted]
    if lean:
        parts.append("lean (hạ tầng): seed " + ", ".join(lean))
    for item in items:
        if item.diverged:
            parts.append(f"phân kỳ ở seed {item.seed}" + (f" (vòng {item.failed_round})" if item.failed_round else ""))
    if any(not item.valid for item in items):
        parts.append("trên < 3 seed")
    return "; ".join(parts)


def build_main_table(frames: Dict[str, Dict[int, Optional[pd.DataFrame]]], itempop: pd.DataFrame,
                     groups: np.ndarray, labels: Dict[str, str]) -> List[Dict[str, Any]]:
    """Rows of ``MAIN_TABLE.csv``: per configuration and ItemPop, target, group and metric."""
    masks = {"all": np.ones(groups.size, dtype=bool)}
    masks.update({g: groups == g for g in GROUPS})
    rows: List[Dict[str, Any]] = []
    for name in CONFIGURATIONS:
        for target in TARGETS:
            for scope in SCOPES:
                for metric in METRICS:
                    values = [float(_metric(f, target, metric)[masks[scope]].mean()) if f is not None else None
                              for f in (frames[name].get(seed) for seed in SEEDS)]
                    complete = all(v is not None for v in values)
                    rows.append({
                        "configuration": name, "method": METHOD_OF[name], "target": target, "group": scope,
                        "metric": metric, "n_users": int(masks[scope].sum()),
                        "valid_seeds": sum(v is not None for v in values),
                        "value_seed42": values[0], "value_seed43": values[1], "value_seed44": values[2],
                        "mean_over_seeds": float(np.mean(values)) if complete else None,
                        "sd_over_seeds": float(np.std(values, ddof=1)) if complete else None,
                        "label": labels[name]})
    for target in TARGETS:
        for scope in SCOPES:
            for metric in METRICS:
                value = float(_metric(itempop, target, metric)[masks[scope]].mean())
                rows.append({"configuration": "itempop", "method": "itempop", "target": target, "group": scope,
                             "metric": metric, "n_users": int(masks[scope].sum()), "valid_seeds": None,
                             "value_seed42": value, "value_seed43": value, "value_seed44": value,
                             "mean_over_seeds": value, "sd_over_seeds": 0.0, "label": ""})
    return rows


def build_learning_curves(items: Sequence[Item], results: Dict[int, Dict[str, Any]],
                          itempop: pd.DataFrame) -> List[Dict[str, Any]]:
    """Rows of ``LEARNING_CURVES.csv`` (valid items only): validation in-loop scores and ItemPop on the same clients."""
    ip_ndcg, ip_hr = _metric(itempop, "valid", "ndcg10"), _metric(itempop, "valid", "hr10")
    rows: List[Dict[str, Any]] = []
    for item in items:
        if not item.valid:
            continue
        result = results[item.index]
        scored = {int(r["round"]): r for r in result["in_loop"]}
        losses, selection = result["train_loss_per_round"], result["selected_clients_per_round"]
        for round_num in range(1, ROUNDS + 1):
            row: Dict[str, Any] = {"configuration": item.configuration, "seed": item.seed, "round": round_num,
                                   "train_loss": losses[round_num - 1] if round_num <= len(losses) else None,
                                   "n": None, "valid_ndcg10": None, "valid_hr10": None,
                                   "itempop_valid_ndcg10": None, "itempop_valid_hr10": None}
            if round_num in scored:
                users = np.asarray(selection[round_num - 1], dtype=np.int64)
                row.update({"n": scored[round_num]["n"], "valid_ndcg10": scored[round_num].get("valid_ndcg10"),
                            "valid_hr10": scored[round_num].get("valid_hr10"),
                            "itempop_valid_ndcg10": float(ip_ndcg[users].mean()),
                            "itempop_valid_hr10": float(ip_hr[users].mean())})
            rows.append(row)
    return rows


def build_per_user_mean(frames: Dict[str, Dict[int, Optional[pd.DataFrame]]], itempop: pd.DataFrame,
                        groups: np.ndarray) -> pd.DataFrame:
    """``PER_USER_MEAN.csv.gz``: ItemPop per user and s(m, u) of every configuration with three valid seeds."""
    columns: Dict[str, Any] = {"user_idx": np.arange(groups.size), "user_group": groups.astype(str)}
    for target in TARGETS:
        columns[f"itempop_{target}_rank"] = itempop[f"{target}_rank"].to_numpy()
        for metric in METRICS:
            columns[f"itempop_{target}_{metric}"] = _metric(itempop, target, metric)
    for name in CONFIGURATIONS:
        complete = all(frames[name].get(seed) is not None for seed in SEEDS)
        for target in TARGETS:
            for metric in METRICS:
                columns[f"{name}_{target}_{metric}"] = (
                    _seed_mean(np.stack([_metric(frames[name][seed], target, metric) for seed in SEEDS]))
                    if complete else np.full(groups.size, np.nan))
    return pd.DataFrame(columns)


def _three_state(values: Dict[str, Optional[float]], missing: Sequence[str]) -> Tuple[Dict[str, str], str]:
    """Per configuration 'satisfied' (> +0.001), 'reversed' (< -0.001) or 'neither'; overall verdict."""
    states = {name: ("missing" if value is None else "satisfied" if value > PREDICTION_MARGIN
                     else "reversed" if value < -PREDICTION_MARGIN else "neither") for name, value in values.items()}
    if missing:
        return states, "indistinguishable"
    if all(s == "satisfied" for s in states.values()):
        return states, "true"
    if any(s == "reversed" for s in states.values()):
        return states, "false"
    return states, "indistinguishable"


def predictions(main_rows: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]], h1: str,
                scores: Dict[str, Optional[Dict[str, np.ndarray]]], groups: np.ndarray) -> Dict[str, Any]:
    """F1-F10 of README section 9 (quantities and verdicts)."""
    main = {(r["configuration"], r["target"], r["group"], r["metric"]): r for r in main_rows}
    complete = {name: scores.get(name) is not None for name in CONFIGURATIONS}

    def row(family: str, a: str, b: str, group: str) -> Dict[str, Any]:
        return next(r for r in rows if (r["family"], r["a"], r["b"], r["group"]) == (family, a, b, group))

    def bar(name: str, target: str = "test", group: str = "all") -> Optional[float]:
        return main[(name, target, group, "ndcg10")]["mean_over_seeds"]

    def threshold(value: Optional[float], true_if: Any, false_if: Any) -> str:
        if value is None:
            return "indistinguishable"
        return "true" if true_if(value) else "false" if false_if(value) else "indistinguishable"

    out: Dict[str, Any] = {}
    f1 = row("H2", "personalized", "baseline", "all")["mean_diff_ndcg"]
    out["F1"] = {"quantity": f1, "rule": "> 0.02 (true > 0.021, false < 0.019)",
                 "verdict": threshold(f1, lambda v: v > 0.021, lambda v: v < 0.019)}
    f2 = {name: row("floor_all", name, "itempop", "all")["mean_diff_ndcg"] for name in ("personalized", "pfedrec", "adaptive_sum")}
    states, verdict = _three_state(f2, [n for n in f2 if not complete[n]])
    out["F2"] = {"quantities": f2, "states": states, "verdict": verdict}
    f3_diff = row("floor_all", "baseline", "itempop", "all")["mean_diff_ndcg"]
    f3 = abs(f3_diff) if f3_diff is not None else None
    out["F3"] = {"quantity": f3, "rule": "<= 0.03 (true <= 0.029, false > 0.031)",
                 "verdict": threshold(f3, lambda v: v <= 0.029, lambda v: v > 0.031)}
    f4 = {name: (bar(name, "valid") - bar(name)) if complete[name] else None for name in CONFIGURATIONS}
    states, verdict = _three_state(f4, [n for n in f4 if not complete[n]])
    out["F4"] = {"quantities": f4, "states": states, "verdict": verdict}
    f5 = row("descriptive", "adaptive_sum", "adaptive_module", "all")["mean_diff_ndcg"]
    out["F5"] = {"quantity": f5, "rule": "> -0.003 (true > -0.002, false < -0.004)",
                 "verdict": threshold(f5, lambda v: v > -0.002, lambda v: v < -0.004)}
    f6 = {name: main[(name, "test", "all", "ndcg10")]["sd_over_seeds"] for name in CONFIGURATIONS}
    known = [v for v in f6.values() if v is not None]
    if any(v > 0.011 for v in known):
        f6_verdict = "false"
    elif len(known) < len(CONFIGURATIONS):
        f6_verdict = "indistinguishable"
    else:
        f6_verdict = "true" if all(v < 0.009 for v in known) else "indistinguishable"
    out["F6"] = {"quantities": f6, "rule": "every sd < 0.01 (true: all < 0.009; false: one > 0.011)", "verdict": f6_verdict}
    f7 = {name: (bar(name, group="sparse") - bar(name, group="dense")) if complete[name] else None for name in CONFIGURATIONS}
    states, verdict = _three_state(f7, [n for n in f7 if not complete[n]])
    out["F7"] = {"quantities": f7, "states": states, "verdict": verdict}
    against = row("H1", "adaptive_sum", "personalized", "all")["mean_diff_ndcg"]
    scenario = None if against is None else "A" if abs(against) <= 0.005 else "B" if against < -0.005 else "C"
    out["F8"] = {"h1_overall": h1, "scenario": scenario, "scenario_quantity": against,
                 "verdict": "false" if h1 == "supported" else "true"}
    f9 = row("H1", "adaptive_sum", "baseline", "all")["verdict"]
    out["F9"] = {"comparison_verdict": f9,
                 "verdict": "true" if f9 == "supported" else "false" if f9 == "refuted" else "indistinguishable"}
    out["F10"] = f10_quantities(scores, groups)
    return out


def _verdict_summary(rows: Sequence[Dict[str, Any]], h1: str, items: Sequence[Item]) -> Dict[str, Any]:
    def brief(r: Dict[str, Any]) -> Dict[str, Any]:
        return {"a": r["a"], "b": r["b"], "group": r["group"], "verdict": r["verdict"],
                "failed_conditions": r["failed_conditions"], "within_margin": r["within_margin"]}

    h1_rows = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    out: Dict[str, Any] = {
        "H1": {"comparisons": [brief(r) for r in h1_rows],
               "counts": {v: sum(1 for r in h1_rows if r["verdict"] == v)
                          for v in ("supported", "refuted", "inconclusive", "invalid")},
               "overall": h1,
               "adaptive_sum_diverged_seeds": [i.seed for i in items if i.configuration == "adaptive_sum" and i.diverged]},
    }
    h2 = next(r for r in rows if r["family"] == "H2")
    out["H2"] = brief(h2)
    for family in ("H2_group", "placement", "floor_all", "floor_sparse"):
        out[family] = [brief(r) for r in rows if r["family"] == family]
    return out


def _commit_and_tool_checks(repo: Path, plan: Dict[str, Any], items: Sequence[Item], runs_dir: Path,
                            committed: Sequence[str]) -> Dict[str, Any]:
    """K17 (rest), K0 and K16 from git and the committed per-item files only; no test number is read.

    - K17: the files holding test numbers were all added in exactly one commit; no RUN.json or
      CROSSCHECK.json has a key containing ``test``; no ``*.log`` under the runs directory is tracked.
    - K0: README sections 5-9 at item 1's REG_RUN hash to PLAN.json's ``readme_rules_sha256``.
    - K16: ``v2_final.py`` and ``gate_stats.py`` at item 1's REG_RUN are the running files.
    """
    test_rels = [rel for rel in committed if rel.rsplit("/", 1)[-1] in TEST_FILES]
    added_in = _added_in(repo, test_rels)
    if len(added_in) != 1:
        raise Refused("K17", f"the files holding test numbers were added in {len(added_in)} commits "
                             f"({', '.join(sorted(c[:12] for c in added_in))}); README 7.11 registers one")
    for item in items:
        for path in (item.directory / "RUN.json", item.directory / "CROSSCHECK.json"):
            if path.is_file():
                leaked = _keys_with_test(_load(path))
                if leaked:
                    raise Refused("K17", f"{path} holds test keys {sorted(set(leaked))}")
    runs_rel = _relative(repo, runs_dir, "K17")
    logs = [p for p in _git(repo, "ls-files", "-z", "--", runs_rel).split("\0") if p.endswith(".log")]
    if logs:
        raise Refused("K17", f"logs are tracked by git (they hold the lean runner's test numbers): {', '.join(logs[:5])}")

    reg_run = items[0].run.get("reg_run")
    if not isinstance(reg_run, str) or _commit(repo, reg_run) is None:
        raise Refused("K16", f"item 1's RUN.json names no commit as reg_run ({reg_run!r})")
    rules = _rules_sha256_at(repo, reg_run, "K0")
    if rules != plan["readme_rules_sha256"]:
        raise Refused("K0", f"README sections 5-9 at item 1's REG_RUN ({reg_run}) differ from those PLAN.json was "
                            "built at (README 7.12)")
    # A rule edited in a later commit that touches no bound path leaves every REG_RUN as it was: the analysis
    # must not run silently under a README whose rules are no longer the registered ones (README 7.12: the
    # verdict under the registered version is reported first, i.e. analysed at that version).
    if _rules_sha256_at(repo, "HEAD", "K0") != plan["readme_rules_sha256"]:
        raise Refused("K0", "README sections 5-9 at HEAD differ from those PLAN.json was built at: analyse at the "
                            "registered version first (README 7.12)")
    hashes: Dict[str, Any] = {"readme_rules_sha256": rules, "added_in": added_in, "reg_run": reg_run}
    for key, rel, running in (("tool", TOOL_REL, Path(__file__)), ("gate_stats", GATE_STATS_REL, Path(gate_stats.__file__))):
        committed_sha = _blob_sha256(repo, reg_run, rel)
        running_sha = _sha256(running.resolve())
        if committed_sha is None or committed_sha != running_sha:
            raise Refused("K16", f"{rel} at item 1's REG_RUN ({reg_run}) is "
                                 f"{'missing' if committed_sha is None else committed_sha[:12]}, the running "
                                 f"{running.name} is {running_sha[:12]}: run analyse with the tool of REG_RUN")
        hashes[f"{key}_sha256"], hashes[f"{key}_sha256_running"] = committed_sha, running_sha
    return hashes


def analyse(cfg: AnalyseConfig) -> Dict[str, Any]:
    """Run every check, then write the files of README section 11 into ``cfg.out``.

    Returns
    -------
    Dict[str, Any]
        The content of ``ANALYSIS.json``.

    Raises
    ------
    Refused
        On any failed check; nothing is written then. K17 is checked before any file holding a test
        number is opened.
    """
    plan = load_plan(cfg.plan)
    repo = _repo_root(cfg.runs, "K17")
    items = _classified_items(plan, cfg.runs)             # K17: RUN.json only
    committed = _require_committed(repo, items)           # K17: before any test number is read
    hashes = _commit_and_tool_checks(repo, plan, items, cfg.runs, committed)   # K17, K0, K16: git only
    for item in items:
        _resolve_outcome(item, cfg.min_repeats)           # K6, K12
    bundle, itempop, k14 = itempop_reference(cfg.bundle, cfg.unpinned, cfg.itempop_expected)
    contract = str(bundle.index["contract_sha256"])
    groups = np.asarray(bundle.split.user_group).astype(str)
    if not cfg.unpinned:
        sizes = {g: int((groups == g).sum()) for g in GROUPS}
        if groups.size != REGISTERED_USERS or sizes != REGISTERED_GROUP_SIZES:
            raise Refused("K7", f"the bundle has {groups.size} users and groups {sizes}, registered "
                                f"{REGISTERED_USERS} and {REGISTERED_GROUP_SIZES}")
    widths = {"valid": int(bundle.lists.valid_candidates.shape[1]), "test": int(bundle.lists.test_candidates.shape[1])}

    frames: Dict[str, Dict[int, Optional[pd.DataFrame]]] = {name: {} for name in CONFIGURATIONS}
    results: Dict[int, Dict[str, Any]] = {}
    for item in items:
        lean_path = item.directory / "lean" / "results.json"
        lean_result = _load(lean_path)
        _check_run(lean_result, item.entry, False, lean_path, contract)
        for flower_dir in item.flower_dirs:
            _check_run(_load(flower_dir / "results.json"), item.entry, True, flower_dir / "results.json", contract)
        frame: Optional[pd.DataFrame] = None
        if item.valid and item.run_dir is not None:
            if item.source == "flower":
                analysed = _load(item.run_dir / "results.json")
                frame = _per_user(item.run_dir, analysed, groups, contract, widths)
                _per_user(item.directory / "lean", lean_result, groups, contract, widths)   # K7: both paths
            else:
                analysed = lean_result
                frame = _per_user(item.directory / "lean", lean_result, groups, contract, widths)
            results[item.index] = analysed
        frames[item.configuration][item.seed] = frame

    complete = {name: all(frames[name].get(seed) is not None for seed in SEEDS) for name in CONFIGURATIONS}
    scores: Dict[str, Optional[Dict[str, np.ndarray]]] = {
        name: ({m: np.stack([_metric(frames[name][seed], "test", m) for seed in SEEDS]) for m in METRICS}
               if complete[name] else None) for name in CONFIGURATIONS}
    itempop_test = {m: _metric(itempop, "test", m) for m in METRICS}
    labels = {name: _label([i for i in items if i.configuration == name]) for name in CONFIGURATIONS}

    main_rows = build_main_table(frames, itempop, groups, labels)
    rows = build_comparisons(scores, itempop_test, groups)
    h1 = h1_overall(rows, adaptive_diverged=any(i.diverged for i in items if i.configuration == "adaptive_sum"))
    curves = build_learning_curves(items, results, itempop)
    per_user_mean = build_per_user_mean(frames, itempop, groups)

    import scipy

    itempop_summary = {target: {scope: {"n": int(((groups == scope) if scope != "all" else np.ones(groups.size, bool)).sum()),
                                        **{metric: float(_metric(itempop, target, metric)[
                                            (groups == scope) if scope != "all" else np.ones(groups.size, bool)].mean())
                                           for metric in METRICS}}
                                for scope in SCOPES} for target in TARGETS}
    payload: Dict[str, Any] = {
        "tool": TOOL_REL,
        "tool_commit": hashes["reg_run"],
        "tool_sha256": hashes["tool_sha256"], "tool_sha256_running": hashes["tool_sha256_running"],
        "gate_stats_sha256": hashes["gate_stats_sha256"],
        "gate_stats_sha256_running": hashes["gate_stats_sha256_running"],
        "readme_rules_sha256": hashes["readme_rules_sha256"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": list(sys.argv),
        "scipy_version": scipy.__version__, "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "head": _git(repo, "rev-parse", "HEAD").strip(),
        "test_files_added_in": {commit: {"committed_at": _git(repo, "show", "-s", "--format=%cI", commit).strip(),
                                         "files": len(files)} for commit, files in hashes["added_in"].items()},
        "bundle_contract": contract, "unpinned": bool(cfg.unpinned),
        "inputs_sha256": {**{_relative(repo, cfg.plan, "K2"): _sha256(cfg.plan)},
                          **{rel: _sha256(repo / rel) for rel in committed}},
        "trust_checks": {"K0": "pass (README sections 5-9 at item 1's REG_RUN = at REG)",
                         "K5": "pass", "K6": "pass", "K7": "pass", "K8": "pass",
                         "K12": "pass (compare re-run on the committed files of every item (a))",
                         "K14": k14,
                         "K16": "pass (v2_final.py and gate_stats.py at item 1's REG_RUN are the running files)",
                         "K17": "pass (15 items classified; files holding test numbers committed in one commit; "
                                "no test key in RUN.json / CROSSCHECK.json; no tracked log)"},
        "itempop": itempop_summary,
        "items": [{"index": i.index, "configuration": i.configuration, "seed": i.seed,
                   "classification": i.classification, "lean_substituted": i.lean_substituted,
                   "source": i.source or None,
                   "run_dir": _relative(repo, i.run_dir, "K17") if i.run_dir is not None else None,
                   "failed_round": i.failed_round} for i in items],
        "verdicts": _verdict_summary(rows, h1, items),
        "predictions": predictions(main_rows, rows, h1, scores, groups),
    }

    _write_outputs(cfg.out, main_rows, rows, per_user_mean, curves, payload)
    return payload


def _csv_bytes(rows: Sequence[Dict[str, Any]], columns: Sequence[str], integers: Sequence[str] = ()) -> bytes:
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in integers:                                # counts stay integers next to empty cells
        frame[column] = frame[column].astype("Int64")
    return frame.to_csv(index=False).encode("utf-8")


def _write_outputs(out: Path, main_rows: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                   per_user_mean: pd.DataFrame, curves: Sequence[Dict[str, Any]], payload: Dict[str, Any]) -> None:
    buffer = per_user_mean.to_csv(index=False).encode("utf-8")
    compressed = gzip.compress(buffer, mtime=0)            # the same bytes on any day
    _write_atomic(out / "MAIN_TABLE.csv", _csv_bytes(main_rows, MAIN_COLUMNS, ("n_users", "valid_seeds")))
    _write_atomic(out / "COMPARISONS.csv", _csv_bytes(rows, COMPARISON_COLUMNS, ("n", "n_nonzero", "holm_family_size")))
    _write_atomic(out / "PER_USER_MEAN.csv.gz", compressed)
    _write_atomic(out / "LEARNING_CURVES.csv", _csv_bytes(curves, CURVE_COLUMNS, ("seed", "round", "n")))
    _write_atomic(out / "ANALYSIS.json", _json_bytes(payload))


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line: ``plan``, ``crosscheck`` or ``analyse``; exit code 3 when a registered check refuses."""
    parser = argparse.ArgumentParser(prog="v2_final.py", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="PLAN.json from the committed tuning selection (P1)")
    plan.add_argument("--selected", type=Path, required=True)
    plan.add_argument("--table", type=Path, required=True)
    plan.add_argument("--registration", required=True, help="REG: the commit of the README in force at item 1")
    plan.add_argument("--out", type=Path, required=True)
    check = commands.add_parser("crosscheck", help="CROSSCHECK.json of one item (P4)")
    check.add_argument("--flower", type=Path, required=True)
    check.add_argument("--lean", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    analysis = commands.add_parser("analyse", help="the analysis files of README section 11 (P5)")
    analysis.add_argument("--plan", type=Path, required=True)
    analysis.add_argument("--runs", type=Path, required=True)
    analysis.add_argument("--out", type=Path, required=True)
    analysis.add_argument("--bundle", type=Path, default=None, help="bundle directory (default: data/derived_v2)")
    analysis.add_argument("--unpinned", action="store_true",
                          help="tests only: accept another bundle; K14 is then not applicable")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            config = PlanConfig(args.selected, args.table, args.registration, args.out)
            payload = build_plan(config)
            _write_atomic(config.out, _json_bytes(payload))
            print(f"[v2_final] plan: {len(payload['runs'])} items written to {config.out}", flush=True)
            return 0
        if args.command == "crosscheck":
            report = crosscheck(CrosscheckConfig(args.flower, args.lean, args.out))
            state = "identical" if report["identical"] else "NOT identical"
            print(f"[v2_final] crosscheck: {state} (per-user tables identical: {report.get('per_user_csv_identical')}, "
                  f"differing result keys: {report.get('different_result_keys')}, missing: {report['missing_results']})",
                  flush=True)
            return 0 if report["identical"] else 1
        config_a = AnalyseConfig(args.plan, args.runs, args.out, bundle=args.bundle, unpinned=args.unpinned,
                                 itempop_expected=None if args.unpinned else ITEMPOP_REGISTERED)
        payload = analyse(config_a)
        kinds = [i["classification"] + ("/lean" if i["lean_substituted"] else "") for i in payload["items"]]
        print(f"[v2_final] analyse: {len(kinds)} items classified ({kinds.count('a')} (a), {kinds.count('b')} (b), "
              f"{kinds.count('c/lean')} replaced by lean); H1 overall: {payload['verdicts']['H1']['overall']}; "
              f"files in {config_a.out}", flush=True)
        return 0
    except Refused as error:
        print(f"[v2_final] REFUSED {error}", file=sys.stderr, flush=True)
        return 3
    except FileNotFoundError as error:
        print(f"[v2_final] REFUSED input: {error}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
