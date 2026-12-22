#!/usr/bin/env python3
"""Macros, tables and the figure of the revised-protocol (protocol v2) comparison.

Reads the committed, registered analysis of the fifteen final runs and the tuning:

* ``results/federated_v2/final_runs/analysis/{MAIN_TABLE,COMPARISONS,LEARNING_CURVES}.csv`` and
  ``ANALYSIS.json`` (written by ``scripts/thesis/v2_final.py analyse``),
* ``results/federated_v2/final_runs/PLAN.json``,
* ``results/federated_v2/tuning_seed7/runs/{SELECTED.json,TUNING_TABLE.csv}``,
* the four Phase 0 files ``results/federated/{baseline/20260725-093704-e81518,
  adaptive/20260613-152226-869730}/phase0/global_state_scale_{best,last}.json``,

refuses on any integrity failure (:class:`V2IntegrityError`) and returns the ``Rev*`` / ``Coll*``
macros, the ``tab_rev_*`` tables, ``tab_collapse.tex`` and the learning-curve figure. It is
self-contained (no import from ``build_assets.py``); ``build_assets.main()`` writes its output.
Its number formats are those of ``build_assets.py``: a negative number is ``\\mbox{-0.0211}``,
a positive difference ``+0.0752``, an interval ``\\mbox{[-0.0281, -0.0142]}``, p values by
``pfmt``.

Python 3.9 compatible (typing module, no ``X | Y``).
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FINAL = "results/federated_v2/final_runs"
ANALYSIS_DIR = FINAL + "/analysis"
TUNING_DIR = "results/federated_v2/tuning_seed7/runs"
PHASE0_FILES: Dict[str, Tuple[str, str, str]] = {
    "baseline_best": ("baseline", "20260725-093704-e81518", "best"),
    "baseline_last": ("baseline", "20260725-093704-e81518", "last"),
    "adaptive_best": ("adaptive", "20260613-152226-869730", "best"),
    "adaptive_last": ("adaptive", "20260613-152226-869730", "last"),
}

# Codes of scripts/thesis/v2_final.py (module docstring and VERDICT_WORDS); "" = descriptive row.
REGISTERED_VERDICTS = ("", "supported", "refuted", "inconclusive", "invalid", "pfedrec_higher",
                       "pfedrec_lower", "above_itempop", "below_itempop")
CONFIGS = ("baseline", "personalized", "pfedrec", "adaptive_sum", "adaptive_module")
GROUPS = ("all", "sparse", "medium", "dense")
SEEDS = ("42", "43", "44")
MAIN_ROWS = 144
N_ITEMS = 15

# Macro name parts (letters only) and table labels of the configurations.
MACRO_CONFIG = {"baseline": "Baseline", "personalized": "Personalized", "pfedrec": "Pfedrec",
                "adaptive_sum": "Adaptive", "adaptive_module": "AdaptiveCited", "itempop": "Itempop"}
LABEL = {"baseline": "Baseline", "personalized": "Personalized", "pfedrec": "PFedRec",
         "adaptive_sum": "Adaptive", "adaptive_module": "Adaptive (as cited; descriptive)",
         "itempop": "ItemPop"}
GROUP_SUFFIX = {"all": "", "sparse": "Sparse", "medium": "Medium", "dense": "Dense"}

# Binding (and reported) rows of the registration: (family, a, b, group).
BINDING_ROWS: Tuple[Tuple[str, str, str, str], ...] = tuple(
    [("H1", "adaptive_sum", x, g) for x in ("baseline", "personalized", "pfedrec") for g in ("all", "sparse")]
    + [("H2", "personalized", "baseline", "all")]
    + [("H2_group", "personalized", "baseline", g) for g in ("sparse", "medium", "dense")]
    + [("placement", "pfedrec", x, "all") for x in ("personalized", "baseline")]
    + [("floor_all", c, "itempop", "all") for c in CONFIGS]
    + [("floor_sparse", c, "itempop", "sparse") for c in CONFIGS])
DESCRIPTIVE_ROWS: Tuple[Tuple[str, str, str, str], ...] = tuple(
    ("descriptive", "adaptive_sum", "adaptive_module", g) for g in GROUPS)
ONE_SIDED = ("H1", "H2", "H2_group")
TWO_SIDED = ("placement", "floor_all", "floor_sparse")
HOLM_SIZE = {"H1": 6, "H2": 1, "H2_group": 3, "placement": 2, "floor_all": 5, "floor_sparse": 5}

# Documented literals (no machine-readable source).
PENALTY_USERS = 177            # docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md, Section 6
PENALTY_USERS_ORIGINAL = 86    # same place: the n < 20 penalty of Adaptive, original-protocol statistics
V2_PREFIXES = ("Rev", "Coll")
SUPERSEDED_RUN_IDS = ("e81518", "f18e64", "869730")
# The centralised BPR-MF reference: its result file and its parameter macros. A bare "centralized"
# would also catch PublishedCentralMfNdcg (the PFedRec paper's centralised MF, a literature value).
CENTRALIZED_MARKERS = ("results/centralized", "centralized params")
SUPERSEDED_TABLES = ("tab_main.tex", "tab_main_groups.tex", "tab_last_round.tex", "tab_hyperparams.tex",
                     "tab_asymmetries.tex", "tab_runs_superseded.tex")
SUPERSEDED_FIGURES = ("fig_training_curves.pdf", "fig_group_bars.pdf")
# Reading rule of Phase 0, fixed before the check (campaign design Section 8, Phase 0): a ratio of the
# item table's mean absolute value to its initial scale of at most 0.25 reads "collapsed".
COLLAPSE_RULE = 0.25

# Superseded macros whose comment does not name their run (checked against numbers.tex by superseded()):
# run metadata of the three BPR-family runs, results and configuration of those runs, and the
# parameter counts derived from their dimensions. Macros derived only from the PFedRec runs or from
# PFedRec's architecture are not in the list (PeakToTailPfedrec, CacheMissesPfedrec, StaleAfterBestPct,
# BytesUploadPfedrec, ParamsPfedrecGlobal, ParamsPfedrecLocal, DimPfedrec).
SUPERSEDED_EXTRA: Tuple[str, ...] = (
    "RunBaselineCommit", "RunBaselineBestRound", "RunBaselineHours",
    "RunPersonalizedCommit", "RunPersonalizedBestRound", "RunPersonalizedHours",
    "RunAdaptiveCommit", "RunAdaptiveBestRound", "RunAdaptiveHours",
    "GainPersonalizedVsBaselinePct", "GainPersonalizedVsBaselineSparsePct",
    "PeakToTailBaseline", "PeakToTailPersonalized", "PeakToTailAdaptive",
    "AfterBestUsersPersonalized", "AfterBestPctPersonalized", "BeforeBestUsersPersonalized",
    "AfterBestUsersAdaptive", "AfterBestPctAdaptive", "BeforeBestUsersAdaptive",
    "CacheMissesAdaptive", "ProximalMu", "PrototypeMomentum", "ContrastiveLambda",
    "RunManifestTrainNegatives", "RunFinalEvalRound", "DimMf", "MlpHidden",
    "BytesUploadBaseline", "BytesUploadPersonalized", "BytesUploadAdaptive", "BytesUploadRatioBaselinePfedrec",
    "ParamsBaselineGlobal", "ParamsSplitGlobal", "ParamsAdaptiveLocal", "ParamsPersonalMlp",
    "ParamsAdaptiveUploadExtra", "ParamsPerInteractionSparse", "ParamsPerInteractionMedium",
    "ParamsPerInteractionDense",
)

# Facts of the v2 method code (verified in the code; sources in the header comment of
# tab_rev_asymmetries.tex).
ITEM_TABLE_INIT: Dict[str, str] = {
    "baseline": "Xavier-uniform, one draw shared by the three",
    "personalized": "Xavier-uniform, one draw shared by the three",
    "pfedrec": "normal (default of an embedding layer)",
    "adaptive_sum": "Xavier-uniform, one draw shared by the three",
}
NEGATIVES_REDRAWN: Dict[str, str] = {
    "baseline": "at every batch of every local epoch",
    "personalized": "at every batch of every local epoch",
    "pfedrec": "once per participation",
    "adaptive_sum": "at every batch of every local epoch",
}

# The registered grid (GRID.json) and the bundle files of protocol v2.
GRID_FILE = "results/federated_v2/tuning_seed7/GRID.json"
GRID_EXT_FILE = TUNING_DIR + "/GRID_EXT.json"
BUNDLE_INDEX = "data/derived_v2/index_v2.json"
BUNDLE_MAPPING = "data/derived_v2/mapping.json"
SPLIT_META = "data/derived_v2/split_v2.json"
SPLIT_ARRAYS = "data/derived_v2/split_v2.npz"
QUEUE_FILE = FINAL + "/QUEUE.json"
TUNING_README = "results/federated_v2/tuning_seed7/README.md"
# The registered sentences define "sparse" as "18-28 training items" (final-runs README 7.8); the
# generator refuses a split whose sparse users have other bounds.
REGISTERED_SPARSE_RANGE = (18, 28)
# Users whose as-cited (module) fusion layer starts with a negative weight on the CF score at the
# tuning seed: documented literal of the tuning registration (README section 2.3, "3008/6040 ...
# (49.8%)"), checked against that file by fusion_negative_share().
FUSION_NEGATIVE_USERS, FUSION_USERS = 3008, 6040
BPR_CONFIGS = ("baseline", "personalized", "adaptive_sum", "adaptive_module")

# The four v2 methods: file, and the module constants this generator relies on, as they were at the
# registered final runs (no change since 3af9eef). load_v2 parses the files and refuses a difference,
# so that the upload counts of tab_rev_params_comm.tex cannot silently describe other code.
V2_METHOD_FILES: Dict[str, str] = {
    "baseline": "federated-baseline-cf/federated_baseline_cf/v2_method.py",
    "personalized": "federated-personalized-cf/federated_personalized_cf/v2_method.py",
    "pfedrec": "federated-pfedrec/federated_pfedrec/v2_method.py",
    "adaptive_sum": "federated-adaptive-personalized-cf/federated_adaptive_personalized_cf/v2_method.py",
}
V2_METHOD_SYMBOLS: Dict[str, Dict[str, Any]] = {
    "baseline": {"USER_KEYS": ("user_embeddings.weight", "user_bias.weight"),
                 "SHARED_KEYS": ("item_embeddings.weight", "item_bias.weight", "global_bias")},
    "personalized": {"GLOBAL_KEYS": ("item_embeddings.weight", "item_bias.weight", "global_bias"),
                     "PRIVATE_KEYS": ("local_user_row", "local_user_bias")},
    "pfedrec": {"GLOBAL_KEYS": ("embedding_item.weight", "affine_output.bias"),
                "PRIVATE_KEYS": ("affine_output.weight",)},
    "adaptive_sum": {"GLOBAL_KEYS": ("item_embeddings.weight", "item_bias.weight", "global_bias"),
                     "UPLOAD_KEY": "user_prototype"},
}


class V2IntegrityError(RuntimeError):
    """A result file of the revised protocol failed an integrity check; nothing may be generated."""


@dataclass(frozen=True)
class V2Data:
    """The committed result files of the revised-protocol comparison, as read by :func:`load_v2`.

    Attributes
    ----------
    main : List[Dict[str, str]]
        Rows of ``MAIN_TABLE.csv``.
    comparisons : List[Dict[str, str]]
        Rows of ``COMPARISONS.csv``.
    curves : List[Dict[str, str]]
        Rows of ``LEARNING_CURVES.csv``.
    analysis : Dict[str, Any]
        ``ANALYSIS.json``.
    plan : Dict[str, Any]
        ``PLAN.json``.
    selected : Dict[str, Any]
        ``SELECTED.json`` of the tuning.
    tuning : List[Dict[str, str]]
        Rows of ``TUNING_TABLE.csv``.
    phase0 : Dict[str, Dict[str, Any]]
        The four Phase 0 files, keys ``baseline_best``, ``baseline_last``, ``adaptive_best``,
        ``adaptive_last``.
    grid, grid_ext : Dict[str, Any]
        ``GRID.json`` (registered grid) and ``GRID_EXT.json`` (after the edge rule) of the tuning.
    bundle : Dict[str, Any]
        ``index_v2.json`` of the protocol v2 data bundle with ``num_items`` and ``num_users`` of its
        ``mapping.json``.
    methods : Dict[str, Dict[str, Any]]
        Module constants of the four ``v2_method.py`` files (``V2_METHOD_SYMBOLS`` keys, plus
        ``CITED_SETTINGS`` for Adaptive).
    root : Path, optional
        Repository root; run-level files (split arrays, the runs' ``results.json``, ``RUN.json``,
        ``QUEUE.json``, the tuning README) are read from it, and checked, when macros are built.
    """

    main: List[Dict[str, str]]
    comparisons: List[Dict[str, str]]
    curves: List[Dict[str, str]]
    analysis: Dict[str, Any]
    plan: Dict[str, Any]
    selected: Dict[str, Any]
    tuning: List[Dict[str, str]]
    phase0: Dict[str, Dict[str, Any]]
    grid: Dict[str, Any] = field(default_factory=dict)
    grid_ext: Dict[str, Any] = field(default_factory=dict)
    bundle: Dict[str, Any] = field(default_factory=dict)
    methods: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    root: Optional[Path] = None

    def __post_init__(self) -> None:
        if set(self.phase0) != set(PHASE0_FILES):
            raise V2IntegrityError(f"phase0 must hold {sorted(PHASE0_FILES)}, got {sorted(self.phase0)}")


# ----------------------------------------------------------------------------
# Number formats (same output as build_assets.py)
# ----------------------------------------------------------------------------
def f4(x: float) -> str:
    """Four decimals."""
    return f"{x:.4f}"


def signed(x: float, nd: int = 4) -> str:
    """Signed number; negatives are boxed so that TeX never breaks a line after the minus."""
    s = f"{x:+.{nd}f}"
    return rf"\mbox{{{s}}}" if x < 0 else s


def ci(lo: float, hi: float, nd: int = 4) -> str:
    """Interval ``\\mbox{[lo, hi]}`` with signed bounds."""
    return rf"\mbox{{[{lo:+.{nd}f}, {hi:+.{nd}f}]}}"


def pfmt(p: Optional[float], structural: bool = False) -> str:
    """Format a p-value as ``build_assets.pfmt``; structural W^- = 0 cases are labelled, not printed."""
    if structural:
        return r"W$^-$=0"
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p == 0.0:
        return r"$<10^{-300}$"
    if p < 1e-10:
        return r"$<10^{-10}$"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    if p >= 0.9995:
        return "1.0"
    return f"{p:.3g}"


def gfmt(x: float) -> str:
    """Shortest plain form of a hyper-parameter value (1.28, 0.4, 20)."""
    return f"{float(x):g}"


# ----------------------------------------------------------------------------
# Loading and integrity
# ----------------------------------------------------------------------------
def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _module_constants(path: Path, names: Sequence[str]) -> Dict[str, Any]:
    """Literal values of module-level assignments in a Python file (read with ``ast``, not imported)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: Dict[str, Any] = {}
    for node in tree.body:
        targets: List[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id in names:
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except ValueError as exc:
                    raise V2IntegrityError(f"{path}: {target.id} is not a literal") from exc
    return found


def _load_methods(root: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    for c, rel in V2_METHOD_FILES.items():
        names = list(V2_METHOD_SYMBOLS[c]) + (["CITED_SETTINGS"] if c == "adaptive_sum" else [])
        out[c] = _module_constants(root / rel, names)
    return out


def _load_bundle(root: Path) -> Dict[str, Any]:
    bundle = dict(_read_json(root / BUNDLE_INDEX))
    mapping = _read_json(root / BUNDLE_MAPPING)
    bundle["num_items"] = int(mapping["num_items"])
    bundle["num_users"] = int(mapping["num_users"])
    return bundle


def _phase0_path(key: str) -> str:
    module, run, state = PHASE0_FILES[key]
    return f"results/federated/{module}/{run}/phase0/global_state_scale_{state}.json"


def load_v2(root: Path) -> V2Data:
    """Read the result files of the revised-protocol comparison and check their integrity.

    Parameters
    ----------
    root : Path
        Repository root.

    Returns
    -------
    V2Data
        The parsed files.

    Raises
    ------
    V2IntegrityError
        If a file is missing or any check of :func:`check_integrity` fails.
    """
    root = Path(root)
    try:
        data = V2Data(
            main=_read_csv(root / ANALYSIS_DIR / "MAIN_TABLE.csv"),
            comparisons=_read_csv(root / ANALYSIS_DIR / "COMPARISONS.csv"),
            curves=_read_csv(root / ANALYSIS_DIR / "LEARNING_CURVES.csv"),
            analysis=_read_json(root / ANALYSIS_DIR / "ANALYSIS.json"),
            plan=_read_json(root / FINAL / "PLAN.json"),
            selected=_read_json(root / TUNING_DIR / "SELECTED.json"),
            tuning=_read_csv(root / TUNING_DIR / "TUNING_TABLE.csv"),
            phase0={key: _read_json(root / _phase0_path(key)) for key in PHASE0_FILES},
            grid=_read_json(root / GRID_FILE),
            grid_ext=_read_json(root / GRID_EXT_FILE),
            bundle=_load_bundle(root),
            methods=_load_methods(root),
            root=root,
        )
    except FileNotFoundError as exc:
        raise V2IntegrityError(f"result file missing: {exc.filename}") from exc
    check_integrity(root, data)
    return data


def _close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_integrity(root: Path, data: V2Data) -> None:
    """Refuse result files that changed after the analysis or contradict the registration.

    Checks, in order: every file of ``ANALYSIS.json`` ``inputs_sha256`` hashes to its recorded
    value; ``SELECTED.json`` and ``TUNING_TABLE.csv`` hash to the values recorded in ``PLAN.json``;
    ``readme_rules_sha256`` of the analysis equals that of the plan; fifteen items, all classified
    ``a``, the same (configuration, seed) pairs as the plan; ``MAIN_TABLE.csv`` has 144 rows; every
    verdict is a registered code; every binding row exists once and carries a verdict; the verdicts
    of ``ANALYSIS.json`` equal those of ``COMPARISONS.csv`` and the overall H1 verdict follows the
    registered rule; means and standard deviations of ``MAIN_TABLE.csv`` and the mean differences
    of ``COMPARISONS.csv`` agree with their per-seed values; the ItemPop rows equal
    ``ANALYSIS.json`` ``itempop``; each Phase 0 file describes the checkpoint of its directory;
    ``GRID_EXT.json`` hashes to the ``grid_sha256`` of ``SELECTED.json`` and ``GRID.json`` is its
    registered part (every point without ``extension``); the bundle index carries the contract of
    the analysis, its own canonical hash, and the hash of ``mapping.json``; the module constants of
    the four ``v2_method.py`` files are ``V2_METHOD_SYMBOLS``.

    Parameters
    ----------
    root : Path
        Repository root.
    data : V2Data
        The parsed files.

    Raises
    ------
    V2IntegrityError
        On the first failed check.
    """
    root = Path(root)
    analysis, plan = data.analysis, data.plan
    # 1. inputs of the analysis unchanged since it ran
    inputs = analysis.get("inputs_sha256") or {}
    if not inputs:
        raise V2IntegrityError("ANALYSIS.json has no inputs_sha256")
    for rel in sorted(inputs):
        path = root / rel
        if not path.is_file():
            raise V2IntegrityError(f"input of the analysis missing: {rel} (ANALYSIS.json inputs_sha256)")
        if _sha256(path) != inputs[rel]:
            raise V2IntegrityError(f"sha256 of {rel} differs from ANALYSIS.json inputs_sha256: "
                                   "the file changed after the analysis was run")
    # 2. tuning files as recorded by the plan
    for key, rel in (("selected", TUNING_DIR + "/SELECTED.json"), ("table", TUNING_DIR + "/TUNING_TABLE.csv")):
        if plan.get(f"{key}_file") != rel:
            raise V2IntegrityError(f"PLAN.json {key}_file is {plan.get(key + '_file')!r}, expected {rel}")
        if _sha256(root / rel) != plan.get(f"{key}_sha256"):
            raise V2IntegrityError(f"sha256 of {rel} differs from PLAN.json {key}_sha256")
    # 3. same registered rules
    if analysis.get("readme_rules_sha256") != plan.get("readme_rules_sha256"):
        raise V2IntegrityError("readme_rules_sha256 of ANALYSIS.json differs from that of PLAN.json")
    # 4. fifteen classified items
    items = analysis.get("items") or []
    if len(items) != N_ITEMS:
        raise V2IntegrityError(f"ANALYSIS.json has {len(items)} items, registered {N_ITEMS}")
    for item in items:
        if item.get("classification") != "a":
            raise V2IntegrityError(f"item {item.get('index')} ({item.get('configuration')}, seed {item.get('seed')}) "
                                   f"has classification {item.get('classification')!r}; every item must be "
                                   "classified (a) before a number is cited")
    pairs = sorted((str(i["configuration"]), int(i["seed"])) for i in items)
    planned = sorted((str(r["configuration"]), int(r["seed"])) for r in plan.get("runs", []))
    if pairs != planned or len(set(pairs)) != N_ITEMS:
        raise V2IntegrityError("the items of ANALYSIS.json are not the fifteen runs of PLAN.json")
    # 5. main table size
    if len(data.main) != MAIN_ROWS:
        raise V2IntegrityError(f"MAIN_TABLE.csv has {len(data.main)} rows, expected {MAIN_ROWS}")
    # 6. registered verdict codes
    for row in data.comparisons:
        if row.get("verdict") not in REGISTERED_VERDICTS:
            raise V2IntegrityError(f"verdict {row.get('verdict')!r} of COMPARISONS.csv ({row.get('family')} "
                                   f"{row.get('a')} - {row.get('b')}, {row.get('group')}) is not a registered code")
    # 7. binding rows exist once and carry a verdict
    for family, a, b, group in BINDING_ROWS:
        hits = [r for r in data.comparisons
                if (r.get("family"), r.get("a"), r.get("b"), r.get("group")) == (family, a, b, group)]
        if len(hits) != 1:
            raise V2IntegrityError(f"binding row {family} {a} - {b} ({group}) occurs {len(hits)} times "
                                   "in COMPARISONS.csv, registered once")
        if hits[0].get("verdict") in ("", None):
            raise V2IntegrityError(f"binding row {family} {a} - {b} ({group}) has no verdict")
    # 8. the verdicts of ANALYSIS.json are those of COMPARISONS.csv
    verdicts = analysis.get("verdicts") or {}
    listed: List[Tuple[str, Dict[str, Any]]] = [("H1", v) for v in verdicts.get("H1", {}).get("comparisons", [])]
    if "H2" in verdicts:
        listed.append(("H2", verdicts["H2"]))
    for family in ("H2_group", "placement", "floor_all", "floor_sparse"):
        listed += [(family, v) for v in verdicts.get(family, [])]
    keys = sorted((f, v.get("a"), v.get("b"), v.get("group")) for f, v in listed)
    if keys != sorted(BINDING_ROWS):
        raise V2IntegrityError("the verdicts of ANALYSIS.json do not cover exactly the binding rows")
    for family, v in listed:
        row = comparison(data, family, v["a"], v["b"], v["group"])
        if row["verdict"] != v.get("verdict"):
            raise V2IntegrityError(f"verdict of {family} {v['a']} - {v['b']} ({v['group']}): ANALYSIS.json "
                                   f"{v.get('verdict')!r}, COMPARISONS.csv {row['verdict']!r}")
    h1 = verdicts.get("H1", {})
    h1_rows = [comparison(data, *key)["verdict"] for key in BINDING_ROWS if key[0] == "H1"]
    counts = Counter(h1_rows)
    if {k: int(h1.get("counts", {}).get(k, -1)) for k in ("supported", "refuted", "inconclusive", "invalid")} != \
            {k: counts.get(k, 0) for k in ("supported", "refuted", "inconclusive", "invalid")}:
        raise V2IntegrityError("H1 counts of ANALYSIS.json differ from the H1 verdicts of COMPARISONS.csv")
    if h1.get("adaptive_sum_diverged_seeds"):
        expected = "not_supported_adaptive_diverged"
    elif "refuted" in h1_rows:
        expected = "refuted"
    elif all(v == "supported" for v in h1_rows):
        expected = "supported"
    else:
        expected = "undecided"
    if h1.get("overall") != expected:
        raise V2IntegrityError(f"overall H1 verdict of ANALYSIS.json is {h1.get('overall')!r}; the registered "
                               f"rule (README 7.2) gives {expected!r}")
    # 9. internal consistency of the two tables
    for row in data.main:
        if row["valid_seeds"] == "3":
            vals = [float(row[f"value_seed{s}"]) for s in SEEDS]
            if not (_close(statistics.mean(vals), float(row["mean_over_seeds"]))
                    and _close(statistics.stdev(vals), float(row["sd_over_seeds"]))):
                raise V2IntegrityError(f"MAIN_TABLE.csv {row['configuration']} {row['target']} {row['group']} "
                                       f"{row['metric']}: mean or SD differs from the per-seed values")
        elif row["configuration"] == "itempop":
            ref = analysis.get("itempop", {}).get(row["target"], {}).get(row["group"], {}).get(row["metric"])
            if ref is None or not _close(float(row["mean_over_seeds"]), float(ref), 1e-12):
                raise V2IntegrityError(f"MAIN_TABLE.csv ItemPop {row['target']} {row['group']} {row['metric']} "
                                       "differs from ANALYSIS.json itempop")
        else:
            raise V2IntegrityError(f"MAIN_TABLE.csv {row['configuration']} {row['target']} {row['group']} "
                                   f"{row['metric']}: {row['valid_seeds']!r} valid seeds, registered 3")
    for row in data.comparisons:
        if row.get("verdict") == "invalid":
            continue
        d = [float(row[f"d_seed{s}"]) for s in SEEDS]
        if not _close(statistics.mean(d), float(row["mean_diff_ndcg"])):
            raise V2IntegrityError(f"COMPARISONS.csv {row['family']} {row['a']} - {row['b']} ({row['group']}): "
                                   "mean_diff_ndcg differs from the mean of the per-seed differences")
    # 10. Phase 0 files describe the checkpoints of their directories
    scales = set()
    for key, (module, run, state) in PHASE0_FILES.items():
        p0 = data.phase0[key]
        if p0.get("path") != f"results/federated/{module}/{run}/global_state_{state}.pt":
            raise V2IntegrityError(f"{_phase0_path(key)} describes {p0.get('path')!r}, not the {state} state of {run}")
        tensor = _tensor(p0, "item_embeddings.weight", key)
        scales.add(round(float(tensor["xavier_mean_abs"]), 12))
    if len(scales) != 1:
        raise V2IntegrityError(f"the Phase 0 files disagree on the initial scale of the item table: {sorted(scales)}")
    # 11. the tuning grid: extended grid as selected, registered grid = its points without extension
    if data.selected.get("grid_file") != GRID_EXT_FILE \
            or _sha256(root / GRID_EXT_FILE) != data.selected.get("grid_sha256"):
        raise V2IntegrityError(f"{GRID_EXT_FILE} is not the grid of SELECTED.json (grid_file / grid_sha256)")
    for c in CONFIGS:
        ext = data.grid_ext.get("configurations", {}).get(c, {}).get("points", [])
        reg = data.grid.get("configurations", {}).get(c, {}).get("points", [])
        if not ext or [pt for pt in ext if not pt.get("extension")] != reg:
            raise V2IntegrityError(f"{GRID_FILE} of {c} is not the registered part of {GRID_EXT_FILE}")
    # 12. the data bundle of the analysis
    index = {k: v for k, v in data.bundle.items() if k not in ("num_items", "num_users", "contract_sha256")}
    canonical = hashlib.sha256(json.dumps(index, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    contract = analysis.get("bundle_contract")
    if data.bundle.get("contract_sha256") != contract or canonical != contract:
        raise V2IntegrityError(f"{BUNDLE_INDEX} is not the bundle of the analysis (contract)")
    if _sha256(root / BUNDLE_MAPPING) != data.bundle.get("mapping_sha256"):
        raise V2IntegrityError(f"sha256 of {BUNDLE_MAPPING} differs from mapping_sha256 of {BUNDLE_INDEX}")
    # 13. the v2 method code the parameter counts describe
    for c, symbols in V2_METHOD_SYMBOLS.items():
        got = data.methods.get(c, {})
        for name, value in symbols.items():
            if got.get(name) != value:
                raise V2IntegrityError(f"{V2_METHOD_FILES[c]}: {name} is {got.get(name)!r}, the generator counts "
                                       f"the keys {value!r}; update V2_METHOD_SYMBOLS and the upload table")


def _tensor(p0: Dict[str, Any], name: str, key: str) -> Dict[str, Any]:
    hits = [t for t in p0.get("tensors", []) if t.get("name") == name]
    if len(hits) != 1:
        raise V2IntegrityError(f"{_phase0_path(key)} has {len(hits)} entries for tensor {name}")
    return hits[0]


# ----------------------------------------------------------------------------
# Accessors
# ----------------------------------------------------------------------------
def comparison(data: V2Data, family: str, a: str, b: str, group: str) -> Dict[str, str]:
    """The one row of ``COMPARISONS.csv`` with this family, pair and group.

    Parameters
    ----------
    data : V2Data
        The parsed files.
    family, a, b, group : str
        Keys of the row (``b`` is ``itempop`` for the floor rows).

    Returns
    -------
    Dict[str, str]
        The CSV row.

    Raises
    ------
    V2IntegrityError
        If no row or more than one row matches.
    """
    hits = [r for r in data.comparisons
            if (r.get("family"), r.get("a"), r.get("b"), r.get("group")) == (family, a, b, group)]
    if len(hits) != 1:
        raise V2IntegrityError(f"COMPARISONS.csv has {len(hits)} rows for {family} {a} - {b} ({group})")
    return hits[0]


def main_value(data: V2Data, configuration: str, target: str, group: str, metric: str) -> Tuple[float, float]:
    """Mean and standard deviation over the three seeds of one cell of ``MAIN_TABLE.csv``.

    Parameters
    ----------
    data : V2Data
        The parsed files.
    configuration : str
        One of the five configurations or ``itempop`` (SD 0).
    target : str
        ``test`` or ``valid``.
    group : str
        ``all``, ``sparse``, ``medium`` or ``dense``.
    metric : str
        ``ndcg10``, ``hr10`` or ``mrr``.

    Returns
    -------
    Tuple[float, float]
        ``(mean_over_seeds, sd_over_seeds)``.

    Raises
    ------
    V2IntegrityError
        If the cell does not exist exactly once.
    """
    hits = [r for r in data.main if (r["configuration"], r["target"], r["group"], r["metric"])
            == (configuration, target, group, metric)]
    if len(hits) != 1:
        raise V2IntegrityError(f"MAIN_TABLE.csv has {len(hits)} rows for {configuration} {target} {group} {metric}")
    return float(hits[0]["mean_over_seeds"]), float(hits[0]["sd_over_seeds"])


def _cell(configuration: str, target: str, group: str, metric: str) -> str:
    return f"MAIN_TABLE.csv configuration={configuration} target={target} group={group} metric={metric}"


def _row_source(row: Dict[str, str]) -> str:
    return f"COMPARISONS.csv family={row['family']} {row['a']} - {row['b']} group={row['group']}"


def p_in_direction(row: Dict[str, str]) -> Tuple[str, str]:
    """The p value a verdict rests on, formatted, and the column it comes from.

    One-sided families (H1, H2, H2 by group): the Holm-adjusted p in the direction of the verdict
    (``holm_greater`` for "supported", ``holm_less`` for "refuted"; the sign of the mean difference
    otherwise). Placement and floor: the Holm-adjusted two-sided p. Descriptive rows: the
    unadjusted two-sided p (no Holm family).

    Parameters
    ----------
    row : Dict[str, str]
        A row of ``COMPARISONS.csv``.

    Returns
    -------
    Tuple[str, str]
        ``(formatted p, source column with its reading)``.
    """
    value, reading, structural = registered_p(row)
    return pfmt(value, structural), reading


def registered_p(row: Dict[str, str]) -> Tuple[float, str, bool]:
    """The p value a verdict rests on, unformatted: ``(p, column with its reading, structural W = 0)``.

    Same choice as :func:`p_in_direction` (one-sided Holm in the direction of the verdict for H1 /
    H2 / H2 by group, two-sided Holm for placement and floor, unadjusted two-sided for descriptive
    rows; Holm over a family of one member is the unadjusted p).
    """
    family = row["family"]
    w_plus, w_minus = float(row["w_plus"]), float(row["w_minus"])
    if family in ONE_SIDED:
        if row["verdict"] == "supported":
            greater = True
        elif row["verdict"] == "refuted":
            greater = False
        else:
            greater = float(row["mean_diff_ndcg"]) >= 0
        column = "holm_greater" if greater else "holm_less"
        structural = (w_minus == 0) if greater else (w_plus == 0)
        reading = f"{column} (one-sided, Holm over {HOLM_SIZE[family]}, direction of the verdict)"
    elif family in TWO_SIDED:
        column = "holm_two_sided"
        structural = w_plus == 0 or w_minus == 0
        reading = f"holm_two_sided (Holm over {HOLM_SIZE[family]})"
    elif family == "descriptive":
        column = "p_two_sided"
        structural = w_plus == 0 or w_minus == 0
        reading = "p_two_sided (unadjusted; descriptive row, no Holm family)"
    else:
        raise V2IntegrityError(f"no registered p for family {family}")
    if row[column] in ("", None):
        raise V2IntegrityError(f"{_row_source(row)}: {column} is empty")
    return float(row[column]), reading, structural


def pexact(p: float) -> str:
    """A p value as the registered record prints it: four significant digits below 1e-3
    (``$3.469\\times10^{-15}$``), four decimals otherwise (``0.0169``), ``$<10^{-300}$`` for 0."""
    if p == 0.0:
        return r"$<10^{-300}$"
    if p < 1e-3:
        m, e = f"{p:.3e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    return f"{p:.4f}"


def _comparison_name(row: Dict[str, str]) -> str:
    return f"{MACRO_CONFIG[row['a']]}Vs{MACRO_CONFIG[row['b']]}{GROUP_SUFFIX[row['group']]}"


# ----------------------------------------------------------------------------
# Macros
# ----------------------------------------------------------------------------
def v2_macros(data: V2Data) -> List[Tuple[str, str, str]]:
    """Every ``Rev*`` / ``Coll*`` macro of ``tables/numbers.tex``.

    Parameters
    ----------
    data : V2Data
        The checked files.

    Returns
    -------
    List[Tuple[str, str, str]]
        ``(name, value, comment)``; the comment names the source file and key.
    """
    out: List[Tuple[str, str, str]] = []

    def add(name: str, value: str, comment: str) -> None:
        if not (name.isalpha() and name.startswith(V2_PREFIXES)):
            raise ValueError(f"invalid macro name {name}")
        out.append((name, value, comment))

    # main table (test item) and the validation item of the same runs
    for c in CONFIGS + ("itempop",):
        mc = MACRO_CONFIG[c]
        for g in GROUPS:
            mean, sd = main_value(data, c, "test", g, "ndcg10")
            add(f"RevNdcg{mc}{GROUP_SUFFIX[g]}", f4(mean), _cell(c, "test", g, "ndcg10") + " mean_over_seeds")
            if c != "itempop":
                add(f"RevSdNdcg{mc}{GROUP_SUFFIX[g]}", f4(sd), _cell(c, "test", g, "ndcg10") + " sd_over_seeds")
        for metric, part in (("hr10", "Hr"), ("mrr", "Mrr")):
            mean, sd = main_value(data, c, "test", "all", metric)
            add(f"Rev{part}{mc}", f4(mean), _cell(c, "test", "all", metric) + " mean_over_seeds")
            if c != "itempop":
                add(f"RevSd{part}{mc}", f4(sd), _cell(c, "test", "all", metric) + " sd_over_seeds")
        add(f"RevValidNdcg{mc}", f4(main_value(data, c, "valid", "all", "ndcg10")[0]),
            _cell(c, "valid", "all", "ndcg10") + " mean_over_seeds (validation item of the final runs)")

    # registered comparisons and the descriptive variant rows
    for key in BINDING_ROWS + DESCRIPTIVE_ROWS:
        row = comparison(data, *key)
        name = _comparison_name(row)
        src = _row_source(row)
        add(f"RevD{name}", signed(float(row["mean_diff_ndcg"])), f"{src} mean_diff_ndcg")
        add(f"RevCi{name}", ci(float(row["ci95_bind_low"]), float(row["ci95_bind_high"])),
            f"{src} ci95_bind_low, ci95_bind_high (binding interval with the between-seed term)")
        p, reading = p_in_direction(row)
        add(f"RevP{name}", p, f"{src} {reading}")
        if row["a"] == "baseline" and row["b"] == "itempop":
            add(f"RevHrD{name}", signed(float(row["mean_diff_hr"])), f"{src} mean_diff_hr")
            add(f"RevHrCi{name}", _interval(row, "ci95_boot_hr_low", "ci95_boot_hr_high"),
                f"{src} ci95_boot_hr_low, ci95_boot_hr_high (bootstrap over users, descriptive)")
    h1 = data.analysis["verdicts"]["H1"]
    add("RevHOneSupported", str(int(h1["counts"]["supported"])), "ANALYSIS.json verdicts.H1.counts.supported")
    add("RevHOneRefuted", str(int(h1["counts"]["refuted"])), "ANALYSIS.json verdicts.H1.counts.refuted")

    # design facts of the final runs and the tuning
    seeds = sorted({int(r["seed"]) for r in data.plan["runs"]})
    add("RevSeeds", ", ".join(str(s) for s in seeds), "PLAN.json runs[*].seed")
    add("RevTuningSeed", str(int(data.selected["seed"])), "SELECTED.json seed")
    for g in ("sparse", "medium", "dense"):
        n = {int(r["n_users"]) for r in data.main if r["group"] == g}
        if len(n) != 1:
            raise V2IntegrityError(f"MAIN_TABLE.csv n_users of group {g} not unique: {sorted(n)}")
        add(f"RevN{GROUP_SUFFIX[g]}", f"{n.pop():,}", f"MAIN_TABLE.csv n_users, group={g}")
    add("RevTuningPoints", str(len(data.tuning)), "TUNING_TABLE.csv rows (valid tuning points)")
    add("RevGridPointsRegistered", str(sum(1 for r in data.tuning if r["extension"] == "")),
        "TUNING_TABLE.csv rows with empty extension (registered grid, before the edge rule)")
    # Baseline and Personalized at the grid points they share: a description on the validation item of
    # the tuning seed, added after the results were known (Section 6.4); it decides nothing.
    matched = matched_tuning_differences(data, "baseline", "personalized")
    matched_src = ("TUNING_TABLE.csv valid_ndcg10, personalized - baseline at the points with the same "
                   "hp_local_epochs, hp_lr and item_aggregation (descriptive, tuning seed)")
    add("RevMatchedGridPoints", str(len(matched)), matched_src + ": number of shared points")
    add("RevMatchedPersonalizedHigher", str(sum(1 for d in matched.values() if d > 0)),
        matched_src + ": points with a positive difference")
    for c in ("baseline", "personalized"):
        point = str(data.selected["selected"][c]["point"])
        if point not in matched:
            raise V2IntegrityError(f"the selected point {point} of {c} is not a shared grid point")
        add(f"RevMatchedDiffAt{MACRO_CONFIG[c]}Sel", signed(matched[point]),
            matched_src + f": at the point selected by {c} ({point})")
    for c in CONFIGS:
        sel = data.selected["selected"][c]
        mc = MACRO_CONFIG[c]
        settings = sel["settings"]
        add(f"RevSel{mc}K", str(int(settings["local_epochs"])), f"SELECTED.json selected.{c}.settings.local_epochs")
        add(f"RevSel{mc}Lr", gfmt(settings["lr"]), f"SELECTED.json selected.{c}.settings.lr")
        if c == "pfedrec":
            add(f"RevSel{mc}LrEta", gfmt(settings["lr_eta"]), f"SELECTED.json selected.{c}.settings.lr_eta")
        else:
            add(f"RevSel{mc}Agg", _agg(sel["item_aggregation"]), f"SELECTED.json selected.{c}.item_aggregation")
        add(f"RevTuneValidNdcg{mc}", f4(float(sel["valid_ndcg10"])), f"SELECTED.json selected.{c}.valid_ndcg10")
    add("RevTuneItempopValid", f4(float(data.selected["itempop"]["overall"]["valid_ndcg10"])),
        "SELECTED.json itempop.overall.valid_ndcg10")
    preds = data.analysis["predictions"]
    add("RevPredictionsHeld", str(sum(1 for p in preds.values() if p["verdict"] == "true")),
        "ANALYSIS.json predictions: number with verdict 'true'")
    add("RevPredictionsTotal", str(len(preds)), "ANALYSIS.json predictions: number of registered predictions")
    add("RevPredictionsIndistinguishable", str(sum(1 for p in preds.values() if p["verdict"] == "indistinguishable")),
        "ANALYSIS.json predictions: number with verdict 'indistinguishable'")
    f10 = preds["F10"]
    add("RevFTenDelta", signed(float(f10["delta"])), "ANALYSIS.json predictions.F10.delta")
    add("RevFTenSe", f4(float(f10["se_delta"])), "ANALYSIS.json predictions.F10.se_delta")
    first = [float(r["train_loss"]) for r in data.curves if r["configuration"] == "baseline" and r["round"] == "1"]
    last = [float(r["train_loss"]) for r in data.curves if r["configuration"] == "baseline" and r["round"] == "100"]
    if len(first) != len(SEEDS) or len(last) != len(SEEDS):
        raise V2IntegrityError("LEARNING_CURVES.csv lacks round 1 or round 100 of a Baseline seed")
    add("RevBaselineLossFirst", f4(statistics.mean(first)),
        "LEARNING_CURVES.csv configuration=baseline round=1 train_loss, mean over seeds")
    add("RevBaselineLossLastMin", f4(min(last)),
        "LEARNING_CURVES.csv configuration=baseline round=100 train_loss, min over seeds")
    add("RevBaselineLossLastMax", f4(max(last)),
        "LEARNING_CURVES.csv configuration=baseline round=100 train_loss, max over seeds")
    add("RevPenaltyUsers", str(PENALTY_USERS),
        "documented literal: docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md Section 6 "
        "(users under the n < 20 penalty of Adaptive, revised-protocol statistics)")
    add("RevPenaltyUsersOriginal", str(PENALTY_USERS_ORIGINAL),
        "documented literal: same place (the same penalty with the original-protocol statistics)")

    # configuration of the revised-protocol methods, the grid, and the upload sizes
    out.extend(_revised_config_macros(data))
    params = v2_params(data)
    for c in ("baseline", "personalized", "pfedrec", "adaptive_sum"):
        mc = MACRO_CONFIG[c]
        src = f"derived (tab_rev_params_comm.tex): {params[c]['how']}"
        add(f"RevParamsGlobal{mc}", f"{params[c]['global']:,}", f"{src}; aggregated parameters")
        add(f"RevParamsPrivate{mc}", f"{params[c]['private']:,}", f"{src}; parameters kept on the device")
        add(f"RevParamsUpload{mc}", f"{params[c]['upload']:,}", f"{src}; values sent per participation")
        add(f"RevBytesUpload{mc}", f"{4 * params[c]['upload'] / 1024:,.0f}",
            f"{src}; upload x 4 bytes (float32), KiB, not measured on the wire")
    add("RevParamsPersonalMlp", f"{params['adaptive_sum']['mlp']:,}",
        "derived: PersonalMLP RevDimBpr -> RevMlpHidden -> 1 (Linear layers with bias; "
        "DualPersonalizedBPRMF.personal_mlp)")
    out.extend(_run_level_macros(data, int(params["adaptive_sum"]["mlp"])))

    # Phase 0: scale of the shared item table in the two saved checkpoints
    for key in PHASE0_FILES:
        module, _run, state = PHASE0_FILES[key]
        t = _tensor(data.phase0[key], "item_embeddings.weight", key)
        part = module.capitalize() + state.capitalize()
        add(f"CollRatio{part}", f4(float(t["ratio_to_xavier"])),
            f"{_phase0_path(key)} tensors[item_embeddings.weight].ratio_to_xavier")
        add(f"CollMeanAbs{part}", f"{float(t['mean_abs']):.6f}",
            f"{_phase0_path(key)} tensors[item_embeddings.weight].mean_abs")
    t = _tensor(data.phase0["baseline_best"], "item_embeddings.weight", "baseline_best")
    add("CollInitScale", f"{float(t['xavier_mean_abs']):.6f}",
        f"{_phase0_path('baseline_best')} tensors[item_embeddings.weight].xavier_mean_abs (same in the four files)")
    u = _tensor(data.phase0["baseline_best"], "user_embeddings.weight", "baseline_best")
    add("CollBaselineUserBest", f"{float(u['mean_abs']):.6f}",
        f"{_phase0_path('baseline_best')} tensors[user_embeddings.weight].mean_abs")
    add("CollBaselineUserInit", f"{float(u['xavier_mean_abs']):.6f}",
        f"{_phase0_path('baseline_best')} tensors[user_embeddings.weight].xavier_mean_abs")
    for name, value, comment in user_rows_macros(data):
        add(name, value, comment)
    return out


USER_ROWS_ANALYSIS = "results/federated_v2/baseline_user_rows/ANALYSIS.json"
USER_ROWS_CASE = "iii"   # the registered sentence the thesis prints (README section 5 of that diagnostic)


def user_rows_macros(data: V2Data) -> List[Tuple[str, str, str]]:
    """Macros of the registered diagnostic on the Baseline's user rows.

    The diagnostic (``results/federated_v2/baseline_user_rows/README.md``) was registered and run after
    the test results of the comparison were known; it is descriptive and changes no verdict. The thesis
    prints the fixed sentence of the case the record selected, so the case is checked here: another
    case needs another sentence in the sources, not only other numbers.

    Parameters
    ----------
    data : V2Data
        The checked files (its repository root locates ``ANALYSIS.json`` of the diagnostic).

    Returns
    -------
    List[Tuple[str, str, str]]
        ``(name, value, comment)`` of the ``RevRows*`` macros, numbers with four decimals as the
        registration prescribes.
    """
    record = _read_json(_root(data) / USER_ROWS_ANALYSIS)
    checks = record["trust_checks"]
    failed = [k for k in ("T1", "T2", "T3", "T4", "T5") if checks.get(k, {}).get("status") != "pass"]
    if failed:
        raise V2IntegrityError(f"{USER_ROWS_ANALYSIS}: trust checks not passed: {failed}")
    reporting = record["reporting"]
    if reporting["case"] != USER_ROWS_CASE:
        raise V2IntegrityError(f"{USER_ROWS_ANALYSIS}: the record selects case {reporting['case']!r}, the "
                               f"thesis prints the sentence of case {USER_ROWS_CASE!r}")
    s1 = record["block_b"]["comparisons"]["S1_test"]
    if abs(float(s1["all"]["mean_diff_ndcg"]) - float(reporting["d_bar"])) > 1e-15:
        raise V2IntegrityError(f"{USER_ROWS_ANALYSIS}: reporting.d_bar differs from the S1_test comparison")
    out: List[Tuple[str, str, str]] = []
    src = USER_ROWS_ANALYSIS

    def put(name: str, value: str, key: str) -> None:
        out.append((name, value, f"{src} {key}"))

    put("RevRowsDSOne", signed(float(reporting["d_bar"])), "reporting.d_bar (S1 - OWN, test, all users)")
    put("RevRowsCiSOne", ci(float(reporting["low"]), float(reporting["high"])), "reporting.low / high")
    put("RevRowsDSOnePerSeed", ", ".join(signed(float(d)) for d in reporting["d_seed"]),
        "reporting.d_seed (seeds 42, 43, 44)")
    put("RevRowsOwn", f4(float(reporting["own_test_all_mean_over_seeds"])),
        "reporting.own_test_all_mean_over_seeds")
    for g in ("sparse", "medium", "dense"):
        row = s1[g]
        put(f"RevRowsDSOne{GROUP_SUFFIX[g]}", signed(float(row["mean_diff_ndcg"])),
            f"block_b.comparisons.S1_test.{g}.mean_diff_ndcg")
        put(f"RevRowsCiSOne{GROUP_SUFFIX[g]}", ci(float(row["ci95_bind_low"]), float(row["ci95_bind_high"])),
            f"block_b.comparisons.S1_test.{g}.ci95_bind_low / high")
    put("RevRowsRankChanged", f4(float(record["block_b"]["rank_change"]["all"]["share_changed"]["mean_over_seeds"])),
        "block_b.rank_change.all.share_changed.mean_over_seeds")
    groups = record["block_a"]["mean_over_seeds"]["groups"]
    put("RevRowsRMedian", f4(float(groups["all"]["r_median"])), "block_a.mean_over_seeds.groups.all.r_median")
    for g in ("sparse", "medium", "dense"):
        put(f"RevRowsRMedian{GROUP_SUFFIX[g]}", f4(float(groups[g]["r_median"])),
            f"block_a.mean_over_seeds.groups.{g}.r_median")
    put("RevRowsShareAboveOne", f4(float(groups["all"]["share_r_above_1"])),
        "block_a.mean_over_seeds.groups.all.share_r_above_1")
    put("RevRowsNormRatioMedian", f4(float(groups["all"]["norm_ratio_median"])),
        "block_a.mean_over_seeds.groups.all.norm_ratio_median")
    table = record["block_a"]["mean_over_seeds"]["table"]
    put("RevRowsMeanAbsRatio", f4(float(table["mean_abs_ratio"])), "block_a.mean_over_seeds.table.mean_abs_ratio")
    put("RevRowsMeanAbsRatioLight", f4(float(table["mean_abs_ratio_light"])),
        "block_a.mean_over_seeds.table.mean_abs_ratio_light")
    put("RevRowsHeavyUsers", str(int(table["users_heavy"])), "block_a.mean_over_seeds.table.users_heavy")
    verdicts = [str(v.get("verdict")) for v in record["predictions"].values()]
    unknown = sorted(set(verdicts) - {"true", "false", "indistinguishable"})
    if unknown:
        raise V2IntegrityError(f"{USER_ROWS_ANALYSIS}: unknown prediction verdicts {unknown}")
    put("RevRowsPredictionsTotal", str(len(verdicts)), "predictions: number of registered predictions")
    for word, suffix in (("true", "Held"), ("false", "Refuted"), ("indistinguishable", "Indistinguishable")):
        put(f"RevRowsPredictions{suffix}", str(verdicts.count(word)), f"predictions.*.verdict == {word}")
    return out


def _agg(value: str) -> str:
    return {"rowwise": "row-wise", "mean": "mean"}[value]



def _plan_hp(data: V2Data, configs: Sequence[str], key: str) -> str:
    """The one value of ``tuning_hparams[key]`` over every final run of ``configs``."""
    values = {str(r["tuning_hparams"][key]) for r in data.plan["runs"] if r["configuration"] in configs}
    if len(values) != 1:
        raise V2IntegrityError(f"PLAN.json tuning_hparams.{key} differs between {list(configs)}: {sorted(values)}; "
                               "one macro per configuration is needed")
    return values.pop()


def _grid_axis(grid: Dict[str, Any], configs: Sequence[str], key: str, extension: bool = False) -> List[float]:
    """Sorted values of one axis of the grid, the same for every configuration of ``configs``."""
    sets = set()
    for c in configs:
        pts = [pt for pt in grid["configurations"][c]["points"] if bool(pt.get("extension")) == extension]
        sets.add(tuple(sorted({float(pt["set"][key]) for pt in pts if key in pt["set"]})))
    if len(sets) != 1:
        raise V2IntegrityError(f"grid axis {key} differs between {list(configs)}: {sorted(sets)}")
    return list(sets.pop())


def _join(values: Sequence[float]) -> str:
    return ", ".join(gfmt(v) for v in values)


def _revised_config_macros(data: V2Data) -> List[Tuple[str, str, str]]:
    """Configuration facts of the revised-protocol methods (dimensions, grid, Adaptive settings)."""
    pl = "PLAN.json runs[*].tuning_hparams"
    adaptive = ("adaptive_sum", "adaptive_module")
    cited = data.methods["adaptive_sum"].get("CITED_SETTINGS")
    afile = V2_METHOD_FILES["adaptive_sum"]
    if not isinstance(cited, dict):
        raise V2IntegrityError(f"{afile}: CITED_SETTINGS not found")
    mlp = _plan_hp(data, adaptive, "mlp_hidden_dims")
    momentum = _plan_hp(data, adaptive, "prototype_momentum")
    if cited.get("mlp-hidden-dims") != mlp or float(cited.get("prototype-momentum", -1)) != float(momentum) \
            or cited.get("fusion-type") != "concat":
        raise V2IntegrityError(f"{afile} CITED_SETTINGS disagree with PLAN.json (MLP, momentum or fusion type)")
    rounds = {_run_config(r, "num-server-rounds") for r in data.plan["runs"]}
    grid_rounds = int(data.grid["rounds"])
    if len(rounds) != 1 or int(rounds.pop()) != grid_rounds or int(data.grid_ext["rounds"]) != grid_rounds:
        raise V2IntegrityError("rounds differ between the final runs and the tuning grid")
    clients = {r["clients_per_round"] for r in data.tuning}
    if len(clients) != 1:
        raise V2IntegrityError(f"TUNING_TABLE.csv clients_per_round not unique: {sorted(clients)}")
    per_reg = {len(data.grid["configurations"][c]["points"]) for c in CONFIGS}
    per_ext = {sum(1 for pt in data.grid_ext["configurations"][c]["points"] if pt.get("extension")) for c in CONFIGS}
    if len(per_reg) != 1 or len(per_ext) != 1:
        raise V2IntegrityError(f"grid points per configuration not equal: {sorted(per_reg)} / {sorted(per_ext)}")
    if data.grid["edge_rule"] != data.grid_ext["edge_rule"]:
        raise V2IntegrityError("GRID.json and GRID_EXT.json have different edge rules")
    bpr = BPR_CONFIGS
    gk = _grid_axis(data.grid, CONFIGS, "local_epochs")
    return [
        ("RevDimBpr", _plan_hp(data, bpr, "embedding_dim"),
         f"{pl}.embedding_dim of the four BPR-family configurations"),
        ("RevDimPfedrec", _plan_hp(data, ("pfedrec",), "latent_dim"), f"{pl}.latent_dim (pfedrec)"),
        ("RevMlpHidden", mlp.replace(",", "--"), f"{pl}.mlp_hidden_dims (adaptive_sum, adaptive_module)"),
        ("RevDropout", _plan_hp(data, bpr, "dropout"),
         f"{pl}.dropout of the four BPR-family configurations (PFedRec has no dropout)"),
        ("RevBatchSize", _plan_hp(data, CONFIGS, "batch_size"), f"{pl}.batch_size (all five configurations)"),
        ("RevNegativesBpr", _plan_hp(data, bpr, "num_negatives"),
         f"{pl}.num_negatives of the four BPR-family configurations"),
        ("RevNegativesPfedrec", _plan_hp(data, ("pfedrec",), "num_negatives"), f"{pl}.num_negatives (pfedrec)"),
        ("RevClientsPerRound", str(int(next(iter(clients)))), "TUNING_TABLE.csv clients_per_round (every point)"),
        ("RevRounds", str(int(data.grid["rounds"])),
         "PLAN.json runs[*].flower_run_config num-server-rounds (= GRID.json rounds)"),
        ("RevPrototypeMomentum", momentum, f"{pl}.prototype_momentum (adaptive; = CITED_SETTINGS of {afile})"),
        ("RevAlphaMin", gfmt(cited["alpha-min"]), f"{afile} CITED_SETTINGS['alpha-min']"),
        ("RevAlphaMax", gfmt(cited["alpha-max"]), f"{afile} CITED_SETTINGS['alpha-max']"),
        ("RevGridK", ", ".join(str(int(k)) for k in gk),
         f"{GRID_FILE} points[*].set.local_epochs (every configuration)"),
        ("RevGridLrBpr", _join(_grid_axis(data.grid, bpr, "lr")), f"{GRID_FILE} points[*].set.lr (BPR-family)"),
        ("RevGridLrPfedrec", _join(_grid_axis(data.grid, ("pfedrec",), "lr")),
         f"{GRID_FILE} points[*].set.lr (pfedrec)"),
        ("RevGridKMax", str(int(max(gk))), f"{GRID_FILE} points[*].set.local_epochs, largest"),
        ("RevGridLrEtaMin", gfmt(min(_grid_axis(data.grid, ("pfedrec",), "lr_eta"))),
         f"{GRID_FILE} points[*].set.lr_eta (pfedrec), smallest"),
        ("RevGridLrEta", _join(_grid_axis(data.grid, ("pfedrec",), "lr_eta")),
         f"{GRID_FILE} points[*].set.lr_eta (pfedrec)"),
        ("RevGridPointsPerConfig", str(per_reg.pop()), f"{GRID_FILE}: points per configuration"),
        ("RevExtensionPointsPerConfig", str(per_ext.pop()),
         f"{GRID_EXT_FILE}: points with extension, per configuration"),
        ("RevExtensionLrBpr", _join(_grid_axis(data.grid_ext, bpr, "lr", extension=True)),
         f"{GRID_EXT_FILE} extension points, set.lr (BPR-family)"),
        ("RevExtensionLrPfedrec", _join(_grid_axis(data.grid_ext, ("pfedrec",), "lr", extension=True)),
         f"{GRID_EXT_FILE} extension points, set.lr (pfedrec)"),
        ("RevEdgeRuleFactor", gfmt(data.grid["edge_rule"]["factor"]), f"{GRID_FILE} edge_rule.factor (axis lr)"),
    ]


def v2_params(data: V2Data) -> Dict[str, Dict[str, Any]]:
    """Parameter counts of the four methods under the revised protocol.

    Global = what the server aggregates (for the Baseline also its user table, which the server
    holds and averages); private = what stays on the device; upload = what a client sends per
    participation: the keys it returns (``SHARED_KEYS`` and its own ``USER_KEYS`` row for the
    Baseline, ``GLOBAL_KEYS`` for the others) and, for Adaptive, its user prototype
    (``UPLOAD_KEY``, dimension ``RevDimBpr``). Dimensions from ``PLAN.json``, catalogue and
    population from the bundle's ``mapping.json``.

    Parameters
    ----------
    data : V2Data
        The checked files.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Per configuration ``global``, ``private``, ``upload`` (and ``mlp`` for Adaptive) and a
        one-line ``how``.
    """
    n_items, n_users = int(data.bundle["num_items"]), int(data.bundle["num_users"])
    d = int(_plan_hp(data, BPR_CONFIGS, "embedding_dim"))
    dp = int(_plan_hp(data, ("pfedrec",), "latent_dim"))
    hidden = [int(h) for h in _plan_hp(data, ("adaptive_sum", "adaptive_module"), "mlp_hidden_dims").split(",")]
    size = {"item_embeddings.weight": n_items * d, "item_bias.weight": n_items, "global_bias": 1,
            "user_embeddings.weight": d, "user_bias.weight": 1,            # one user's row
            "local_user_row": d, "local_user_bias": 1,
            "embedding_item.weight": n_items * dp, "affine_output.bias": 1, "affine_output.weight": dp}
    m = data.methods

    def total(keys: Sequence[str]) -> int:
        return sum(size[k] for k in keys)

    prev, mlp = d, 0
    for h in hidden + [1]:
        mlp += prev * h + h
        prev = h
    shared = total(m["baseline"]["SHARED_KEYS"])
    files = V2_METHOD_FILES
    return {
        "baseline": {"global": shared + n_users * (d + 1), "private": 0,
                     "upload": shared + total(m["baseline"]["USER_KEYS"]),
                     "how": f"{files['baseline']} SHARED_KEYS + own row of USER_KEYS; user table U(d+1) aggregated"},
        "personalized": {"global": total(m["personalized"]["GLOBAL_KEYS"]),
                         "private": total(m["personalized"]["PRIVATE_KEYS"]),
                         "upload": total(m["personalized"]["GLOBAL_KEYS"]),
                         "how": f"{files['personalized']} GLOBAL_KEYS / PRIVATE_KEYS"},
        "pfedrec": {"global": total(m["pfedrec"]["GLOBAL_KEYS"]), "private": total(m["pfedrec"]["PRIVATE_KEYS"]),
                    "upload": total(m["pfedrec"]["GLOBAL_KEYS"]),
                    "how": f"{files['pfedrec']} GLOBAL_KEYS / PRIVATE_KEYS"},
        "adaptive_sum": {"global": total(m["adaptive_sum"]["GLOBAL_KEYS"]),
                         # user row, bias, PersonalMLP, concat fusion Linear(2, 1)
                         "private": d + 1 + mlp + 3,
                         "upload": total(m["adaptive_sum"]["GLOBAL_KEYS"]) + d,
                         "mlp": mlp,
                         "how": f"{files['adaptive_sum']} GLOBAL_KEYS + UPLOAD_KEY (d); private = user row, bias, "
                                "PersonalMLP, fusion layer"},
    }


def check_sparse_bounds(lo: int, hi: int) -> None:
    """Refuse a split whose sparse users do not have the registered 18-28 training items."""
    if (int(lo), int(hi)) != REGISTERED_SPARSE_RANGE:
        raise V2IntegrityError(f"sparse users have {lo}-{hi} training items; the registered sentences say "
                               f"{REGISTERED_SPARSE_RANGE[0]}-{REGISTERED_SPARSE_RANGE[1]}")


def fusion_negative_share(readme: str) -> str:
    """The documented share 3008/6040 of the tuning README section 2.3, checked against that text.

    Parameters
    ----------
    readme : str
        Text of ``results/federated_v2/tuning_seed7/README.md``.

    Returns
    -------
    str
        The share in percent, one decimal (``49.8``).

    Raises
    ------
    V2IntegrityError
        If section 2.3 no longer states ``3008/6040`` users and that percentage.
    """
    share = f"{100.0 * FUSION_NEGATIVE_USERS / FUSION_USERS:.1f}"
    m = re.search(r"^### 2\.3\.(.*?)^### 2\.4\.", readme, flags=re.S | re.M)
    pattern = rf"{FUSION_NEGATIVE_USERS}/{FUSION_USERS}\s+người\s+dùng\s+\({re.escape(share)}%\)"
    if m is None or not re.search(pattern, m.group(1)):
        raise V2IntegrityError(f"{TUNING_README} section 2.3 no longer states {FUSION_NEGATIVE_USERS}/{FUSION_USERS} "
                               f"users ({share}%) with a negative CF weight")
    return share


TUNING_RESULT = "results/federated_v2/tuning_seed7/RESULT.md"
TUNING_REFUTED = 4   # documented literal: tuning RESULT.md section 4, prediction rows marked "Sai"


def tuning_predictions_refuted(result_md: str) -> List[str]:
    """Ids of the predictions that section 4 of the tuning ``RESULT.md`` marks "Sai" (refuted).

    The table has the columns ``# | prediction | observed | Đúng / Sai / Không phân biệt | SE``; a
    cell may contain an escaped ``\\|``. The scenario row "D4 (kịch bản)" carries no verdict.
    """
    m = re.search(r"^## 4\.(.*?)^### 4\.1\.", result_md, flags=re.S | re.M)
    if m is None:
        raise V2IntegrityError(f"{TUNING_RESULT}: section 4 (predictions) not found")
    refuted = []
    for line in m.group(1).splitlines():
        if not line.startswith("| D"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) != 5:
            raise V2IntegrityError(f"{TUNING_RESULT}: prediction row {cells[0]!r} has {len(cells)} cells, expected 5")
        if cells[3] == "Sai":
            refuted.append(cells[0])
    return refuted


def check_tuning_refuted(refuted: Sequence[str]) -> str:
    """Refuse unless exactly four tuning predictions are refuted (the documented literal)."""
    if len(refuted) != TUNING_REFUTED:
        raise V2IntegrityError(f"{TUNING_RESULT} marks {len(refuted)} predictions as refuted ({', '.join(refuted)}); "
                               f"the thesis states four")
    return str(len(refuted))


def _array_sha256(array: Any) -> str:
    """sha256 of dtype, shape and C-order bytes (fedrec_foundation.v2.bundle.array_sha256)."""
    import numpy as np
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii") + b";")
    digest.update(",".join(str(n) for n in contiguous.shape).encode("ascii") + b";")
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def split_train_counts(data: V2Data) -> Tuple[List[int], List[str]]:
    """Training items and user group of every user under the revised split, checked against the bundle index."""
    import numpy as np
    root = _root(data)
    meta = _read_json(root / SPLIT_META)
    if _canonical_sha256(meta) != data.bundle.get("split_meta_sha256"):
        raise V2IntegrityError(f"{SPLIT_META} does not match split_meta_sha256 of {BUNDLE_INDEX}")
    with np.load(root / SPLIT_ARRAYS, allow_pickle=False) as stored:
        indptr = stored["train_indptr"]
    if _array_sha256(indptr) != data.bundle.get("arrays", {}).get("train_indptr"):
        raise V2IntegrityError(f"train_indptr of {SPLIT_ARRAYS} does not match {BUNDLE_INDEX}")
    counts = [int(n) for n in np.diff(indptr)]
    groups = [str(g) for g in meta["user_group"]]
    if len(counts) != int(data.bundle["num_users"]) or len(groups) != len(counts):
        raise V2IntegrityError("the split does not hold one row per user of the bundle")
    return counts, groups


def _root(data: V2Data) -> Path:
    if data.root is None:
        raise V2IntegrityError("V2Data has no repository root (load it with load_v2)")
    return Path(data.root)


def _hashed_input(data: V2Data, rel: str) -> Dict[str, Any]:
    """A run-level JSON file that the analysis hashed (inputs_sha256, checked by load_v2)."""
    if rel not in data.analysis["inputs_sha256"]:
        raise V2IntegrityError(f"{rel} is not an input of the analysis (inputs_sha256)")
    return _read_json(_root(data) / rel)


def _run_level_macros(data: V2Data, mlp: int) -> List[Tuple[str, str, str]]:
    """Facts of the users under the revised split, of the runs' compute and of the software."""
    root = _root(data)
    out: List[Tuple[str, str, str]] = []
    users = int(data.bundle["num_users"])
    out.append(("RevUsers", f"{users:,}".replace(",", "{,}"), f"{BUNDLE_MAPPING} num_users (bundle of the analysis)"))
    counts, groups = split_train_counts(data)
    sparse = [n for n, g in zip(counts, groups) if g == "sparse"]
    check_sparse_bounds(min(sparse), max(sparse))
    src = f"{SPLIT_ARRAYS} train_indptr and {SPLIT_META} user_group (hashes checked against {BUNDLE_INDEX})"
    out.append(("RevSparseMinTrain", str(min(sparse)), f"min training items of a sparse user: {src}"))
    out.append(("RevSparseMaxTrain", str(max(sparse)), f"max training items of a sparse user: {src}"))
    out.append(("RevMedianTrainItems", f"{statistics.median(counts):.0f}", f"median training items per user: {src}"))
    for g in ("sparse", "medium", "dense"):
        med = statistics.median([n for n, gg in zip(counts, groups) if gg == g])
        out.append((f"RevParamsPerInteraction{GROUP_SUFFIX[g]}", f"{mlp / med:,.0f}",
                    f"RevParamsPersonalMlp / median training items of {g} users ({med:g}); {src}"))
    readme = (root / TUNING_README).read_text(encoding="utf-8")
    out.append(("RevFusionNegativeShare", fusion_negative_share(readme),
                f"documented literal: {TUNING_README} section 2.3, {FUSION_NEGATIVE_USERS}/{FUSION_USERS} users with "
                "a negative CF weight under the as-cited fusion initialisation at seed 7 (checked against the file)"))
    refuted = tuning_predictions_refuted((root / TUNING_RESULT).read_text(encoding="utf-8"))
    out.append(("RevTuningPredictionsRefuted", check_tuning_refuted(refuted),
                f"documented literal checked against {TUNING_RESULT} section 4: rows marked Sai "
                f"({', '.join(refuted)})"))
    out.append(("RevTuningHours", f"{sum(float(r['wall_clock_seconds']) for r in data.tuning) / 3600:.1f}",
                "TUNING_TABLE.csv sum of wall_clock_seconds over all points, hours"))
    flower = second = 0.0
    envs, reg_runs = set(), set()
    for item in data.analysis["items"]:
        run = [r for r in data.plan["runs"] if (r["configuration"], int(r["seed"])) == (item["configuration"],
                                                                                         int(item["seed"]))]
        if len(run) != 1:
            raise V2IntegrityError(f"item {item['index']} has no single run in PLAN.json")
        res = _hashed_input(data, str(item["run_dir"]).rstrip("/") + "/results.json")
        flower += float(res["wall_clock_seconds"])
        second += float(_hashed_input(data, run[0]["results_dir"] + "/lean/results.json")["wall_clock_seconds"])
        reg_runs.add(_hashed_input(data, run[0]["results_dir"] + "/RUN.json")["reg_run"])
        env = res["environment"]
        envs.add((env["python_version"], env["torch_version"], env["numpy_version"], env["flwr_version"]))
    queue = _read_json(root / QUEUE_FILE)
    if len(envs) != 1:
        raise V2IntegrityError(f"the fifteen runs recorded different software versions: {sorted(envs)}")
    python, torch_v, numpy_v, flwr = envs.pop()
    versions = queue.get("versions", {})
    if (versions.get("python"), versions.get("numpy"), versions.get("flwr")) != (python, numpy_v, flwr) \
            or torch_v.split("+")[0] != versions.get("torch"):
        raise V2IntegrityError(f"{QUEUE_FILE} versions differ from the runs' results.json environment")
    if reg_runs != {queue.get("reg_run")}:
        raise V2IntegrityError(f"RUN.json reg_run {sorted(reg_runs)} differs from {QUEUE_FILE} reg_run")
    if queue.get("reg") != data.plan.get("registration_commit"):
        raise V2IntegrityError(f"{QUEUE_FILE} reg differs from PLAN.json registration_commit")
    runs_src = "ANALYSIS.json items[*].run_dir/results.json (the fifteen runs)"
    out.append(("RevFinalHoursRuns", f"{flower / 3600:.2f}", f"sum of wall_clock_seconds of {runs_src}, hours"))
    out.append(("RevFinalHoursSecond", f"{second / 3600:.2f}",
                "sum of wall_clock_seconds of PLAN.json runs[*].results_dir/lean/results.json (the second, "
                "in-process implementation run for each item), hours"))
    out.append(("RevRegistrationCommit", str(data.plan["registration_commit"])[:7],
                "PLAN.json registration_commit (= QUEUE.json reg)"))
    out.append(("RevRunCommit", str(queue["reg_run"])[:7], f"{QUEUE_FILE} reg_run (= reg_run of the fifteen RUN.json)"))
    out.append(("RevBundleContract", str(data.analysis["bundle_contract"])[:12],
                "ANALYSIS.json bundle_contract (first 12 characters; = index_v2.json contract_sha256)"))
    env_src = f"environment of {runs_src}, identical in all, = {QUEUE_FILE} versions"
    out.append(("RevSoftPython", python, f"python_version, {env_src}"))
    out.append(("RevSoftTorch", torch_v.split("+")[0], f"torch_version without its build tag ({torch_v}), {env_src}"))
    out.append(("RevSoftNumpy", numpy_v, f"numpy_version, {env_src}"))
    out.append(("RevSoftFlwr", flwr, f"flwr_version, {env_src}"))
    out.append(("RevSoftScipyAnalysis", str(data.analysis["scipy_version"]), "ANALYSIS.json scipy_version"))
    out.append(("RevSoftNumpyAnalysis", str(data.analysis["numpy_version"]), "ANALYSIS.json numpy_version"))
    out.append(("RevSoftPandasAnalysis", str(data.analysis["pandas_version"]), "ANALYSIS.json pandas_version"))
    return out


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
# Registered verdict words in English (final-runs README 7.8; plan, Global Constraints).
VERDICT_WORD = {"supported": "supported", "refuted": "refuted", "pfedrec_higher": "PFedRec higher",
                "pfedrec_lower": "PFedRec lower", "above_itempop": "above ItemPop",
                "below_itempop": "below ItemPop", "inconclusive": "no conclusion", "invalid": "invalid", "": "--"}
H1_OVERALL_WORD = {"refuted": "refuted", "supported": "supported", "undecided": "undecided",
                   "not_supported_adaptive_diverged": "not supported (Adaptive diverged)"}
PREDICTION_WORD = {"true": "true", "false": "false", "indistinguishable": "indistinguishable"}
WEIGHT_WORD = {"num_positives": "by number of positives", "uniform": "uniform"}
GROUP_WORD = {"all": "all", "sparse": "sparse", "medium": "medium", "dense": "dense"}
GEN = "generated by thesis/scripts/v2_assets.py"


def _section(ncols: int, text: str) -> str:
    return rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def _tabular(spec: str, header: str, rows: List[str]) -> str:
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule"]
                     + rows + [r"\bottomrule", r"\end{tabular}"])


def _line(cells: Sequence[str]) -> str:
    return " & ".join(cells) + r" \\"


def _verdict(row: Dict[str, str]) -> str:
    """Registered verdict word; ``$^{\\ast}$`` marks the 0.01 wording margin (README 7.8)."""
    word = VERDICT_WORD[row["verdict"]]
    if row["verdict"] and row.get("within_margin") == "True":
        word += r"$^{\ast}$"
    return word


def _signs(row: Dict[str, str]) -> str:
    out = []
    for s in SEEDS:
        d = float(row[f"d_seed{s}"])
        out.append("+" if d > 0 else "$-$" if d < 0 else "0")
    return "/".join(out)


def _pair(row: Dict[str, str]) -> str:
    return f"{LABEL[row['a']]} $-$ {LABEL[row['b']]}"


def _interval(row: Dict[str, str], low: str, high: str) -> str:
    return ci(float(row[low]), float(row[high]))


def _main_row(data: V2Data, c: str, target: str, g: str, m: str) -> Dict[str, str]:
    hits = [r for r in data.main if (r["configuration"], r["target"], r["group"], r["metric"]) == (c, target, g, m)]
    if len(hits) != 1:
        raise V2IntegrityError(f"MAIN_TABLE.csv has {len(hits)} rows for {c} {target} {g} {m}")
    return hits[0]


def _p_unadjusted(row: Dict[str, str]) -> str:
    structural = float(row["w_plus"]) == 0 or float(row["w_minus"]) == 0
    return pfmt(float(row["p_two_sided"]), structural)


def _mean_sd_rows(label: str, cells: Sequence[Tuple[float, float]], extra: Sequence[str] = ()) -> List[str]:
    """Two lines per configuration: the means, then ``$\\pm$ SD`` under each mean (fits the text width)."""
    return [_line([label] + [f4(m) for m, _ in cells] + list(extra)),
            _line([""] + [rf"$\pm$ {f4(s)}" for _, s in cells] + [""] * len(extra))]


def _table_main(data: V2Data) -> Tuple[str, str, str]:
    rows = []
    for c in CONFIGS:
        cells = [main_value(data, c, "test", g, "ndcg10") for g in GROUPS]
        cells += [main_value(data, c, "test", "all", m) for m in ("hr10", "mrr")]
        rows += _mean_sd_rows(LABEL[c], cells)
    rows.append(r"\midrule")
    cells = [f4(main_value(data, "itempop", "test", g, "ndcg10")[0]) for g in GROUPS]
    cells += [f4(main_value(data, "itempop", "test", "all", m)[0]) for m in ("hr10", "mrr")]
    rows.append(_line([LABEL["itempop"]] + cells))
    body = _tabular("lrrrrrr", r"Method & NDCG@10 & Sparse & Medium & Dense & HR@10 & MRR", rows)
    return ("tab_rev_main.tex", body,
            f"{GEN}: MAIN_TABLE.csv target=test, mean_over_seeds with $\\pm$ sd_over_seeds on the line below "
            "(three seeds); ItemPop has no seed")


def _comparison_line(row: Dict[str, str]) -> str:
    p, _ = p_in_direction(row)
    return _line([_pair(row), GROUP_WORD[row["group"]], signed(float(row["mean_diff_ndcg"])),
                  _interval(row, "ci95_bind_low", "ci95_bind_high"), p, signed(float(row["rank_biserial_r"]), 3),
                  _signs(row), _verdict(row)])


def _table_comparisons(data: V2Data) -> Tuple[str, str, str]:
    n = 8
    rows = [_section(n, "H1: Adaptive against each method (one-sided, Holm over six)")]
    rows += [_comparison_line(comparison(data, *k)) for k in BINDING_ROWS if k[0] == "H1"]
    h1 = data.analysis["verdicts"]["H1"]
    cnt = h1["counts"]
    rows.append(rf"\multicolumn{{{n}}}{{@{{}}l}}{{H1 overall: {H1_OVERALL_WORD[h1['overall']]} "
                rf"({cnt['supported']} supported, {cnt['refuted']} refuted, {cnt['inconclusive']} with no "
                rf"conclusion, {cnt['invalid']} invalid)}} \\")
    rows.append(r"\midrule")
    rows.append(_section(n, "H2: Personalized against Baseline (one-sided)"))
    rows.append(_comparison_line(comparison(data, "H2", "personalized", "baseline", "all")))
    rows.append(_section(n, "H2 by group (reported; one-sided, Holm over three)"))
    rows += [_comparison_line(comparison(data, *k)) for k in BINDING_ROWS if k[0] == "H2_group"]
    rows.append(r"\midrule")
    rows.append(_section(n, "Placement: PFedRec against Personalized and the Baseline (two-sided, Holm over two)"))
    rows += [_comparison_line(comparison(data, *k)) for k in BINDING_ROWS if k[0] == "placement"]
    body = _tabular("llrcrrcl", r"Comparison & Users & Difference & 95\% interval & $p$ (Holm) & $r$ & "
                                r"Signs by seed & Verdict", rows)
    return ("tab_rev_comparisons.tex", body,
            f"{GEN}: COMPARISONS.csv families H1, H2, H2_group, placement (mean_diff_ndcg, ci95_bind_*, Holm p in "
            "the direction of the verdict, rank_biserial_r, d_seed*, verdict); overall line from ANALYSIS.json "
            "verdicts.H1; $^{\\ast}$ = 0.01 wording margin")


def _table_floor(data: V2Data) -> Tuple[str, str, str]:
    n = 8
    rows: List[str] = []
    for family, group, title in (("floor_all", "all", "All users (two-sided, Holm over five)"),
                                 ("floor_sparse", "sparse", "Sparse users (two-sided, Holm over five)")):
        if rows:
            rows.append(r"\midrule")
        rows.append(_section(n, title))
        for c in CONFIGS:
            row = comparison(data, family, c, "itempop", group)
            p, _ = p_in_direction(row)
            label = "Adaptive (as cited)" if c == "adaptive_module" else LABEL[c]   # its floor verdict is binding
            rows.append(_line([label, signed(float(row["mean_diff_ndcg"])),
                               _interval(row, "ci95_bind_low", "ci95_bind_high"), signed(float(row["mean_diff_hr"])),
                               p, signed(float(row["rank_biserial_r"]), 3), _signs(row), _verdict(row)]))
    body = _tabular("lrcrrrcl", r"Method & Difference & 95\% interval & $\Delta$HR@10 & $p$ (Holm) & $r$ & "
                                r"Signs by seed & Verdict", rows)
    return ("tab_rev_floor.tex", body,
            f"{GEN}: COMPARISONS.csv families floor_all, floor_sparse (each configuration minus ItemPop on the "
            "test item); $^{\\ast}$ = 0.01 wording margin")


def _tuning_row(data: V2Data, c: str, point: str) -> Dict[str, str]:
    hits = [r for r in data.tuning if r["configuration"] == c and r["point"] == point]
    if len(hits) != 1:
        raise V2IntegrityError(f"TUNING_TABLE.csv has {len(hits)} rows for {c} {point}")
    return hits[0]


def matched_tuning_differences(data: V2Data, a: str, b: str) -> Dict[str, float]:
    """Validation NDCG@10 of ``b`` minus ``a`` at the grid points the two configurations share.

    Two points are the same when they have the same number of local epochs, learning rate and
    item aggregation rule. The differences are a description on the validation item of the tuning
    seed (one seed, the item the selection used); they are not a registered comparison.

    Parameters
    ----------
    data : V2Data
        The checked files.
    a, b : str
        Two configurations of ``TUNING_TABLE.csv`` with the same grid.

    Returns
    -------
    Dict[str, float]
        ``{point name: valid_ndcg10(b) - valid_ndcg10(a)}``, one entry per shared point.
    """
    def keyed(c: str) -> Dict[Tuple[str, str, str], Dict[str, str]]:
        rows = [r for r in data.tuning if r["configuration"] == c]
        table = {(r["hp_local_epochs"], r["hp_lr"], r["item_aggregation"]): r for r in rows}
        if not rows or len(table) != len(rows):
            raise V2IntegrityError(f"TUNING_TABLE.csv: the grid points of {c} are not unique")
        return table

    rows_a, rows_b = keyed(a), keyed(b)
    if set(rows_a) != set(rows_b):
        raise V2IntegrityError(f"TUNING_TABLE.csv: {a} and {b} do not share one grid")
    return {rows_a[k]["point"]: float(rows_b[k]["valid_ndcg10"]) - float(rows_a[k]["valid_ndcg10"])
            for k in sorted(rows_a)}


def _grid_ends(c: str, sel: Dict[str, Any]) -> str:
    names = {"local_epochs": "$K$", "lr": "lr", "lr_eta": r"$\eta$"}
    parts = []
    for axis in ("local_epochs", "lr", "lr_eta"):
        a = sel["axes"].get(axis)
        if a is None:
            continue
        if a["lowest"]:
            parts.append(f"{names[axis]} lowest")
        if a["highest"]:
            parts.append(f"{names[axis]} highest")
    lr = sel["axes"]["lr"]
    expected = "low" if lr["lowest"] else "high" if lr["highest"] else "interior"
    if sel["edge"] != expected:
        raise V2IntegrityError(f"SELECTED.json {c}: edge {sel['edge']!r} contradicts the lr axis flags")
    return ", ".join(parts) or "none"


def _table_selected(data: V2Data) -> Tuple[str, str, str]:
    rows = []
    for c in CONFIGS:
        sel = data.selected["selected"][c]
        tr = _tuning_row(data, c, sel["point"])
        if not _close(float(tr["valid_ndcg10"]), float(sel["valid_ndcg10"]), 1e-12):
            raise V2IntegrityError(f"SELECTED.json {c}: valid_ndcg10 differs from its TUNING_TABLE.csv row")
        st = sel["settings"]
        diff = sel["difference_to_itempop"]
        label = "Adaptive (as cited)" if c == "adaptive_module" else LABEL[c]   # one line in an l column
        rows.append(_line([label, str(int(st["local_epochs"])), gfmt(st["lr"]), _agg(sel["item_aggregation"]),
                           gfmt(st["lr_eta"]) if "lr_eta" in st else "--", f4(float(sel["valid_ndcg10"])),
                           f4(float(sel["valid_hr10"]))]
                          + [f4(float(tr[f"valid_ndcg10_{g}"])) for g in ("sparse", "medium", "dense")]
                          + [signed(float(diff["mean"])), _grid_ends(c, sel)]))
        rows.append(_line(["", "", "", "", "", f"({f4(float(sel['valid_ndcg10_se']))})", ""]
                          + [f"({f4(float(tr[f'valid_ndcg10_{g}_se']))})" for g in ("sparse", "medium", "dense")]
                          + [f"({f4(float(diff['se']))})", ""]))
    rows.append(r"\midrule")
    ip = data.selected["itempop"]
    rows.append(_line(["ItemPop", "--", "--", "--", "--", f4(float(ip["overall"]["valid_ndcg10"])),
                       f4(float(ip["overall"]["valid_hr10"]))]
                      + [f4(float(ip[g]["valid_ndcg10"])) for g in ("sparse", "medium", "dense")] + ["--", "--"]))
    body = _tabular(r"@{}lrrlrrrrrrrl@{}",
                    r"Method & $K$ & lr & Agg. & $\eta$ & NDCG@10 & HR@10 & Sparse & Medium & Dense & "
                    r"vs.\ ItemPop & At a grid end", rows)
    return ("tab_rev_selected.tex", body,
            f"{GEN}: SELECTED.json (point, settings, item_aggregation, valid_ndcg10 and _se, valid_hr10, "
            "difference_to_itempop, edge, axes; itempop) and the selected rows of TUNING_TABLE.csv (group NDCG@10 "
            "and SE); validation item, seed 7; SE in parentheses (per user)")


def _table_protocols(data: V2Data) -> Tuple[str, str, str]:
    seeds = ", ".join(str(s) for s in sorted({int(r["seed"]) for r in data.plan["runs"]}))
    tseed = int(data.selected["seed"])
    col = r">{\raggedright\arraybackslash}p{%s\linewidth}"
    spec = "@{}" + col % "0.24" + col % "0.35" + col % "0.35" + "@{}"
    rows = [
        _section(3, "Protocol (five differences)"),
        r"Candidate lists & 99 negatives redrawn at every round & one fixed list per user (held-out item and "
        r"99 negatives), shared by every method and seed \\",
        r"Ties in the ranking & held-out item ranked first among equal scores & held-out item at a seeded "
        r"random position among equal scores \\",
        r"Training interactions per user & all but the test item & all but the test and the validation item "
        r"(one fewer) \\",
        r"Scored round & best round, chosen on the test items of the sampled clients & last round, each client "
        r"with the private state it holds then \\",
        r"Training negatives & never the user's test item (a leak) & any item outside the user's training set \\",
        r"\midrule",
        _section(3, "Training (seven differences)"),
        r"Weight decay & $10^{-5}$ in the optimiser of the BPR-family methods, rebuilt at every participation "
        r"& none \\",
        r"Proximal coefficient $\mu$ & 0.01 (BPR-family methods) & 0 \\",
        r"Final calibration epoch & the calibrated PFedRec run and Adaptive & none \\",
        r"Initial user vectors & Personalized about ten times larger than the other two BPR-family methods & "
        r"one shared initialisation for the three BPR-family methods \\",
        r"Hyper-parameters & as cited (module defaults; PFedRec: the configuration of its paper) & local epochs, "
        r"learning rate and item aggregation selected on the validation item (PFedRec: local epochs, learning "
        r"rate, $\eta$) \\",
        r"Client weights & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.70\linewidth}@{}}{Baseline: uniform "
        r"$\to$ by number of positives; Personalized, Adaptive: proportional to positives in both; PFedRec: "
        r"uniform in both} \\",
        rf"Seeds & one run; client sampling, training negatives and candidate lists seeded; initialisation, "
        rf"dropout and data order not seeded & three runs, seeds {seeds} (tuning seed {tseed}); every random "
        rf"draw of training derived from the run seed \\",
        r"\midrule",
        rf"Adaptive: users under the $n<20$ penalty & {PENALTY_USERS_ORIGINAL} & {PENALTY_USERS} \\",
    ]
    body = _tabular(spec, r"Aspect & Original protocol & Revised protocol", rows)
    return ("tab_rev_protocols.tex", body,
            f"{GEN}: the five protocol and seven training differences of results/federated_v2/final_runs/README.md "
            "section 7.9, worded after docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md "
            "Section 6; client weights as corrected by final_runs/RESULT.md section 13 row 8; weight decay 1e-5 "
            "and the n < 20 counts 86 / 177 from the design Section 6; seeds from PLAN.json and SELECTED.json")


def _unique(values: Sequence[Any], what: str) -> Any:
    s = set(values)
    if len(s) != 1:
        raise V2IntegrityError(f"{what} is not the same in every run: {sorted(map(str, s))}")
    return s.pop()


def _run_config(run: Dict[str, Any], key: str) -> str:
    for part in run["flower_run_config"].split():
        if part.startswith(key + "="):
            return part.split("=", 1)[1].strip('"')
    raise V2IntegrityError(f"PLAN.json run {run.get('index')}: {key} not in flower_run_config")


def _table_asymmetries(data: V2Data) -> Tuple[str, str, str]:
    order = ("baseline", "personalized", "pfedrec", "adaptive_sum")
    runs = {c: [r for r in data.plan["runs"] if r["configuration"] == c] for c in order}
    hp = {c: _unique([json.dumps(r["tuning_hparams"], sort_keys=True) for r in runs[c]], f"tuning_hparams of {c}")
          for c in order}
    hp = {c: json.loads(v) for c, v in hp.items()}
    agg = {c: _unique([r["item_aggregation"] for r in runs[c]], f"item_aggregation of {c}") for c in order}
    every = [r for c in order for r in runs[c]]
    rounds = _unique([_run_config(r, "num-server-rounds") for r in every], "num-server-rounds")
    fraction = _unique([_run_config(r, "fraction-train") for r in every], "fraction-train")
    seeds = ", ".join(str(s) for s in sorted({int(r["seed"]) for r in every}))
    clients = _unique([r["clients_per_round"] for r in data.tuning], "TUNING_TABLE.csv clients_per_round")
    users = _unique([r["n_users"] for r in data.main if r["group"] == "all"], "MAIN_TABLE.csv n_users (all)")
    contract = _unique([r["bundle_contract"] for r in data.tuning], "TUNING_TABLE.csv bundle_contract")
    if contract != data.analysis.get("bundle_contract"):
        raise V2IntegrityError("the tuning and the final runs used different data bundles")
    per_conf = Counter(r["configuration"] for r in data.tuning)
    budget = _unique(list(per_conf.values()), "tuning points per configuration")
    registered = _unique([sum(1 for r in data.tuning if r["configuration"] == c and r["extension"] == "")
                          for c in per_conf], "registered tuning points per configuration")
    batch = _unique([hp[c]["batch_size"] for c in order], "batch_size")
    weight = {c: _unique([r["weight_policy"] for r in data.tuning if r["configuration"] == c],
                         f"TUNING_TABLE.csv weight_policy of {c}") for c in order}
    dims = {c: hp[c].get("embedding_dim", hp[c].get("latent_dim")) for c in order}
    mlp = hp["adaptive_sum"]["mlp_hidden_dims"].replace(",", "--")
    span = r"\multicolumn{4}{>{\raggedright\arraybackslash}p{0.72\linewidth}@{}}"
    col = r">{\raggedright\arraybackslash}p{%s\linewidth}"
    spec = "@{}" + col % "0.2" + (col % "0.16") * 3 + col % "0.2" + "@{}"
    rows = [
        _section(5, "Equal for the four methods"),
        rf"Data (split, candidate lists) & {span}{{one data bundle for every run and the tuning "
        rf"(contract \texttt{{{contract[:8]}}}\ldots)}} \\",
        rf"Seeds & {span}{{{seeds}; tuning seed {int(data.selected['seed'])}}} \\",
        rf"Rounds; clients per round & {span}{{{rounds}; {int(clients):,} of {int(users):,} ($C={fraction}$)}} \\",
        rf"Tuning budget & {span}{{{budget} grid points per method ({registered} registered, {budget - registered} "
        rf"added by the edge rule), validation item}} \\",
        rf"Batch size & {span}{{{batch}}} \\",
        rf"Weight decay; proximal term & {span}{{none; none}} \\",
        rf"Scored round & {span}{{last round, each client with the private state it holds then}} \\",
        rf"Initial user vectors & {span}{{the same draw per seed and user in the three BPR-family methods "
        rf"(PFedRec has no user vector)}} \\",
        r"\midrule",
        _section(5, "Still different"),
        r"Architecture & all parameters global & private user vector & private scoring head, no user vector & "
        rf"private user vector, $\alpha$ blend with the prototype, PersonalMLP {mlp} \\",
        r"Loss & BPR & BPR & BCE & BPR \\",
        _line(["Training negatives per positive"] + [str(hp[c]["num_negatives"]) for c in order]),
        _line(["Training negatives redrawn"] + [NEGATIVES_REDRAWN[c] for c in order]),
        _line(["Embedding dimension"] + [str(dims[c]) for c in order]),
        _line(["Initial item table"] + [ITEM_TABLE_INIT[c] for c in order]),
        _line(["Dropout"] + [str(hp[c]["dropout"]) if "dropout" in hp[c] else "--" for c in order]),
        r"Optimiser & Adam & Adam & SGD, two passes per batch & Adam \\",
        _line(["Client weights"] + [WEIGHT_WORD[weight[c]] for c in order]),
        _line(["Item aggregation (selected)"] + [_agg(agg[c]) for c in order]),
    ]
    body = _tabular(spec, r"Aspect & Baseline & Personalized & PFedRec & Adaptive", rows)
    return ("tab_rev_asymmetries.tex", body,
            f"{GEN}: PLAN.json runs[*] (tuning_hparams, item_aggregation, flower_run_config rounds and fraction, "
            "seeds), TUNING_TABLE.csv (clients_per_round, bundle_contract, weight_policy, points per configuration, "
            "extension), SELECTED.json seed, MAIN_TABLE.csv n_users; not in these files: weight decay, proximal "
            "term, loss and optimiser (federated-*/*/v2_method.py), scored round and initial user vectors "
            "(campaign design Section 6), architecture (method descriptions of build_assets.RUNS); initial item "
            "table: BPR-family initial_global -> scripts/foundation/fedrec_foundation/v2/seeding.py "
            "initial_item_tables (uniform within sqrt(6/(I+d)), torch_gen(run_seed, -1, -1, 'model_init')), "
            "PFedRec: federated-pfedrec/federated_pfedrec/v2_method.py PFedRecMethod.initial_global "
            "(seed_torch(run_seed, -1, -1)) and models/pfedrec_mlp.py PFedRecMLP.embedding_item = nn.Embedding "
            "(torch default N(0, 1)); negatives redrawn: train_bpr_mf of the three BPR-family task.py calls "
            "_sample_negatives_seeded inside the batch loop of every epoch (Adaptive via train_dual_personalized), "
            "PFedRecMethod.client_fit calls prepare_user_train_data once and train_pfedrec_single_user runs its "
            "epochs over the same DataLoader")


def _table_runs(data: V2Data) -> Tuple[str, str, str]:
    rows: List[str] = []
    for c in CONFIGS:
        items = sorted((i for i in data.analysis["items"] if i["configuration"] == c), key=lambda i: int(i["seed"]))
        if rows:
            rows.append(r"\midrule")
        for j, item in enumerate(items):
            run_id = str(item["run_dir"]).rstrip("/").split("/")[-1]
            rows.append(_line([LABEL[c] if j == 0 else "", str(item["seed"]), run_id, str(item["classification"])]))
    body = _tabular("llll", r"Configuration & Seed & Run identifier & Classification", rows)
    return ("tab_rev_runs.tex", body, f"{GEN}: ANALYSIS.json items[*] (configuration, seed, run_dir, classification)")


def _table_collapse(data: V2Data) -> Tuple[str, str, str]:
    rows: List[str] = []
    previous = None
    for key, (module, run, state) in PHASE0_FILES.items():
        t = _tensor(data.phase0[key], "item_embeddings.weight", key)
        ratio = float(t["ratio_to_xavier"])
        if previous is not None and previous != module:
            rows.append(r"\midrule")
        label = rf"{module.capitalize()} (\texttt{{{run.split('-')[-1]}}})" if previous != module else ""
        rows.append(_line([label, state, f"{float(t['mean_abs']):.6f}", f4(ratio),
                           "collapsed" if ratio <= COLLAPSE_RULE else "not collapsed"]))
        previous = module
    body = _tabular("llrrl", r"Run & Saved state & Mean abs.\ value & Ratio to initial scale & Reading", rows)
    return ("tab_collapse.tex", body,
            f"{GEN}: the four Phase 0 files, tensor item_embeddings.weight (mean_abs, ratio_to_xavier); reading rule "
            f"ratio <= {COLLAPSE_RULE} = collapsed (campaign design Section 8, Phase 0)")


def _table_per_seed(data: V2Data) -> Tuple[str, str, str]:
    rows: List[str] = []
    for c in CONFIGS:
        if rows:
            rows.append(r"\midrule")
        for j, s in enumerate(SEEDS):
            cells = [f4(float(_main_row(data, c, "test", g, "ndcg10")[f"value_seed{s}"])) for g in GROUPS]
            cells += [f4(float(_main_row(data, c, "test", "all", m)[f"value_seed{s}"])) for m in ("hr10", "mrr")]
            rows.append(_line([LABEL[c] if j == 0 else "", s] + cells))
    body = _tabular("llrrrrrr", r"Configuration & Seed & NDCG@10 & Sparse & Medium & Dense & HR@10 & MRR", rows)
    return ("tab_rev_per_seed.tex", body, f"{GEN}: MAIN_TABLE.csv target=test, value_seed42 / 43 / 44")


def _table_validation(data: V2Data) -> Tuple[str, str, str]:
    rows: List[str] = []
    f4q = data.analysis["predictions"]["F4"]["quantities"]
    for c in CONFIGS + ("itempop",):
        cells = [main_value(data, c, "valid", g, "ndcg10") for g in GROUPS]
        cells += [main_value(data, c, "valid", "all", m) for m in ("hr10", "mrr")]
        gap = main_value(data, c, "valid", "all", "ndcg10")[0] - main_value(data, c, "test", "all", "ndcg10")[0]
        if c in f4q and not _close(gap, float(f4q[c]), 1e-9):
            raise V2IntegrityError(f"validation - test of {c} differs from ANALYSIS.json predictions.F4")
        if c == "itempop":
            rows.append(r"\midrule")
            rows.append(_line([LABEL[c]] + [f4(m) for m, _ in cells] + [signed(gap)]))
        else:
            rows += _mean_sd_rows(LABEL[c], cells, [signed(gap)])
    body = _tabular("lrrrrrrr", r"Method & NDCG@10 & Sparse & Medium & Dense & HR@10 & MRR & Validation $-$ test", rows)
    return ("tab_rev_validation.tex", body,
            f"{GEN}: MAIN_TABLE.csv target=valid (same runs; carries the fit of the selection, README 7.10), "
            "mean with $\\pm$ SD over the three seeds on the line below; "
            "last column = valid minus test mean NDCG@10 (ANALYSIS.json predictions.F4)")


BLOCKS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("H1 (one-sided, Holm over six)", ("H1",)),
    ("H2 and H2 by group (one-sided)", ("H2", "H2_group")),
    ("Placement (two-sided, Holm over two)", ("placement",)),
    ("Floor, all users (two-sided, Holm over five)", ("floor_all",)),
    ("Floor, sparse users (two-sided, Holm over five)", ("floor_sparse",)),
)


def _blocked(data: V2Data, ncols: int, cells) -> List[str]:
    rows: List[str] = []
    for title, families in BLOCKS:
        if rows:
            rows.append(r"\midrule")
        rows.append(_section(ncols, title))
        for key in BINDING_ROWS:
            if key[0] in families:
                rows.append(_line(cells(comparison(data, *key))))
    return rows


def _table_bootstrap(data: V2Data) -> Tuple[str, str, str]:
    def cells(row: Dict[str, str]) -> List[str]:
        return [_pair(row), GROUP_WORD[row["group"]], signed(float(row["mean_diff_ndcg"])),
                _interval(row, "ci95_boot_ndcg_low", "ci95_boot_ndcg_high"), signed(float(row["mean_diff_hr"])),
                _interval(row, "ci95_boot_hr_low", "ci95_boot_hr_high"), signed(float(row["mean_diff_mrr"])),
                _interval(row, "ci95_boot_mrr_low", "ci95_boot_mrr_high")]
    body = _tabular("llrcrcrc", r"Comparison & Users & $\Delta$NDCG@10 & Bootstrap & $\Delta$HR@10 & Bootstrap & "
                                r"$\Delta$MRR & Bootstrap", _blocked(data, 8, cells))
    return ("tab_rev_bootstrap.tex", body,
            f"{GEN}: COMPARISONS.csv binding and reported rows, mean_diff_* and ci95_boot_*_low/high (users only, "
            "10 000 resamples, seed 42; descriptive)")


def _table_groups(data: V2Data) -> Tuple[str, str, str]:
    n = 9
    rows: List[str] = []
    for title, family in (("H1 comparisons on medium and dense users (descriptive)", "H1"),
                          ("Placement by group (descriptive)", "placement_group"),
                          ("Floor on medium and dense users (descriptive)", "floor_group")):
        members = [r for r in data.comparisons if r["family"] == family and r["binding"] == "no"]
        if not members:
            raise V2IntegrityError(f"COMPARISONS.csv has no descriptive rows of {family}")
        if rows:
            rows.append(r"\midrule")
        rows.append(_section(n, title))
        for row in members:
            rows.append(_line([_pair(row), GROUP_WORD[row["group"]], signed(float(row["mean_diff_ndcg"])),
                               _interval(row, "ci95_bind_low", "ci95_bind_high"),
                               _interval(row, "ci95_boot_ndcg_low", "ci95_boot_ndcg_high"),
                               signed(float(row["mean_diff_hr"])), signed(float(row["rank_biserial_r"]), 3),
                               _p_unadjusted(row), _signs(row)]))
    body = _tabular("llrccrrrc", r"Comparison & Users & Difference & 95\% interval & Bootstrap & $\Delta$HR@10 & "
                                 r"$r$ & $p$ (two-sided) & Signs by seed", rows)
    return ("tab_rev_groups.tex", body,
            f"{GEN}: COMPARISONS.csv rows with binding = no of families H1, placement_group, floor_group; "
            "p_two_sided unadjusted (no Holm family; descriptive)")


def _table_variants(data: V2Data) -> Tuple[str, str, str]:
    rows = []
    for key in DESCRIPTIVE_ROWS:
        row = comparison(data, *key)
        per_seed = " / ".join(signed(float(row[f"d_seed{s}"])) for s in SEEDS)
        t = f"{signed(float(row['t_over_seeds']), 2)} ({pfmt(float(row['p_t_over_seeds']))})"
        rows.append(_line([GROUP_WORD[row["group"]], signed(float(row["mean_diff_ndcg"])),
                           _interval(row, "ci95_bind_low", "ci95_bind_high"),
                           _interval(row, "ci95_boot_ndcg_low", "ci95_boot_ndcg_high"),
                           signed(float(row["mean_diff_hr"])), signed(float(row["mean_diff_mrr"])),
                           signed(float(row["rank_biserial_r"]), 3), _p_unadjusted(row), per_seed, t]))
    body = _tabular("lrccrrrrcr", r"Users & Difference & 95\% interval & Bootstrap & $\Delta$HR@10 & $\Delta$MRR & "
                                  r"$r$ & $p$ (two-sided) & Per seed & $t$ ($p$)", rows)
    return ("tab_rev_variants.tex", body,
            f"{GEN}: COMPARISONS.csv family descriptive, adaptive_sum - adaptive_module (Adaptive minus Adaptive as "
            "cited); p unadjusted; t over the three seeds (descriptive)")


def _table_t_seeds(data: V2Data) -> Tuple[str, str, str]:
    def cells(row: Dict[str, str]) -> List[str]:
        return ([_pair(row), GROUP_WORD[row["group"]], pexact(registered_p(row)[0])]
                + [signed(float(row[f"d_seed{s}"])) for s in SEEDS]
                + [signed(float(row["t_over_seeds"]), 2), pfmt(float(row["p_t_over_seeds"]))])
    header = (r"Comparison & Users & $p$ (Holm) & " + " & ".join(rf"$D_{{{s}}}$" for s in SEEDS)
              + r" & $t$ & $p$ of $t$")
    body = _tabular("llrrrrrr", header, _blocked(data, 8, cells))
    return ("tab_rev_t_seeds.tex", body,
            f"{GEN}: COMPARISONS.csv binding and reported rows: the p of the registered test as the record prints "
            "it (holm_greater / holm_less in the direction of the verdict for H1, H2, H2 by group; holm_two_sided "
            "for placement and floor; four significant digits), d_seed42 / 43 / 44, t_over_seeds, p_t_over_seeds "
            "(paired t over the three seeds, 2 degrees of freedom; descriptive)")


def _tex_rule(text: str) -> str:
    """A rule string of ANALYSIS.json in TeX (comparison signs and minus in math)."""
    out = text.replace("<=", "@LE@").replace(">=", "@GE@")
    out = out.replace("<", "$<$").replace(">", "$>$").replace("@LE@", r"$\le$").replace("@GE@", r"$\ge$")
    return out.replace(" -0", " $-$0")


# English renderings of the predictions of final_runs/README.md section 9 (statement and, where
# ANALYSIS.json records no rule string, the rule of that section).
PREDICTIONS: Dict[str, Tuple[str, Optional[str]]] = {
    "F1": ("H2 marked: Personalized $-$ Baseline, all users", None),
    "F2": ("Above popularity: Personalized, PFedRec, Adaptive $-$ ItemPop, all users",
           "each $>$ 0 by more than 0.001; true if all three"),
    "F3": ("Baseline near popularity: $|$Baseline $-$ ItemPop$|$, all users", None),
    "F4": ("Test below validation: validation $-$ test, all users, five configurations",
           "each $>$ 0 by more than 0.001; true if all five"),
    "F5": ("The corrected fusion initialisation does not make Adaptive worse: Adaptive $-$ Adaptive (as cited)",
           None),
    "F6": ("Stable over seeds: SD over the three seeds, all users, five configurations", None),
    "F7": ("Sparse above dense: sparse $-$ dense, five configurations",
           "each $>$ 0 by more than 0.001; true if all five"),
    "F8": ("H1 not supported: overall verdict on H1", r"$\neq$ supported"),
    "F9": ("Adaptive above Baseline: H1 comparison with Baseline, all users", "= supported"),
    "F10": ("Mechanism for sparse users (relative): $\\Delta$ = (Adaptive $-$ Personalized) on sparse minus on "
            "dense users",
            r"true if $\Delta > 2\,\mathrm{SE}_\Delta$; false if $\Delta < -2\,\mathrm{SE}_\Delta$"),
}


def _observed(name: str, p: Dict[str, Any]) -> str:
    if "quantities" in p:
        order = [c for c in CONFIGS if c in p["quantities"]]
        fmt = f4 if name == "F6" else signed
        text = " / ".join(fmt(float(p["quantities"][c])) for c in order)
        if "states" in p:
            ok = sum(1 for c in order if p["states"][c] == "satisfied")
            text += f" ({ok}/{len(order)} satisfied)"
        return text
    if name == "F3":
        return f4(float(p["quantity"]))
    if "quantity" in p:
        return signed(float(p["quantity"]))
    if name == "F8":
        return f"{H1_OVERALL_WORD[p['h1_overall']]} (scenario {p['scenario']}: {signed(float(p['scenario_quantity']))})"
    if name == "F9":
        return VERDICT_WORD[p["comparison_verdict"]]
    if name == "F10":
        return rf"$\Delta$ = {signed(float(p['delta']))}, SE$_\Delta$ = {f4(float(p['se_delta']))}"
    raise V2IntegrityError(f"prediction {name} has no observed value")


def _table_predictions(data: V2Data) -> Tuple[str, str, str]:
    preds = data.analysis["predictions"]
    if sorted(preds, key=lambda k: int(k[1:])) != list(PREDICTIONS):
        raise V2IntegrityError(f"ANALYSIS.json predictions are {sorted(preds)}, registered F1-F10")
    rows = []
    for name, (statement, rule) in PREDICTIONS.items():
        p = preds[name]
        rule_text = _tex_rule(p["rule"]) if "rule" in p else rule
        if rule_text is None:
            raise V2IntegrityError(f"prediction {name} has no rule")
        rows.append(_line([name, statement, rule_text, _observed(name, p), PREDICTION_WORD[p["verdict"]]]))
    col = r">{\raggedright\arraybackslash}p{%s\linewidth}"
    spec = "@{}l" + col % "0.33" + col % "0.24" + col % "0.22" + "l@{}"
    body = _tabular(spec, r"\# & Prediction (registered before the runs) & Rule & Observed & Outcome", rows)
    return ("tab_rev_predictions.tex", body,
            f"{GEN}: ANALYSIS.json predictions F1-F10 (quantities, rule, verdict); statements rendered from "
            "final_runs/README.md section 9; five-value lists in the order Baseline / Personalized / PFedRec / "
            "Adaptive / Adaptive as cited")


def _table_params_comm(data: V2Data) -> Tuple[str, str, str]:
    params = v2_params(data)
    rows = []
    for c in ("baseline", "personalized", "pfedrec", "adaptive_sum"):
        pc = params[c]
        rows.append(_line([LABEL[c], f"{pc['global']:,}", f"{pc['private']:,}", f"{pc['upload']:,}",
                           f"{4 * pc['upload'] / 1024:,.0f}"]))
    body = _tabular("lrrrr", r"Method & Global (aggregated) & Local per client & "
                             r"Uploaded per participation$^{\dagger}$ & Upload (KiB)", rows)
    return ("tab_rev_params_comm.tex", body,
            f"{GEN}: revised-protocol dimensions (PLAN.json tuning_hparams) and catalogue / population "
            f"({BUNDLE_MAPPING}); what each method sends from its v2_method.py (Baseline: SHARED_KEYS and its own "
            "USER_KEYS row; others: GLOBAL_KEYS; Adaptive also UPLOAD_KEY, a d-dimensional prototype); bytes = "
            "parameters x 4 (float32), not measured on the wire")


def _table_tuning_grid(data: V2Data) -> Tuple[str, str, str]:
    ncols = 12
    head = (r"$K$ & lr & Agg./$\eta$ & Ext. & NDCG@10 & SE & HR@10 & Sparse & Medium & Dense & "
            r"$>$ItemPop & Sel. \\")
    lines = [r"\begingroup", r"\small", r"\setlength{\tabcolsep}{3pt}",
             rf"\begin{{longtable}}{{@{{}}rrllrrrrrrll@{{}}}}",
             r"\toprule", head, r"\midrule", r"\endfirsthead",
             r"\toprule", head, r"\midrule", r"\endhead",
             r"\midrule", rf"\multicolumn{{{ncols}}}{{r@{{}}}}{{\textit{{continued on the next page}}}} \\",
             r"\endfoot",
             r"\bottomrule", r"\endlastfoot"]
    seen = 0
    for c in CONFIGS:
        point = data.selected["selected"][c]["point"]
        rows = [r for r in data.tuning if r["configuration"] == c]
        if sum(1 for r in rows if r["point"] == point) != 1:
            raise V2IntegrityError(f"the selected point {point} of {c} is not once in TUNING_TABLE.csv")
        lines.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{LABEL[c]}}}}} \\")
        for r in rows:
            agg_eta = rf"$\eta$ = {gfmt(r['hp_lr_eta'])}" if r["hp_lr_eta"] else _agg(r["item_aggregation"])
            lines.append(_line([str(int(r["hp_local_epochs"])), r["hp_lr"], agg_eta, r["extension"] or "--",
                                f4(float(r["valid_ndcg10"])), f4(float(r["valid_ndcg10_se"])),
                                f4(float(r["valid_hr10"]))]
                               + [f4(float(r[f"valid_ndcg10_{g}"])) for g in ("sparse", "medium", "dense")]
                               + ["yes" if r["above_itempop"] == "True" else "no",
                                  r"$\ast$" if r["point"] == point else ""]))
        seen += len(rows)
    if seen != len(data.tuning):
        raise V2IntegrityError("TUNING_TABLE.csv has rows of an unknown configuration")
    lines += [r"\end{longtable}", r"\endgroup"]
    return ("tab_rev_tuning_grid.tex", "\n".join(lines),
            f"{GEN}: every row of TUNING_TABLE.csv (hp_*, item_aggregation, extension, valid_ndcg10 and _se, "
            "valid_hr10, group NDCG@10, above_itempop) in file order; Agg./eta = item aggregation (BPR-family) "
            "or lr_eta (PFedRec, whose aggregation is the mean); Sel. = SELECTED.json point; validation "
            "item, seed 7; longtable: input it outside any float and outside \\fittable")


def v2_tables(data: V2Data) -> List[Tuple[str, str, str]]:
    """Every generated table of the revised-protocol comparison.

    Parameters
    ----------
    data : V2Data
        The checked files.

    Returns
    -------
    List[Tuple[str, str, str]]
        ``(file name, body, header comment)``. Every body except the tuning grid is a booktabs
        ``tabular`` that the chapter wraps in ``\\fittable{\\input{...}}`` (as every table of
        ``build_assets.py``); the grid is a ``longtable`` input on its own.
    """
    return [_table_main(data), _table_comparisons(data), _table_floor(data), _table_selected(data),
            _table_protocols(data), _table_asymmetries(data), _table_runs(data), _table_collapse(data),
            _table_per_seed(data), _table_validation(data), _table_bootstrap(data), _table_groups(data),
            _table_variants(data), _table_t_seeds(data), _table_predictions(data), _table_tuning_grid(data),
            _table_params_comm(data)]


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def v2_figure(data: V2Data, path: Path, metadata: Dict[str, None]) -> None:
    """Learning curves: in-loop validation NDCG@10 of the round's clients, mean over the three seeds.

    One line per configuration and one for ItemPop scored on the same sampled clients (the client
    sample of a round is the same in every configuration of a seed, which is checked).

    Parameters
    ----------
    data : V2Data
        The checked files.
    path : Path
        Output PDF.
    metadata : Dict[str, None]
        PDF metadata to strip (``build_assets.PDF_META``) so that the file is byte-identical on a re-run.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vals: Dict[Tuple[str, int], List[float]] = {}
    pop: Dict[Tuple[str, int], float] = {}
    for r in data.curves:
        if r["valid_ndcg10"] == "":
            continue
        rnd = int(r["round"])
        vals.setdefault((r["configuration"], rnd), []).append(float(r["valid_ndcg10"]))
        key = (r["seed"], rnd)
        ip = float(r["itempop_valid_ndcg10"])
        if key in pop and not _close(pop[key], ip, 1e-12):
            raise V2IntegrityError(f"LEARNING_CURVES.csv: ItemPop differs between configurations at seed {key[0]}, "
                                   f"round {rnd} (the client sample must be the same)")
        pop[key] = ip
    rounds = sorted({rnd for (_c, rnd) in vals})
    if not rounds or any(len(vals.get((c, rnd), [])) != len(SEEDS) for c in CONFIGS for rnd in rounds):
        raise V2IntegrityError("LEARNING_CURVES.csv lacks an evaluated round of a configuration and seed")
    style = {"baseline": ("#7f7f7f", "-"), "personalized": ("#1f77b4", "-"), "pfedrec": ("#d62728", "-"),
             "adaptive_sum": ("#2ca02c", "-"), "adaptive_module": ("#2ca02c", "--")}
    rc = {"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
          "figure.dpi": 150}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        for c in CONFIGS:
            color, ls = style[c]
            ax.plot(rounds, [statistics.mean(vals[(c, rnd)]) for rnd in rounds], label=LABEL[c], color=color,
                    ls=ls, lw=1.2)
        ax.plot(rounds, [statistics.mean(pop[(s, rnd)] for s in SEEDS) for rnd in rounds],
                label="ItemPop (same clients)", color="black", ls=":", lw=1.2)
        ax.set_xlabel("Round")
        ax.set_ylabel("Validation NDCG@10 (sampled clients)")
        # Legend below the axes: inside, it covers the PFedRec curve.
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0))
        fig.savefig(path, metadata=metadata)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Superseded numbers
# ----------------------------------------------------------------------------
def superseded(numbers: Sequence[Tuple[str, str, str]],
               extra: Sequence[str] = SUPERSEDED_EXTRA) -> Dict[str, List[str]]:
    """The superseded macros, tables and figures (allowed in Appendix E only).

    A macro is superseded when its comment names one of the runs ``e81518``, ``f18e64``,
    ``869730`` or the centralised reference (its result file ``results/centralized/...`` or
    ``centralized params``; a bare "centralized" would also catch the PFedRec paper's centralised
    MF, a literature value), or when its value is such a run identifier (``RunBaselineId``,
    ``RunBaselineShort``). The macros of this module (``Rev*``,
    ``Coll*``) are never superseded: the ``Coll*`` comments name Phase 0 files kept in the
    directory of a superseded run, but they are the evidence of the defect and are cited outside
    Appendix E.

    The union with ``extra`` (``SUPERSEDED_EXTRA``: macros of the three runs whose comment does not
    name them) is returned in the order of ``numbers``; a name of ``extra`` that is not a macro of
    ``numbers`` is an error, so that the list cannot rot.

    Parameters
    ----------
    numbers : Sequence[Tuple[str, str, str]]
        ``(name, value, comment)`` of every macro of ``tables/numbers.tex``.
    extra : Sequence[str]
        Names that are superseded whatever their comment says.

    Returns
    -------
    Dict[str, List[str]]
        ``{"macros": [...], "tables": [...], "figures": [...]}``.

    Raises
    ------
    V2IntegrityError
        If a name of ``extra`` is not in ``numbers`` or is a ``Rev`` / ``Coll`` macro.
    """
    names = [n for n, _, _ in numbers]
    stale = [e for e in extra if e not in names or e.startswith(V2_PREFIXES)]
    if stale:
        raise V2IntegrityError(f"SUPERSEDED_EXTRA names that are not superseded macros of numbers.tex: {stale}")
    wanted = set(extra)
    macros = []
    for name, value, comment in numbers:
        if name.startswith(V2_PREFIXES):
            continue
        run = any(r in comment or r in value for r in SUPERSEDED_RUN_IDS)
        if run or any(m in comment for m in CENTRALIZED_MARKERS) or name in wanted:
            macros.append(name)
    return {"macros": macros, "tables": list(SUPERSEDED_TABLES), "figures": list(SUPERSEDED_FIGURES)}
