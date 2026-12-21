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

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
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
    """

    main: List[Dict[str, str]]
    comparisons: List[Dict[str, str]]
    curves: List[Dict[str, str]]
    analysis: Dict[str, Any]
    plan: Dict[str, Any]
    selected: Dict[str, Any]
    tuning: List[Dict[str, str]]
    phase0: Dict[str, Dict[str, Any]]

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
    ``ANALYSIS.json`` ``itempop``; each Phase 0 file describes the checkpoint of its directory.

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
    return pfmt(float(row[column]), structural), reading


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
    f10 = preds["F10"]
    add("RevFTenDelta", signed(float(f10["delta"])), "ANALYSIS.json predictions.F10.delta")
    add("RevFTenSe", f4(float(f10["se_delta"])), "ANALYSIS.json predictions.F10.se_delta")
    first = [float(r["train_loss"]) for r in data.curves if r["configuration"] == "baseline" and r["round"] == "1"]
    last = [float(r["train_loss"]) for r in data.curves if r["configuration"] == "baseline" and r["round"] == "100"]
    if len(first) != len(SEEDS) or len(last) != len(SEEDS):
        raise V2IntegrityError("LEARNING_CURVES.csv lacks round 1 or round 100 of a Baseline seed")
    add("RevBaselineLossFirst", f4(statistics.mean(first)),
        "LEARNING_CURVES.csv configuration=baseline round=1 train_loss, mean over seeds")
    add("RevBaselineLossLastMin", f4(min(last)), "LEARNING_CURVES.csv configuration=baseline round=100 train_loss, min over seeds")
    add("RevBaselineLossLastMax", f4(max(last)), "LEARNING_CURVES.csv configuration=baseline round=100 train_loss, max over seeds")
    add("RevPenaltyUsers", str(PENALTY_USERS),
        "documented literal: docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md Section 6 "
        "(users under the n < 20 penalty of Adaptive, revised-protocol statistics)")
    add("RevPenaltyUsersOriginal", str(PENALTY_USERS_ORIGINAL),
        "documented literal: same place (the same penalty with the original-protocol statistics)")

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
    return out


def _agg(value: str) -> str:
    return {"rowwise": "row-wise", "mean": "mean"}[value]

