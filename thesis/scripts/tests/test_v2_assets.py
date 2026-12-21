"""Tests of ``thesis/scripts/v2_assets.py`` (the protocol v2 part of the thesis generator).

Run from the repository root::

    python3 -m pytest thesis/scripts/tests -q -p no:cacheprovider

The committed result files are the fixture of the positive cases; the negative cases build a
tiny synthetic tree (a few kilobytes) under ``tmp_path`` with :func:`make_tree`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

import v2_assets

ROOT = Path(__file__).resolve().parents[3]

FINAL = "results/federated_v2/final_runs"
TUNING = "results/federated_v2/tuning_seed7/runs"
CONFIGS = ("baseline", "personalized", "pfedrec", "adaptive_sum", "adaptive_module")
SEEDS = (42, 43, 44)
GROUPS = ("all", "sparse", "medium", "dense")
METRICS = ("ndcg10", "hr10", "mrr")
PHASE0 = {
    "baseline_best": ("baseline", "20260725-093704-e81518", "best"),
    "baseline_last": ("baseline", "20260725-093704-e81518", "last"),
    "adaptive_best": ("adaptive", "20260613-152226-869730", "best"),
    "adaptive_last": ("adaptive", "20260613-152226-869730", "last"),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, header: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf-8")


def _binding_rows() -> List[Dict[str, str]]:
    rows = []
    for x in ("baseline", "personalized", "pfedrec"):
        for g in ("all", "sparse"):
            rows.append({"family": "H1", "a": "adaptive_sum", "b": x, "group": g, "binding": "yes",
                         "verdict": "supported"})
    rows.append({"family": "H2", "a": "personalized", "b": "baseline", "group": "all", "binding": "yes",
                 "verdict": "supported"})
    for g in ("sparse", "medium", "dense"):
        rows.append({"family": "H2_group", "a": "personalized", "b": "baseline", "group": g,
                     "binding": "reported", "verdict": "supported"})
    for x in ("personalized", "baseline"):
        rows.append({"family": "placement", "a": "pfedrec", "b": x, "group": "all", "binding": "yes",
                     "verdict": "pfedrec_higher"})
    for fam, g in (("floor_all", "all"), ("floor_sparse", "sparse")):
        for c in CONFIGS:
            rows.append({"family": fam, "a": c, "b": "itempop", "group": g, "binding": "yes",
                         "verdict": "above_itempop"})
    for g in GROUPS:
        rows.append({"family": "descriptive", "a": "adaptive_sum", "b": "adaptive_module", "group": g,
                     "binding": "no", "verdict": ""})
    for r in rows:
        r.update({"mean_diff_ndcg": "0.01", "d_seed42": "0.01", "d_seed43": "0.01", "d_seed44": "0.01"})
    return rows


def make_tree(tmp_path: Path, tamper: Optional[str] = None, verdict: Optional[str] = None,
              drop_family: Optional[str] = None, classification: Optional[str] = None) -> Path:
    """Write a minimal, internally consistent result tree that ``load_v2`` accepts.

    Parameters
    ----------
    tmp_path : Path
        Root of the synthetic repository.
    tamper : str, optional
        Repository-relative path of a file to change after every hash was recorded.
    verdict : str, optional
        Verdict code written into the first H1 row of ``COMPARISONS.csv``.
    drop_family : str, optional
        Family whose rows are removed from ``COMPARISONS.csv``.
    classification : str, optional
        Classification letter of the first item of ``ANALYSIS.json``.

    Returns
    -------
    Path
        ``tmp_path``.
    """
    root = tmp_path
    # tuning
    selected = {"seed": 7, "selected": {}}
    _write_json(root / TUNING / "SELECTED.json", selected)
    _write_csv(root / TUNING / "TUNING_TABLE.csv", ["configuration", "point", "extension"],
               [{"configuration": "baseline", "point": "k1_lr0.005_mean", "extension": ""}])
    # plan
    plan = {"readme_rules_sha256": "r" * 64,
            "selected_file": f"{TUNING}/SELECTED.json", "selected_sha256": _sha(root / TUNING / "SELECTED.json"),
            "table_file": f"{TUNING}/TUNING_TABLE.csv", "table_sha256": _sha(root / TUNING / "TUNING_TABLE.csv"),
            "runs": [{"configuration": c, "seed": s} for s in SEEDS for c in CONFIGS]}
    _write_json(root / FINAL / "PLAN.json", plan)
    # main table (6 configurations x 2 targets x 4 groups x 3 metrics = 144 rows)
    header = ["configuration", "method", "target", "group", "metric", "n_users", "valid_seeds",
              "value_seed42", "value_seed43", "value_seed44", "mean_over_seeds", "sd_over_seeds", "label"]
    main_rows = []
    itempop: Dict[str, Dict[str, Dict[str, float]]] = {"test": {}, "valid": {}}
    for c in CONFIGS + ("itempop",):
        for t in ("test", "valid"):
            for g in GROUPS:
                for m in METRICS:
                    v = "0.5" if c == "itempop" else "0.2"
                    main_rows.append({"configuration": c, "method": "", "target": t, "group": g, "metric": m,
                                      "n_users": "1", "valid_seeds": "" if c == "itempop" else "3",
                                      "value_seed42": v, "value_seed43": v, "value_seed44": v,
                                      "mean_over_seeds": v, "sd_over_seeds": "0", "label": ""})
                    if c == "itempop":
                        itempop[t].setdefault(g, {"n": 1})[m] = 0.5
    _write_csv(root / FINAL / "analysis" / "MAIN_TABLE.csv", header, main_rows)
    # comparisons
    rows = _binding_rows()
    analysis_verdicts = {
        "H1": {"comparisons": [{"a": r["a"], "b": r["b"], "group": r["group"], "verdict": r["verdict"]}
                               for r in rows if r["family"] == "H1"],
               "counts": {"supported": 6, "refuted": 0, "inconclusive": 0, "invalid": 0},
               "overall": "supported", "adaptive_sum_diverged_seeds": []},
        "H2": {"a": "personalized", "b": "baseline", "group": "all", "verdict": "supported"},
    }
    for fam in ("H2_group", "placement", "floor_all", "floor_sparse"):
        analysis_verdicts[fam] = [{"a": r["a"], "b": r["b"], "group": r["group"], "verdict": r["verdict"]}
                                  for r in rows if r["family"] == fam]
    if verdict is not None:
        rows[0]["verdict"] = verdict
    if drop_family is not None:
        rows = [r for r in rows if r["family"] != drop_family]
    _write_csv(root / FINAL / "analysis" / "COMPARISONS.csv", list(rows[0].keys()), rows)
    _write_csv(root / FINAL / "analysis" / "LEARNING_CURVES.csv",
               ["configuration", "seed", "round", "train_loss", "n", "valid_ndcg10", "valid_hr10",
                "itempop_valid_ndcg10", "itempop_valid_hr10"], [])
    # analysis
    items = [{"index": i + 1, "configuration": c, "seed": s, "classification": "a",
              "run_dir": f"{FINAL}/runs/{c}/seed{s}/flower/x/run{i + 1}"}
             for i, (s, c) in enumerate((s, c) for s in SEEDS for c in CONFIGS)]
    if classification is not None:
        items[0]["classification"] = classification
    analysis = {"readme_rules_sha256": "r" * 64,
                "inputs_sha256": {f"{FINAL}/PLAN.json": _sha(root / FINAL / "PLAN.json")},
                "items": items, "verdicts": analysis_verdicts, "itempop": itempop}
    _write_json(root / FINAL / "analysis" / "ANALYSIS.json", analysis)
    # phase 0
    for module, run, state in PHASE0.values():
        _write_json(root / "results" / "federated" / module / run / "phase0" / f"global_state_scale_{state}.json",
                    {"path": f"results/federated/{module}/{run}/global_state_{state}.pt",
                     "tensors": [{"name": "item_embeddings.weight", "mean_abs": 0.0005,
                                  "xavier_mean_abs": 0.02, "ratio_to_xavier": 0.025}]})
    if tamper is not None:
        with open(root / tamper, "a", encoding="utf-8") as fh:
            fh.write("\n")
    return root


# ----------------------------------------------------------------------------------------
# Task 1: loading, integrity, macros
# ----------------------------------------------------------------------------------------
def test_loads_committed_results():
    data = v2_assets.load_v2(ROOT)
    assert len(data.main) == 144 and len(data.comparisons) == 48 and len(data.tuning) == 150


def test_main_values_match_record():
    data = v2_assets.load_v2(ROOT)
    assert round(v2_assets.main_value(data, "pfedrec", "test", "all", "ndcg10")[0], 4) == 0.3713
    assert round(v2_assets.main_value(data, "adaptive_sum", "test", "sparse", "ndcg10")[0], 4) == 0.3697


def test_h1_rows_and_verdicts():
    data = v2_assets.load_v2(ROOT)
    row = v2_assets.comparison(data, "H1", "adaptive_sum", "personalized", "all")
    assert row["verdict"] == "refuted" and round(float(row["mean_diff_ndcg"]), 4) == -0.0211


def test_macros_are_named_and_unique():
    macros = v2_assets.v2_macros(v2_assets.load_v2(ROOT))
    names = [m[0] for m in macros]
    assert len(names) == len(set(names))
    assert all(n.isalpha() and n.startswith(("Rev", "Coll")) for n in names)
    values = dict((m[0], m[1]) for m in macros)
    assert values["RevNdcgPfedrec"] == "0.3713" and values["RevDAdaptiveVsPersonalized"] == r"\mbox{-0.0211}"
    assert values["RevCiAdaptiveVsPersonalized"] == r"\mbox{[-0.0281, -0.0142]}"
    assert all(m[2] for m in macros)                      # every macro names its source


def test_refuses_changed_input(tmp_path):                 # Review Focus 1
    root = make_tree(tmp_path, tamper="results/federated_v2/final_runs/PLAN.json")
    with pytest.raises(v2_assets.V2IntegrityError, match="sha256"):
        v2_assets.load_v2(root)


def test_refuses_unknown_verdict(tmp_path):               # Review Focus 2
    root = make_tree(tmp_path, verdict="better")
    with pytest.raises(v2_assets.V2IntegrityError, match="verdict"):
        v2_assets.load_v2(root)


def test_requires_binding_rows(tmp_path):                 # Review Focus 2
    root = make_tree(tmp_path, drop_family="H2")
    with pytest.raises(v2_assets.V2IntegrityError, match="H2"):
        v2_assets.load_v2(root)


def test_refuses_unclassified_item(tmp_path):
    root = make_tree(tmp_path, classification="d")
    with pytest.raises(v2_assets.V2IntegrityError, match="classif"):
        v2_assets.load_v2(root)


# Regression tests of the checks added beyond the plan's list --------------------------------
def test_synthetic_tree_is_accepted(tmp_path):
    data = v2_assets.load_v2(make_tree(tmp_path))
    assert len(data.main) == 144 and set(data.phase0) == set(PHASE0)


def test_refuses_changed_tuning_selection(tmp_path):
    root = make_tree(tmp_path, tamper=f"{TUNING}/SELECTED.json")
    with pytest.raises(v2_assets.V2IntegrityError, match="sha256"):
        v2_assets.load_v2(root)


def test_refuses_verdict_that_differs_from_analysis(tmp_path):
    root = make_tree(tmp_path, verdict="refuted")          # registered code, but ANALYSIS.json says supported
    with pytest.raises(v2_assets.V2IntegrityError, match="verdict"):
        v2_assets.load_v2(root)


def test_comparison_and_main_value_refuse_unknown_rows():
    data = v2_assets.load_v2(ROOT)
    with pytest.raises(v2_assets.V2IntegrityError):
        v2_assets.comparison(data, "H1", "adaptive_sum", "itempop", "all")
    with pytest.raises(v2_assets.V2IntegrityError):
        v2_assets.main_value(data, "pfedrec", "test", "all", "auc")


def test_p_values_follow_the_build_assets_format():
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(v2_assets.load_v2(ROOT)))
    assert values["RevPAdaptiveVsPersonalizedSparse"] == r"$1.8\times10^{-4}$"   # holm_less 1.789e-04
    assert values["RevPBaselineVsItempop"] == "0.0169"                            # holm_two_sided
    assert values["RevPAdaptiveVsPersonalized"] == r"$<10^{-10}$"
    assert values["RevHrDBaselineVsItempop"] == "+0.0018"
    assert values["RevNMedium"] == "2,322" and values["RevTuningPoints"] == "150"
    assert values["RevGridPointsRegistered"] == "120" and values["RevSelPfedrecLrEta"] == "20"
    assert values["CollRatioBaselineBest"] == "0.0216" and values["CollInitScale"] == "0.019947"


# ----------------------------------------------------------------------------------------
# Task 2: generated tables, figure, superseded list
# ----------------------------------------------------------------------------------------
TABLE_NAMES = {
    "tab_rev_main.tex", "tab_rev_comparisons.tex", "tab_rev_floor.tex", "tab_rev_selected.tex",
    "tab_rev_protocols.tex", "tab_rev_asymmetries.tex", "tab_rev_runs.tex", "tab_collapse.tex",
    "tab_rev_per_seed.tex", "tab_rev_validation.tex", "tab_rev_bootstrap.tex", "tab_rev_groups.tex",
    "tab_rev_variants.tex", "tab_rev_t_seeds.tex", "tab_rev_predictions.tex", "tab_rev_tuning_grid.tex",
}


@pytest.fixture(scope="module")
def committed():
    return v2_assets.load_v2(ROOT)


def _data_rows(lines: List[str]) -> List[str]:
    return [ln for ln in lines if ln.rstrip().endswith("\\\\") and not ln.lstrip().startswith("\\multicolumn")
            and "\\toprule" not in ln and "\\midrule" not in ln]


def test_tables_have_registered_rows(committed):
    tables = {name: body for name, body, _ in v2_assets.v2_tables(committed)}
    assert set(tables) == TABLE_NAMES
    lines = tables["tab_rev_comparisons.tex"].splitlines()
    start = next(i for i, ln in enumerate(lines) if "H1:" in ln)
    end = next(i for i, ln in enumerate(lines) if "H1 overall" in ln)
    assert len(_data_rows(lines[start + 1:end])) == 6
    assert "2 supported, 4 refuted" in lines[end]
    assert "0.3713" in tables["tab_rev_main.tex"]
    grid = tables["tab_rev_tuning_grid.tex"].splitlines()
    assert sum(1 for ln in grid if ln[:1].isdigit() and ln.rstrip().endswith("\\\\")) == 150
    assert len(_data_rows(tables["tab_rev_runs.tex"].splitlines()[3:])) == 15
    assert len(_data_rows(tables["tab_collapse.tex"].splitlines()[3:])) == 4
    # Every body is either the grid's longtable or a booktabs tabular that the chapter wraps in
    # \fittable{\input{...}}, as all generated tables of build_assets.py are (adapted from the plan's
    # "contains \fittable{": the house style puts \fittable at the include site, never in the file).
    for name, body in tables.items():
        if name == "tab_rev_tuning_grid.tex":
            assert "\\begin{longtable}" in body and "\\end{longtable}" in body
        else:
            assert body.startswith("\\begin{tabular}") and body.rstrip().endswith("\\end{tabular}"), name
            assert "\\toprule" in body and "\\bottomrule" in body, name
        assert "\\fittable" not in body, name


def test_registered_verdict_words_only(committed):
    tables = {name: body for name, body, _ in v2_assets.v2_tables(committed)}
    comp = tables["tab_rev_comparisons.tex"] + tables["tab_rev_floor.tex"]
    for code in ("pfedrec_higher", "below_itempop", "above_itempop", "inconclusive"):
        assert code not in comp
    assert "PFedRec higher" in comp and "below ItemPop" in comp and "above ItemPop" in comp
    assert "Adaptive (as cited; descriptive)" in tables["tab_rev_main.tex"]
    protocols = tables["tab_rev_protocols.tex"]
    assert ("Baseline: uniform $\\to$ by number of positives; Personalized, Adaptive: proportional to "
            "positives in both; PFedRec: uniform in both") in protocols


def test_no_banned_terms_in_tables(committed):
    for name, body, header in v2_assets.v2_tables(committed):
        text = body + "\n" + header
        assert not re.search(r"\b(workstation|cpu|lean|wrapper)\b", text, flags=re.I), name
        assert "W\\&B" not in text and "W&B" not in text, name


def test_superseded_lists_old_bpr_macros():
    got = v2_assets.superseded([("NdcgBaseline", "0.1882", "e81518 final_metrics.best"),
                                ("NdcgPfedrec", "0.3447", "cf72e0 final_metrics.best")])
    assert got["macros"] == ["NdcgBaseline"]
    assert "tab_runs_superseded.tex" in got["tables"] and "tab_main.tex" in got["tables"]
    assert got["figures"] == ["fig_training_curves.pdf", "fig_group_bars.pdf"]
    more = v2_assets.superseded([
        ("RunBaselineId", "20260725-093704-e81518", "run id"),                       # id in the value
        ("NdcgCentralBpr", "0.3332", "results/centralized/bpr_mf_centralized_results.json"),
        ("CollRatioBaselineBest", "0.0216",
         "results/federated/baseline/20260725-093704-e81518/phase0/global_state_scale_best.json"),
        ("CentralBprDim", "128", "centralized params"),
        ("PublishedCentralMfNdcg", "0.4137", "PFedRec paper Table 2, centralized MF on ML-1M"),  # literature
        ("RevNdcgBaseline", "0.2354", "MAIN_TABLE.csv")])
    assert more["macros"] == ["RunBaselineId", "NdcgCentralBpr", "CentralBprDim"]


def test_generation_is_deterministic(committed, tmp_path):
    assert v2_assets.v2_tables(committed) == v2_assets.v2_tables(committed)
    assert v2_assets.v2_macros(committed) == v2_assets.v2_macros(committed)
    meta = {"CreationDate": None, "ModDate": None}
    v2_assets.v2_figure(committed, tmp_path / "a.pdf", meta)
    v2_assets.v2_figure(committed, tmp_path / "b.pdf", meta)
    assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()
