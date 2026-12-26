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
              drop_family: Optional[str] = None, classification: Optional[str] = None,
              method_symbols: Optional[Dict[str, Dict[str, Any]]] = None) -> Path:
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
    method_symbols : Dict[str, Dict[str, Any]], optional
        Replacement module constants of a v2 method file, by configuration.

    Returns
    -------
    Path
        ``tmp_path``.
    """
    root = tmp_path
    # tuning: registered grid and its extension (one added point per configuration)
    grid = {"configurations": {c: {"points": [{"id": "k1_lr0.1", "set": {"local_epochs": 1, "lr": 0.1},
                                               "item_aggregation": "mean"}]} for c in CONFIGS}}
    _write_json(root / "results/federated_v2/tuning_seed7/GRID.json", grid)
    for c in CONFIGS:
        grid["configurations"][c]["points"].append({"id": "k1_lr0.4", "set": {"local_epochs": 1, "lr": 0.4},
                                                    "item_aggregation": "mean", "extension": "high"})
    _write_json(root / TUNING / "GRID_EXT.json", grid)
    selected = {"seed": 7, "selected": {}, "grid_file": f"{TUNING}/GRID_EXT.json",
                "grid_sha256": _sha(root / TUNING / "GRID_EXT.json")}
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
    # data bundle: mapping and index (contract = canonical hash of the index without it)
    _write_json(root / "data/derived_v2/mapping.json", {"num_items": 2, "num_users": 1})
    index = {"mapping_sha256": _sha(root / "data/derived_v2/mapping.json"), "schema_version": 1}
    index["contract_sha256"] = hashlib.sha256(
        json.dumps(index, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    _write_json(root / "data/derived_v2/index_v2.json", index)
    # the four v2 method files: only their module constants are read
    for c, symbols in v2_assets.V2_METHOD_SYMBOLS.items():
        symbols = dict(symbols, **(method_symbols or {}).get(c, {}))
        path = root / v2_assets.V2_METHOD_FILES[c]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{k} = {v!r}\n" for k, v in symbols.items()), encoding="utf-8")
    analysis = {"readme_rules_sha256": "r" * 64, "bundle_contract": index["contract_sha256"],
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
    "tab_rev_params_comm.tex",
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
    # the protocols table lists only what separates the PFedRec runs of the two protocols
    protocols = tables["tab_rev_protocols.tex"]
    for absent in ("Weight decay", "Proximal", "Initial user vectors", "Client weights", "BPR-family"):
        assert absent not in protocols, absent
    assert "Training of PFedRec (three differences)" in protocols


def test_no_banned_terms_in_tables(committed):
    for name, body, header in v2_assets.v2_tables(committed):
        text = body + "\n" + header
        assert not re.search(r"\b(workstation|cpu|lean|wrapper)\b", text, flags=re.I), name
        assert "W\\&B" not in text and "W&B" not in text, name


def test_superseded_lists_old_bpr_macros():
    # extra=() : the plan's two-macro example; the explicit list is tested on numbers.tex below
    got = v2_assets.superseded([("NdcgBaseline", "0.1882", "e81518 final_metrics.best"),
                                ("NdcgPfedrec", "0.3447", "cf72e0 final_metrics.best")], extra=())
    assert got["macros"] == ["NdcgBaseline"]
    assert "tab_runs_superseded.tex" in got["tables"] and "tab_main.tex" in got["tables"]
    assert "tab_collapse.tex" in got["tables"]
    assert got["figures"] == ["fig_training_curves.pdf", "fig_group_bars.pdf"]
    more = v2_assets.superseded([
        ("RunBaselineId", "20260725-093704-e81518", "run id"),                       # id in the value
        ("NdcgCentralBpr", "0.3332", "results/centralized/bpr_mf_centralized_results.json"),
        ("CollRatioBaselineBest", "0.0216",
         "results/federated/baseline/20260725-093704-e81518/phase0/global_state_scale_best.json"),
        ("CentralBprDim", "128", "centralized params"),
        ("PublishedCentralMfNdcg", "0.4137", "PFedRec paper Table 2, centralized MF on ML-1M"),  # literature
        ("RevNdcgBaseline", "0.2354", "MAIN_TABLE.csv")], extra=())
    assert more["macros"] == ["RunBaselineId", "NdcgCentralBpr", "CollRatioBaselineBest", "CentralBprDim"]


def test_generation_is_deterministic(committed, tmp_path):
    assert v2_assets.v2_tables(committed) == v2_assets.v2_tables(committed)
    assert v2_assets.v2_macros(committed) == v2_assets.v2_macros(committed)
    meta = {"CreationDate": None, "ModDate": None}
    v2_assets.v2_figure(committed, tmp_path / "a.pdf", meta)
    v2_assets.v2_figure(committed, tmp_path / "b.pdf", meta)
    assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()



# ----------------------------------------------------------------------------------------
# Additions A-B: revised-protocol configuration and upload-size macros; explicit superseded list
# ----------------------------------------------------------------------------------------
def _numbers_tex() -> List[tuple]:
    text = (ROOT / "thesis" / "tables" / "numbers.tex").read_text(encoding="utf-8")
    return [(n, v, c) for n, v, c in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}  % (.*)", text)]


def test_superseded_names_are_listed_and_not_written():
    # tables/superseded.json lists what build_assets.main() did not write into the thesis
    listed = json.loads((ROOT / "thesis" / "tables" / "superseded.json").read_text(encoding="utf-8"))
    defined = {n for n, _, _ in _numbers_tex()}
    macros = listed["macros"]
    assert set(v2_assets.SUPERSEDED_EXTRA) <= set(macros)
    assert len(macros) == len(set(macros))
    assert not set(macros) & defined
    assert any(m.startswith("Coll") for m in macros) and not any(m.startswith("Rev") for m in macros)
    for name in listed["tables"]:
        assert not (ROOT / "thesis" / "tables" / name).exists(), name
    for name in listed["figures"]:
        assert not (ROOT / "thesis" / "figures" / name).exists(), name
    for kept in ("PeakToTailPfedrec", "CacheMissesPfedrec", "StaleAfterBestPct", "BytesUploadPfedrec",
                 "ParamsPfedrecGlobal", "ParamsPfedrecLocal", "DimPfedrec", "NdcgPfedrec"):
        assert kept not in macros and kept in defined, kept


def test_superseded_refuses_a_stale_extra_name():
    with pytest.raises(v2_assets.V2IntegrityError, match="SUPERSEDED_EXTRA"):
        v2_assets.superseded([("NdcgBaseline", "0.1882", "e81518")], extra=("NoSuchMacro",))


def test_revised_configuration_macros(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    expected = {"RevDimBpr": "64", "RevDimPfedrec": "32", "RevMlpHidden": "512--256--128", "RevDropout": "0.1",
                "RevBatchSize": "256", "RevNegativesBpr": "1", "RevNegativesPfedrec": "4",
                "RevClientsPerRound": "604", "RevRounds": "100", "RevPrototypeMomentum": "0.9",
                "RevAlphaMin": "0.1", "RevAlphaMax": "0.95", "RevGridK": "1, 4, 16",
                "RevGridLrBpr": "0.005, 0.02, 0.08, 0.32", "RevGridLrPfedrec": "0.025, 0.1, 0.4, 1.6",
                "RevGridLrEta": "20, 80", "RevGridPointsPerConfig": "24", "RevExtensionPointsPerConfig": "6",
                "RevExtensionLrBpr": "1.28", "RevExtensionLrPfedrec": "6.4"}
    for name, value in expected.items():
        assert values[name] == value, name


def test_upload_sizes_pinned_by_hand(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    # PFedRec sends its item table (3706 x 32) and the shared head bias (1)
    assert values["RevParamsUploadPfedrec"] == f"{3706 * 32 + 1:,}"
    # Baseline sends the shared item side (3706 x 64 + 3706 + 1) and its own user row and bias (64 + 1)
    assert values["RevParamsUploadBaseline"] == f"{3706 * 64 + 3706 + 1 + 64 + 1:,}"
    # Adaptive adds its 64-dimensional user prototype to the shared item side
    assert values["RevParamsUploadAdaptive"] == f"{3706 * 64 + 3706 + 1 + 64:,}"
    assert values["RevParamsPrivateAdaptive"] == "197,701" and values["RevParamsPrivateBaseline"] == "0"
    assert values["RevBytesUploadPfedrec"] == f"{4 * (3706 * 32 + 1) / 1024:,.0f}"


def test_refuses_changed_method_keys(tmp_path):
    root = make_tree(tmp_path, method_symbols={"pfedrec": {"GLOBAL_KEYS": ("embedding_item.weight",)}})
    with pytest.raises(v2_assets.V2IntegrityError, match="keys|GLOBAL_KEYS"):
        v2_assets.load_v2(root)


def test_refuses_grid_that_is_not_the_extension_base(tmp_path):
    root = make_tree(tmp_path)
    grid_path = root / "results/federated_v2/tuning_seed7/GRID.json"
    grid = json.loads(grid_path.read_text())
    grid["configurations"]["baseline"]["points"][0]["set"]["lr"] = 0.2
    grid_path.write_text(json.dumps(grid))
    with pytest.raises(v2_assets.V2IntegrityError, match="GRID"):
        v2_assets.load_v2(root)


# ----------------------------------------------------------------------------------------
# Further revised-protocol macros and two table fixes
# ----------------------------------------------------------------------------------------
def test_further_revised_macros(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    expected = {"RevUsers": "6{,}040", "RevSparseMinTrain": "18", "RevSparseMaxTrain": "28",
                "RevMedianTrainItems": "94", "RevParamsPerInteractionSparse": "8,983",
                "RevParamsPerInteractionMedium": "3,729", "RevParamsPerInteractionDense": "937",
                "RevFusionNegativeShare": "49.8", "RevTuningHours": "138.1", "RevFinalHoursRuns": "5.37",
                "RevFinalHoursSecond": "15.85", "RevRegistrationCommit": "0eca653", "RevRunCommit": "3af9eef",
                "RevBundleContract": "84c2ce45c7dd", "RevSoftPython": "3.13.5", "RevSoftTorch": "2.9.1",
                "RevSoftNumpy": "2.2.6", "RevSoftFlwr": "1.24.0", "RevSoftScipyAnalysis": "1.18.1",
                "RevSoftNumpyAnalysis": "2.4.1", "RevSoftPandasAnalysis": "3.0.0"}
    for name, value in expected.items():
        assert values[name] == value, name


def test_sparse_bounds_are_the_registered_ones():
    v2_assets.check_sparse_bounds(18, 28)
    with pytest.raises(v2_assets.V2IntegrityError, match="18"):
        v2_assets.check_sparse_bounds(17, 28)


def test_fusion_share_needs_the_figure_of_the_tuning_readme():
    text = (ROOT / "results/federated_v2/tuning_seed7/README.md").read_text(encoding="utf-8")
    assert v2_assets.fusion_negative_share(text) == "49.8"
    with pytest.raises(v2_assets.V2IntegrityError, match="3008"):
        v2_assets.fusion_negative_share(text.replace("3008/6040", "3010/6040"))


def test_selected_table_has_one_value_and_one_se_line_per_configuration(committed):
    body = dict((n, b) for n, b, _ in v2_assets.v2_tables(committed))["tab_rev_selected.tex"]
    lines = body.splitlines()
    assert lines[0].startswith("\\begin{tabular}{@{}l"), "first column must not wrap (no p-column)"
    for label in ("Baseline", "Personalized", "PFedRec", "Adaptive", "Adaptive (as cited)"):
        idx = [i for i, ln in enumerate(lines) if ln.startswith(label + " &")]
        assert len(idx) == 1, label
        se = lines[idx[0] + 1]
        assert se.startswith(" &") and se.count("(") == 5, label


def test_protocols_seed_row_states_what_was_seeded(committed):
    body = dict((n, b) for n, b, _ in v2_assets.v2_tables(committed))["tab_rev_protocols.tex"]
    row = next(ln for ln in body.splitlines() if ln.startswith("Seeds"))
    assert "client sampling, training negatives and candidate lists seeded" in row
    assert "initialisation and data order not seeded" in row
    assert "seeds 42, 43, 44" in row and "every random draw of training derived from the run seed" in row


def test_nocal_run_hours_macro():
    import build_assets
    text = (ROOT / "thesis" / "tables" / "numbers.tex").read_text(encoding="utf-8")
    hours = build_assets.load_run(build_assets.PFEDREC_NOCAL).wall_hours
    assert f"\\newcommand{{\\RunPfedrecNocalHours}}{{{hours:.0f}}}" in text


# ----------------------------------------------------------------------------------------
# Review of Chapters 3 and 4: calibration row, item-table and negatives rows
# ----------------------------------------------------------------------------------------
def test_protocols_calibration_row_names_the_calibrated_pfedrec_run(committed):
    body = dict((n, b) for n, b, _ in v2_assets.v2_tables(committed))["tab_rev_protocols.tex"]
    row = next(ln for ln in body.splitlines() if ln.startswith("Final calibration epoch"))
    assert row == r"Final calibration epoch & the calibrated PFedRec run & none \\"


def test_asymmetries_item_table_and_negatives_rows(committed):
    name, body, header = next(t for t in v2_assets.v2_tables(committed) if t[0] == "tab_rev_asymmetries.tex")
    lines = body.splitlines()
    differ = lines.index(next(ln for ln in lines if "Still different" in ln))
    init = next(i for i, ln in enumerate(lines) if ln.startswith("Initial item table"))
    neg = next(i for i, ln in enumerate(lines) if ln.startswith("Training negatives redrawn"))
    assert init > differ and neg > differ
    assert lines[init] == (r"Initial item table & Xavier-uniform, one draw shared by the three & "
                           r"Xavier-uniform, one draw shared by the three & normal (default of an embedding layer) "
                           r"& Xavier-uniform, one draw shared by the three \\")
    assert lines[neg] == (r"Training negatives redrawn & at every batch of every local epoch & at every batch of "
                          r"every local epoch & once per participation & at every batch of every local epoch \\")
    for symbol in ("seeding.py initial_item_tables", "PFedRecMLP.embedding_item", "_sample_negatives_seeded",
                   "prepare_user_train_data"):
        assert symbol in header, symbol


# ----------------------------------------------------------------------------------------
# Review of Chapter 5: macros, exact p values, floor label
# ----------------------------------------------------------------------------------------
def test_chapter5_review_macros(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    assert values["RevGridKMax"] == "16" and values["RevGridLrEtaMin"] == "20"
    assert values["RevHrCiBaselineVsItempop"] == r"\mbox{[-0.0048, +0.0083]}"
    assert values["RevHrCiBaselineVsItempopSparse"] == r"\mbox{[-0.0581, -0.0251]}"
    assert values["RevPredictionsIndistinguishable"] == "1"
    assert values["RevTuningPredictionsRefuted"] == "4"


def test_matched_grid_macros(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    assert values["RevMatchedGridPoints"] == "30"
    assert values["RevMatchedPersonalizedHigher"] == "27"
    assert values["RevMatchedDiffAtBaselineSel"] == r"\mbox{-0.0065}"       # k1_lr1.28_rowwise
    assert values["RevMatchedDiffAtPersonalizedSel"] == "+0.1228"            # k16_lr0.08_rowwise
    diffs = v2_assets.matched_tuning_differences(committed, "baseline", "personalized")
    assert len(diffs) == 30 and sorted(p for p, d in diffs.items() if d <= 0) == [
        "k1_lr0.005_mean", "k1_lr0.005_rowwise", "k1_lr1.28_rowwise"]
    # PFedRec has another third axis (the item-rate factor), so it has no grid to share with a BPR method
    with pytest.raises(v2_assets.V2IntegrityError, match="not unique"):
        v2_assets.matched_tuning_differences(committed, "baseline", "pfedrec")


def test_user_rows_macros(committed):
    values = dict((m[0], m[1]) for m in v2_assets.v2_macros(committed))
    # RESULT.md of the diagnostic: case (iii), S1 - OWN on the test list, all users
    assert values["RevRowsDSOne"] == r"\mbox{-0.0109}"
    assert values["RevRowsCiSOne"] == r"\mbox{[-0.0133, -0.0084]}"
    assert values["RevRowsDSOnePerSeed"] == r"\mbox{-0.0114}, \mbox{-0.0095}, \mbox{-0.0117}"
    assert values["RevRowsOwn"] == values["RevNdcgBaseline"] == "0.2354"
    assert values["RevRowsDSOneSparse"] == "+0.0006" and values["RevRowsDSOneDense"] == r"\mbox{-0.0201}"
    assert values["RevRowsCiSOneDense"] == r"\mbox{[-0.0248, -0.0153]}"
    assert values["RevRowsRankChanged"] == "0.6189"
    assert values["RevRowsRMedian"] == "0.3681" and values["RevRowsRMedianDense"] == "1.0385"
    assert values["RevRowsShareAboveOne"] == "0.2481" and values["RevRowsHeavyUsers"] == "364"
    assert values["RevRowsMeanAbsRatio"] == "1.5604" and values["RevRowsMeanAbsRatioLight"] == "1.2945"
    assert (values["RevRowsPredictionsTotal"], values["RevRowsPredictionsHeld"],
            values["RevRowsPredictionsRefuted"], values["RevRowsPredictionsIndistinguishable"]) == ("8", "6", "0", "2")


def test_user_rows_macros_refuse_another_case(committed, tmp_path):
    import copy, dataclasses, json
    record = json.loads((ROOT / v2_assets.USER_ROWS_ANALYSIS).read_text(encoding="utf-8"))
    for mutate, match in ((lambda r: r["reporting"].update(case="i"), "case"),
                          (lambda r: r["trust_checks"]["T3"].update(status="fail"), "trust checks")):
        changed = copy.deepcopy(record)
        mutate(changed)
        target = tmp_path / match.replace(" ", "_") / v2_assets.USER_ROWS_ANALYSIS
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(changed), encoding="utf-8")
        other = dataclasses.replace(committed, root=tmp_path / match.replace(" ", "_"))
        with pytest.raises(v2_assets.V2IntegrityError, match=match):
            v2_assets.user_rows_macros(other)


def test_tuning_refuted_count_is_read_from_the_record():
    text = (ROOT / "results/federated_v2/tuning_seed7/RESULT.md").read_text(encoding="utf-8")
    assert v2_assets.tuning_predictions_refuted(text) == ["D2", "D4b", "D5", "D8"]
    with pytest.raises(v2_assets.V2IntegrityError, match="four"):
        v2_assets.check_tuning_refuted(v2_assets.tuning_predictions_refuted(
            text.replace("| Đúng | 0.0016 / 0.0016 / 0.0022", "| Sai | 0.0016 / 0.0016 / 0.0022")))


def test_exact_p_format():
    assert v2_assets.pexact(3.4694649499531563e-15) == r"$3.469\times10^{-15}$"
    assert v2_assets.pexact(1.788688336533001e-04) == r"$1.789\times10^{-4}$"
    assert v2_assets.pexact(0.016884598807898443) == "0.0169"
    assert v2_assets.pexact(0.0) == r"$<10^{-300}$"


def test_t_seeds_table_carries_the_unbounded_holm_p(committed):
    body = dict((n, b) for n, b, _ in v2_assets.v2_tables(committed))["tab_rev_t_seeds.tex"]
    lines = body.splitlines()
    assert "$p$ (Holm) &" in lines[2]                            # normal approximation: not "exact"
    assert "exact" not in lines[2]
    rows = [ln for ln in lines if " $-$ " in ln and ln.endswith("\\\\")]
    assert len(rows) == 22
    persp = next(ln for ln in rows if ln.startswith("Adaptive $-$ Personalized & sparse"))
    assert r"$1.789\times10^{-4}$" in persp                      # RESULT.md: p sau Holm 1.789e-04
    floor = next(ln for ln in rows if ln.startswith("Baseline $-$ ItemPop & all"))
    assert " 0.0169 " in floor
    h2 = next(ln for ln in rows if ln.startswith("Personalized $-$ Baseline & all"))
    assert r"$2.608\times10^{-169}$" in h2                         # family of one: unadjusted p


def test_floor_table_labels_the_as_cited_variant_short(committed):
    body = dict((n, b) for n, b, _ in v2_assets.v2_tables(committed))["tab_rev_floor.tex"]
    assert "descriptive" not in body and body.count("Adaptive (as cited) &") == 2
