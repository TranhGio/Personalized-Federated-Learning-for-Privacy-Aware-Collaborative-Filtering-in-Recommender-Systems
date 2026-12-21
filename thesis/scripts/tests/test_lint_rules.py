"""Tests of the lint rules of ``thesis/scripts/lint_tex.py`` added for the revised-protocol revision.

Run from the repository root::

    python3 -m pytest thesis/scripts/tests -q -p no:cacheprovider

Every test writes a few small ``.tex`` files under ``tmp_path``; the rules are path-suffix based
(``appendices/E_superseded_runs.tex``, ``chapters/...``), so the temporary tree mirrors ``thesis/``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest

import lint_tex

SUPERSEDED: Dict[str, List[str]] = {"macros": ["NdcgBaseline", "RunBaselineId"],
                                    "tables": ["tab_main.tex", "tab_runs_superseded.tex"],
                                    "figures": ["fig_group_bars.pdf"]}

NOTES_HEADER = ("# notes\n\n| id | form | file | Vietnamese original | English rendering |\n"
                "|---|---|---|---|---|\n")


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _notes(root: Path, rows: List[str]) -> Path:
    return _write(root, "notes/registered_sentences.md", NOTES_HEADER + "\n".join(rows) + "\n")


# ----------------------------------------------------------------------------------------
# superseded numbers (Review Focus 3, 4)
# ----------------------------------------------------------------------------------------
def test_superseded_macro_outside_appendix_fails(tmp_path):
    ch = _write(tmp_path, "chapters/05_results.tex", "Baseline reached \\NdcgBaseline{} at its best round.\n")
    errors: List[str] = []
    lint_tex.check_superseded([ch], SUPERSEDED, errors)
    assert len(errors) == 1 and "NdcgBaseline" in errors[0] and "05_results.tex:1" in errors[0]
    # non-strict mode: the use is collected, not an error
    errors, uses = [], []
    lint_tex.check_superseded([ch], SUPERSEDED, errors, uses)
    assert errors == [] and len(uses) == 1


def test_superseded_tables_and_figures_outside_appendix_fail(tmp_path):
    ch = _write(tmp_path, "chapters/04_experimental_setup.tex",
                "\\fittable{\\input{tables/tab_runs_superseded}}\n"
                "\\includegraphics[width=\\linewidth]{figures/fig_group_bars.pdf}\n"
                "\\fittable{\\input{tables/tab_runs}}\n")
    errors: List[str] = []
    lint_tex.check_superseded([ch], SUPERSEDED, errors)
    assert len(errors) == 2
    assert any("tab_runs_superseded" in e for e in errors) and any("fig_group_bars" in e for e in errors)


def test_superseded_macro_inside_appendix_passes(tmp_path):
    app = _write(tmp_path, "appendices/E_superseded_runs.tex",
                 "Old: \\NdcgBaseline{} (\\RunBaselineId).\n\\input{tables/tab_main}\n"
                 "\\includegraphics{figures/fig_group_bars.pdf}\n")
    ch = _write(tmp_path, "chapters/05_results.tex",
                "% \\NdcgBaseline in a comment is not a use\n\\NdcgBaselineSparse{} is another macro.\n")
    errors: List[str] = []
    lint_tex.check_superseded([app, ch], SUPERSEDED, errors)
    assert errors == []


def test_reference_to_appendix_e_needs_guard(tmp_path):
    bad = _write(tmp_path, "chapters/06_discussion.tex", "See Appendix~\\ref{app:superseded-defect}.\n")
    good = _write(tmp_path, "chapters/03_methodology.tex",
                  "The defect\\supersededref{ (Appendix~\\ref{app:superseded}, Table~\\ref{tab:collapse})} "
                  "is declared.\n")
    errors: List[str] = []
    lint_tex.check_superseded([bad, good], SUPERSEDED, errors, [])     # unguarded refs are errors in any mode
    assert len(errors) == 1 and "06_discussion.tex" in errors[0] and "supersededref" in errors[0]


def test_guarded_text_is_removed_when_the_appendix_is_off():
    text = "A\\supersededref{ (Appendix~\\ref{app:superseded}, {nested})} B"
    assert lint_tex.strip_guarded(text) == "A B"


def test_no_superseded_switch_skips_appendix_e(tmp_path, monkeypatch):
    main = _write(tmp_path, "main.tex", "\\ifsupersededappendix \\input{appendices/E_superseded_runs} \\fi\n"
                                        "\\input{appendices/F_registered_tables}\n")
    _write(tmp_path, "appendices/E_superseded_runs.tex", "E\n")
    _write(tmp_path, "appendices/F_registered_tables.tex", "F\n")
    monkeypatch.delenv("THESIS_NO_SUPERSEDED", raising=False)
    assert [p.name for p in lint_tex.collect_files(main)] == ["main.tex", "E_superseded_runs.tex",
                                                               "F_registered_tables.tex"]
    monkeypatch.setenv("THESIS_NO_SUPERSEDED", "1")
    assert [p.name for p in lint_tex.collect_files(main)] == ["main.tex", "F_registered_tables.tex"]


# ----------------------------------------------------------------------------------------
# registered sentences (Review Focus 5)
# ----------------------------------------------------------------------------------------
ROWS = ["| H1-overall | full | chapters/05_results.tex | vi | en |",
        "| H1-short | short | chapters/01_introduction.tex, chapters/06_discussion.tex | vi | en |"]


def test_registered_sentence_tags(tmp_path):
    notes = _notes(tmp_path, ROWS)
    ok5 = _write(tmp_path, "chapters/05_results.tex", "% reg:H1-overall\nH1 as a whole is refuted.\n")
    ok1 = _write(tmp_path, "chapters/01_introduction.tex", "  % reg:H1-short\nShort form.\n")
    errors: List[str] = []
    warnings: List[str] = []
    lint_tex.check_registered_tags([ok5, ok1], notes, errors, warnings)
    assert errors == [] and warnings == []
    # a full id twice
    dup = _write(tmp_path, "chapters/05_results.tex", "% reg:H1-overall\nOne.\n% reg:H1-overall\nTwo.\n")
    errors = []
    lint_tex.check_registered_tags([dup, ok1], notes, errors, [])
    assert len(errors) == 1 and "twice" in errors[0]
    # an id without a row
    unknown = _write(tmp_path, "chapters/05_results.tex", "% reg:H1-overall\nOne.\n% reg:H9\nX.\n")
    errors = []
    lint_tex.check_registered_tags([unknown, ok1], notes, errors, [])
    assert len(errors) == 1 and "H9" in errors[0]
    # a short id in a file not listed for it
    ok5 = _write(tmp_path, "chapters/05_results.tex", "% reg:H1-overall\nH1 as a whole is refuted.\n")
    stray = _write(tmp_path, "chapters/07_conclusion.tex", "% reg:H1-short\nShort form.\n")
    errors = []
    lint_tex.check_registered_tags([ok5, ok1, stray], notes, errors, [])
    assert len(errors) == 1 and "07_conclusion.tex" in errors[0]
    # a full id in a file not listed for it
    wrong = _write(tmp_path, "chapters/06_discussion.tex", "% reg:H1-overall\nH1 as a whole is refuted.\n")
    errors = []
    lint_tex.check_registered_tags([wrong, ok1], notes, errors, [])
    assert any("06_discussion.tex" in e for e in errors)


def test_listed_id_missing_is_warning_unless_strict(tmp_path):
    notes = _notes(tmp_path, ROWS)
    ch = _write(tmp_path, "chapters/05_results.tex", "% reg:H1-overall\nH1 as a whole is refuted.\n")
    errors: List[str] = []
    warnings: List[str] = []
    lint_tex.check_registered_tags([ch], notes, errors, warnings)
    assert errors == [] and len(warnings) == 1 and "H1-short" in warnings[0]
    errors, warnings = [], []
    lint_tex.check_registered_tags([ch], notes, errors, warnings, strict=True)
    assert len(errors) == 1 and "H1-short" in errors[0] and warnings == []


def test_malformed_notes_rows_are_errors(tmp_path):
    notes = _notes(tmp_path, ["| A | full | chapters/05_results.tex, chapters/06_discussion.tex | vi | en |",
                              "| B | long | chapters/05_results.tex | vi | en |",
                              "| B | short | chapters/05_results.tex | vi | en |"])
    errors: List[str] = []
    lint_tex.check_registered_tags([], notes, errors, [])
    assert any("A" in e and "one file" in e for e in errors)
    assert any("form" in e for e in errors) and any("twice" in e for e in errors)


def test_committed_notes_file_parses():
    rows = lint_tex.read_registered_rows(lint_tex.NOTES)
    assert len(rows) >= 20 and all(r["form"] in ("full", "short") for r in rows)


# ----------------------------------------------------------------------------------------
# banned terms
# ----------------------------------------------------------------------------------------
def test_banned_terms(tmp_path):
    bad = _write(tmp_path, "chapters/04_experimental_setup.tex",
                 "It took seconds on a CPU.\nThe W\\&B dashboard.\nA lean runner.\nThe launch wrapper.\n"
                 "The workstation.\n")
    fine = _write(tmp_path, "appendices/A_posttune.tex",
                  "Clean negatives; a lean model.\n% on the workstation (a comment)\n")
    table = _write(tmp_path, "tables/tab_x.tex", "CPU\n")
    errors: List[str] = []
    lint_tex.check_banned_terms([bad, fine, table], errors)
    assert len(errors) == 5 and all("04_experimental_setup.tex" in e for e in errors)


def test_known_prefixes_include_the_revised_protocol():
    assert "Rev" in lint_tex.KNOWN_PREFIXES and "Coll" in lint_tex.KNOWN_PREFIXES
