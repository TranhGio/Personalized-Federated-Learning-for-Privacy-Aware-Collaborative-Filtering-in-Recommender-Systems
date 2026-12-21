#!/usr/bin/env python3
"""Structural checks of the thesis sources that need no TeX installation.

Checks, over every ``.tex`` reachable from ``main.tex`` through ``\\input``:

* braces balance per file (ignoring comments and ``\\{`` / ``\\}``);
* every ``\\begin{env}`` has a matching ``\\end{env}`` in order;
* every ``\\ref``/``\\eqref``/``\\pageref`` target has a ``\\label``;
* every ``\\cite`` key exists in ``references.bib``;
* every ``\\input{...}`` and ``\\includegraphics{...}`` file exists;
* every macro ``\\Name`` used in the prose and defined nowhere in the preamble is
  defined in ``tables/numbers.tex`` (catches a renamed macro before the TeX run);
* a summary of ``\\pending`` and ``\\decision`` placeholders per file;
* superseded numbers (``tables/superseded.json``: macros, tables, figures of the runs whose item
  table collapsed, and the centralised reference) appear only in ``appendices/E_superseded_runs.tex``,
  and a reference to Appendix E from another file sits inside ``\\supersededref{}``;
* registered sentences: every ``% reg:<id>`` tag has a row in ``notes/registered_sentences.md``,
  sits in a file listed for it, and a ``full`` sentence is tagged at most once;
* no infrastructure term (workstation, CPU, lean runner, wrapper, W&B) in a chapter, an appendix
  or the front matter.

Environment switches:

* ``THESIS_NO_SUPERSEDED=1``  lint the build without Appendix E (``\\NoSupersededAppendix``): the
  appendix is skipped and the text inside ``\\supersededref{}`` is ignored;
* ``THESIS_SUPERSEDED_STRICT``  a superseded use outside Appendix E is an error (the default since
  the chapters were rewritten); set it to ``0`` to list and count such uses only;
* ``THESIS_REG_STRICT``  a registered sentence that is tagged nowhere is an error (the default); set
  it to ``0`` to get a warning instead.

Exit status 1 if any check fails. Run from the repository root or from ``thesis/``.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
THESIS = HERE.parent
MAIN = THESIS / "main.tex"
NOTES = THESIS / "notes" / "registered_sentences.md"
SUPERSEDED_JSON = THESIS / "tables" / "superseded.json"
APPENDIX_E = "appendices/E_superseded_runs.tex"
GUARD = "\\supersededref{"
# Terms of the infrastructure that thesis text must not use (final-runs README 7.8; plan, Global
# Constraints). Matched case-insensitively on whole words, comments excluded.
BANNED_TERMS: Tuple[Tuple[str, str], ...] = (
    ("workstation", r"\bworkstations?\b"), ("CPU", r"\bCPUs?\b"), ("lean runner", r"\blean runners?\b"),
    ("wrapper", r"\bwrappers?\b"), ("W\\&B", r"W\\?&B"),
)
BANNED_DIRS = ("chapters", "appendices", "frontmatter")

# Macros that LaTeX, the packages or fptmse.sty define; anything else that looks like a
# custom macro (capitalised, letters only) must come from tables/numbers.tex.
KNOWN_PREFIXES = ("Ds", "Run", "Ndcg", "Hr", "Pt", "Head", "Params", "Stale", "Cold", "Cache",
                  "PeakToTail", "Gain", "Delta", "Published", "Official", "Central", "Dim", "Mlp",
                  "N", "Participation", "Seed", "Clients", "Expected", "Gap", "Prototype",
                  "Contrastive", "Alpha", "Fedsc", "Gpfedrec", "AfterBest", "BeforeBest", "Bytes", "Soft",
                  "Proximal", "TrainLoss", "Rev", "Coll")


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i:i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def _is_appendix_e(path: Path) -> bool:
    return path.as_posix().endswith(APPENDIX_E)


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(THESIS).as_posix()
    except ValueError:
        return "/".join(path.parts[-2:])


def collect_files(main: Path) -> List[Path]:
    """Every ``.tex`` reachable from ``main`` through ``\\input`` (Appendix E skipped when
    ``THESIS_NO_SUPERSEDED=1``)."""
    seen: List[Path] = []
    base = main.parent
    skip_e = os.environ.get("THESIS_NO_SUPERSEDED") == "1"

    def walk(path: Path) -> None:
        if path in seen:
            return
        seen.append(path)
        text = strip_comments(path.read_text(encoding="utf-8"))
        for m in re.finditer(r"\\input\{([^}]+)\}", text):
            target = base / m.group(1)
            if target.suffix != ".tex":
                target = target.with_suffix(".tex")
            if skip_e and _is_appendix_e(target):
                continue
            if target.exists():
                walk(target)

    walk(main)
    return seen


def guarded_spans(text: str) -> List[Tuple[int, int]]:
    """Character spans of every ``\\supersededref{...}`` (brace-matched, including the command)."""
    spans = []
    start = text.find(GUARD)
    while start >= 0:
        depth, i = 0, start + len(GUARD) - 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        spans.append((start, i + 1))
        start = text.find(GUARD, i + 1)
    return spans


def strip_guarded(text: str) -> str:
    """The text without its ``\\supersededref{...}`` parts (what LaTeX keeps when Appendix E is off)."""
    out, last = [], 0
    for a, b in guarded_spans(text):
        out.append(text[last:a])
        last = b
    out.append(text[last:])
    return "".join(out)


def check_superseded(files: List[Path], superseded: Dict[str, List[str]], errors: List[str],
                     uses: Optional[List[str]] = None) -> None:
    """Superseded macros, tables and figures outside Appendix E; unguarded references to Appendix E.

    Parameters
    ----------
    files : List[Path]
        The ``.tex`` sources.
    superseded : Dict[str, List[str]]
        ``tables/superseded.json``: ``macros``, ``tables`` (file names) and ``figures``.
    errors : List[str]
        Receives an unguarded reference to Appendix E (always), and every superseded use when
        ``uses`` is None.
    uses : List[str], optional
        Receives the superseded uses instead of ``errors`` (non-strict mode).
    """
    macros = set(superseded.get("macros", []))
    tables = {Path(t).stem for t in superseded.get("tables", [])}
    figures = {Path(f).stem for f in superseded.get("figures", [])}
    sink = errors if uses is None else uses
    e_labels: Set[str] = set()
    for path in files:
        if _is_appendix_e(path):
            e_labels |= set(re.findall(r"\\label\{([^}]+)\}", strip_comments(path.read_text(encoding="utf-8"))))
    for path in files:
        if _is_appendix_e(path):
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        rel = _rel(path)
        lines = text.splitlines()
        for ln, line in enumerate(lines, 1):
            if path.name != "numbers.tex":
                for m in re.finditer(r"\\([A-Za-z]+)", line):
                    if m.group(1) in macros:
                        sink.append(f"{rel}:{ln}: superseded macro \\{m.group(1)}")
            for m in re.finditer(r"\\input\{tables/([^}]+)\}", line):
                if Path(m.group(1)).stem in tables:
                    sink.append(f"{rel}:{ln}: superseded table {Path(m.group(1)).stem}.tex")
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", line):
                if Path(m.group(1)).stem in figures:
                    sink.append(f"{rel}:{ln}: superseded figure {Path(m.group(1)).name}")
        spans = guarded_spans(text)
        for m in re.finditer(r"\\(?:ref|autoref|pageref|nameref|cref|Cref)\{([^}]+)\}", text):
            label = m.group(1)
            if not (label.startswith("app:superseded") or label in e_labels):
                continue
            if not any(a <= m.start() < b for a, b in spans):
                ln = text.count("\n", 0, m.start()) + 1
                errors.append(f"{rel}:{ln}: \\ref{{{label}}} points into Appendix E outside \\supersededref{{}}")


def read_registered_rows(notes: Path, errors: Optional[List[str]] = None) -> List[Dict[str, object]]:
    """Rows ``id | form | file | Vietnamese original | English rendering`` of the notes table.

    ``file`` may list several files separated by commas (a ``short`` row). Malformed rows, a
    duplicate id, a form other than ``full`` / ``short`` and a ``full`` row with other than one
    file are reported in ``errors``.
    """
    errors = [] if errors is None else errors
    rows: List[Dict[str, object]] = []
    seen: Set[str] = set()
    for ln, line in enumerate(notes.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s.startswith("|") or s.startswith("|---") or s.replace(" ", "").startswith("|id|form|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) != 5:
            errors.append(f"{notes.name}:{ln}: a row must have 5 cells, found {len(cells)}")
            continue
        rid, form = cells[0].strip("`"), cells[1]
        files = [f.strip().strip("`") for f in cells[2].split(",") if f.strip()]
        if rid in seen:
            errors.append(f"{notes.name}:{ln}: id {rid} is listed twice")
            continue
        seen.add(rid)
        if form not in ("full", "short"):
            errors.append(f"{notes.name}:{ln}: id {rid}: form must be full or short, found {form!r}")
        if form == "full" and len(files) != 1:
            errors.append(f"{notes.name}:{ln}: full id {rid} must list one file, found {len(files)}")
        rows.append({"id": rid, "form": form, "files": files, "line": ln})
    return rows


def _listed(path: Path, files: List[str]) -> bool:
    posix = path.as_posix()
    return any(posix == f or posix.endswith("/" + f) for f in files)


def check_registered_tags(files: List[Path], notes: Path, errors: List[str],
                          warnings: Optional[List[str]] = None, strict: bool = False) -> int:
    """Check the ``% reg:<id>`` tags of the sources against ``notes/registered_sentences.md``.

    Always errors: a tag without a row, a tag in a file not listed for its id, a ``full`` id
    tagged more than once, a malformed notes row. A listed id that is tagged nowhere is a warning,
    or an error with ``strict`` (``THESIS_REG_STRICT=1``).

    Returns
    -------
    int
        Number of tags found.
    """
    warnings = [] if warnings is None else warnings
    rows = {str(r["id"]): r for r in read_registered_rows(notes, errors)}
    found: Dict[str, List[str]] = {}
    for path in files:
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = re.match(r"^\s*%\s*reg:\s*(\S+)\s*$", line)
            if not m:
                continue
            rid, where = m.group(1), f"{_rel(path)}:{ln}"
            if rid not in rows:
                errors.append(f"{where}: tag reg:{rid} has no row in {notes.name}")
                continue
            found.setdefault(rid, []).append(where)
            if not _listed(path, list(rows[rid]["files"])):
                listed = ", ".join(rows[rid]["files"])
                errors.append(f"{where}: reg:{rid} is not allowed in this file (listed: {listed})")
    for rid, row in rows.items():
        places = found.get(rid, [])
        if row["form"] == "full" and len(places) > 1:
            errors.append(f"full sentence reg:{rid} is tagged twice or more ({len(places)} times: {', '.join(places)})")
        if not places:
            msg = f"registered sentence {rid} ({row['form']}) is not tagged in any source yet"
            (errors if strict else warnings).append(msg)
    return sum(len(v) for v in found.values())


def check_banned_terms(files: List[Path], errors: List[str]) -> None:
    """Infrastructure terms in the text of a chapter, an appendix or the front matter (comments excluded)."""
    for path in files:
        if path.parent.name not in BANNED_DIRS:
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        for ln, line in enumerate(text.splitlines(), 1):
            for label, pattern in BANNED_TERMS:
                if re.search(pattern, line, flags=re.I):
                    errors.append(f"{_rel(path)}:{ln}: banned term '{label}' in thesis text")


def check_braces(path: Path, text: str, errors: List[str]) -> None:
    depth = 0
    for ln, line in enumerate(text.splitlines(), 1):
        i = 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line):
                i += 2
                continue
            if line[i] == "{":
                depth += 1
            elif line[i] == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{path.name}:{ln}: unmatched '}}'")
                    depth = 0
            i += 1
    if depth != 0:
        errors.append(f"{path.name}: braces unbalanced at end of file (depth {depth})")


def check_envs(path: Path, text: str, errors: List[str]) -> None:
    stack: List[Tuple[str, int]] = []
    for ln, line in enumerate(text.splitlines(), 1):
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, ln))
            else:
                if not stack or stack[-1][0] != env:
                    if stack:
                        expected = "begin{%s} at line %d" % (stack[-1][0], stack[-1][1])
                        stack.pop()
                    else:
                        expected = "anything"
                    errors.append("%s:%d: end{%s} does not match %s" % (path.name, ln, env, expected))
                else:
                    stack.pop()
    for env, ln in stack:
        errors.append(f"{path.name}:{ln}: \\begin{{{env}}} never closed")


def main() -> int:
    errors: List[str] = []
    no_e = os.environ.get("THESIS_NO_SUPERSEDED") == "1"
    files = collect_files(MAIN)
    texts: Dict[Path, str] = {p: strip_comments(p.read_text(encoding="utf-8")) for p in files}
    if no_e:
        texts = {p: strip_guarded(t) for p, t in texts.items()}

    labels: Set[str] = set()
    refs: List[Tuple[Path, str]] = []
    cites: List[Tuple[Path, str]] = []
    used_macros: Set[str] = set()
    placeholders: Dict[str, Tuple[int, int]] = {}

    for p, t in texts.items():
        check_braces(p, t, errors)
        check_envs(p, t, errors)
        labels.update(re.findall(r"\\label\{([^}]+)\}", t))
        refs += [(p, r) for group in re.findall(r"\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}", t)
                 for r in group.split(",")]
        cites += [(p, c.strip()) for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", t)
                  for c in group.split(",")]
        for m in re.finditer(r"\\input\{([^}]+)\}", t):
            target = THESIS / m.group(1)
            if target.suffix != ".tex":
                target = target.with_suffix(".tex")
            if not target.exists():
                errors.append(f"{p.name}: \\input target missing: {m.group(1)}")
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t):
            if not (THESIS / m.group(1)).exists():
                errors.append(f"{p.name}: figure missing: {m.group(1)}")
        if p.name not in ("numbers.tex", "fptmse.sty"):
            for m in re.finditer(r"\\([A-Z][A-Za-z]*)([0-9]?)", t):
                name, digit = m.group(1), m.group(2)
                if digit:
                    errors.append(f"{p.name}: macro \\{name}{digit}... contains a digit (invalid LaTeX name)")
                if name.startswith(KNOWN_PREFIXES):
                    used_macros.add(name)
        placeholders[p.name] = (len(re.findall(r"\\pending\{", t)), len(re.findall(r"\\decision\{", t)))

    for p, r in refs:
        if r not in labels:
            errors.append(f"{p.name}: \\ref to unknown label '{r}'")

    bib = (THESIS / "references.bib").read_text(encoding="utf-8")
    bibkeys = set(re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M))
    for p, c in cites:
        if c not in bibkeys:
            errors.append(f"{p.name}: \\cite to unknown bib key '{c}'")

    numbers = (THESIS / "tables" / "numbers.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers))
    sty = (THESIS / "fptmse.sty").read_text(encoding="utf-8")
    defined |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", sty))
    defined |= set(re.findall(r"\\newcommand\*?\{\\([A-Za-z]+)\}", strip_comments(MAIN.read_text(encoding="utf-8"))))
    latex_builtin = {"NeedsTeXFormat", "ProvidesPackage", "RequirePackage", "DeclareMathOperator",
                     "MakeUppercase", "Large", "LARGE", "Huge", "Stealth", "Delta",
                     "NoSupersededAppendix"}  # build switch, defined on the command line (main.tex)
    for name in sorted(used_macros):
        if name not in defined and name not in latex_builtin:
            errors.append(f"macro \\{name} used but not defined in tables/numbers.tex")

    # revised-protocol revision: superseded numbers, registered sentences, banned terms
    sup_uses: List[str] = []
    if SUPERSEDED_JSON.is_file():
        superseded = json.loads(SUPERSEDED_JSON.read_text(encoding="utf-8"))
        check_superseded(files, superseded, errors, sup_uses)
    else:
        errors.append("tables/superseded.json missing: run thesis/scripts/build_assets.py")
    sup_strict = os.environ.get("THESIS_SUPERSEDED_STRICT", "1") == "1"
    if sup_strict:
        errors.extend(sup_uses)
    reg_warnings: List[str] = []
    n_tags = 0
    if NOTES.is_file():
        n_tags = check_registered_tags(files, NOTES, errors, reg_warnings,
                                       strict=os.environ.get("THESIS_REG_STRICT", "1") == "1")
    else:
        errors.append(f"{NOTES} missing")
    check_banned_terms(files, errors)

    print(f"files checked: {len(files)}; labels: {len(labels)}; refs: {len(refs)}; cites: {len(cites)}; "
          f"number macros used: {len(used_macros)}" + ("; Appendix E skipped (THESIS_NO_SUPERSEDED=1)" if no_e else ""))
    print(f"superseded uses outside Appendix E: {len(sup_uses)}"
          + (" (errors: THESIS_SUPERSEDED_STRICT=1)" if sup_strict else " (listed only; THESIS_SUPERSEDED_STRICT=1 "
             "makes them errors)"))
    for use in sup_uses:
        print("  " + use)
    print(f"registered-sentence tags: {n_tags}; warnings: {len(reg_warnings)}")
    for w in reg_warnings:
        print("  WARNING: " + w)
    tot_p = sum(v[0] for v in placeholders.values())
    tot_d = sum(v[1] for v in placeholders.values())
    print(f"placeholders: {tot_p} \\pending, {tot_d} \\decision")
    for name, (np_, nd_) in placeholders.items():
        if np_ or nd_:
            print(f"  {name}: {np_} pending, {nd_} decision")
    if errors:
        print("\nERRORS:")
        for e in errors:
            print("  " + e)
        return 1
    print("\nOK: no structural errors found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
