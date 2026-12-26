# Thesis revision on the protocol v2 runs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. In this repository the tasks are dispatched through the `fl-thesis-orchestrator` tracks (CLAUDE.md): generator and lint tasks to `tooling-engineer`, chapter tasks to `thesis-writer`, each gated by `methodology-critic`; `numbers-auditor` on every macro at the end.

**Goal:** The LaTeX thesis in `thesis/` states its four-method comparison from the fifteen registered protocol v2 runs, declares the optimiser defect, and keeps the PFedRec-model studies unchanged with a protocol label.

**Architecture:** A new generator module `thesis/scripts/v2_assets.py` reads the committed analysis of the final runs and the tuning, refuses on any integrity failure, and returns macros, tables and one figure; `build_assets.py` wires them in. The chapters are then rewritten section by section against those macros. The superseded numbers live in one removable appendix, and the lint keeps them out of every other file.

**Tech Stack:** Python 3.9 (standard library, matplotlib as already used), pytest, XeLaTeX via `latexmk`, `thesis/scripts/lint_tex.py`.

**Spec:** `docs/superpowers/specs/2026-12-21-thesis-v2-comparison-design.md` (read it first; Section 7.1 is the per-section content, Section 7.2 the form of a verdict). Record of the results: `results/federated_v2/final_runs/RESULT.md` and `README.md` (sections 5–9, 7.8–7.10), `results/federated_v2/tuning_seed7/RESULT.md`.

## Global Constraints

- Branch `docs/thesis-v2-comparison`; commit after every task; **no push, no merge into `master`, no pull request**.
- Never edit `results/`, `IJCAI-23-PFedRec/`, `codex_feedbacks/`, or anything under `scripts/thesis/v2_*.py`.
- No result number is typed by hand: every one is a macro of `thesis/tables/numbers.tex` or a cell of a generated table. A literal that has no machine-readable source is a macro with the source document and section in its comment.
- Names in the thesis: **original protocol** (the cited PFedRec runs `cf72e0`, `ef41ab`) and **revised protocol** (protocol v2). "Adaptive" without qualifier is `adaptive_sum` (corrected fusion initialisation); `adaptive_module` is "Adaptive (as cited; descriptive)" and never a test of H1.
- Registered wording (final-runs README 7.8): verdict words are "supported", "refuted", "higher", "below ItemPop" / "above ItemPop", "no conclusion" for a single comparison; scope phrase "at the configuration selected on the validation item (seed 7) from the registered grid, on MovieLens 1M"; "sparse" is defined at first use in a sentence as "809 sparse users (18–28 training items; not cold-start users)".
- Thesis text uses none of: workstation, CPU, lean, wrapper, W&B.
- An old number of the runs `e81518`, `f18e64`, `869730` or of the centralised reference appears only in `thesis/appendices/E_superseded_runs.tex`, and never beside a new number without the two lists of differences and the sentence "The differences between the old and the new numbers cannot be attributed to any single one of these factors."
- Advisor's rulings: abstract order and one page including keywords; 7.1 answers each RQ with what was measured and its main limit; 5.1 points to Table 6.1 for the module differences; four contributions.
- Python 3.9 typing (`typing.Dict/List/Optional`), NumPy-style docstrings on public functions.
- Layout rules of `thesis/`: generated tables inside `\fittable{}`, short column headers, negatives and intervals inside `\mbox{}`.
- After every task the full check passes (called **CHECK** below):

```bash
python3 thesis/scripts/build_assets.py && python3 thesis/scripts/lint_tex.py
(cd thesis && latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null) && echo built
grep -c Overfull thesis/build/main.log        # 0
grep -c undefined thesis/build/main.log       # 0
pdftotext thesis/build/main.pdf - | grep -c PENDING   # 0
pdftotext -f 3 -l 3 thesis/build/main.pdf - | grep -c "Keywords"   # 1 (abstract still one page)
```

## Review Focus

1. A result file changes after the analysis was run → the generator must refuse, not print stale or mixed numbers (Task 1 test `test_refuses_changed_input`).
2. A verdict code outside the registered set, or a missing registered comparison row → the generator must refuse (Task 1 test `test_refuses_unknown_verdict`, `test_requires_binding_rows`).
3. A superseded macro or table used outside Appendix E → lint error (Task 3 test `test_superseded_macro_outside_appendix_fails`).
4. Appendix E switched off → the thesis still builds and lints, with no dangling reference (Task 3 step 6).
5. A registered sentence rendered twice with different wording, or a short form in a place that must carry the full form → lint error from the `% reg:` tags (Task 3 test `test_registered_sentence_tags`).

---

### Task 1: Generator module — loading, integrity, macros

**Files:**
- Create: `thesis/scripts/v2_assets.py`
- Create: `thesis/scripts/tests/__init__.py`, `thesis/scripts/tests/test_v2_assets.py`

**Interfaces:**
- Produces:
  - `class V2IntegrityError(RuntimeError)`
  - `@dataclass(frozen=True) class V2Data` with fields `main: List[Dict[str, str]]`, `comparisons: List[Dict[str, str]]`, `curves: List[Dict[str, str]]`, `analysis: Dict[str, Any]`, `plan: Dict[str, Any]`, `selected: Dict[str, Any]`, `tuning: List[Dict[str, str]]`, `phase0: Dict[str, Dict[str, Any]]` (keys `baseline_best`, `baseline_last`, `adaptive_best`, `adaptive_last`)
  - `load_v2(root: Path) -> V2Data` — reads `results/federated_v2/final_runs/analysis/{MAIN_TABLE,COMPARISONS,LEARNING_CURVES}.csv`, `ANALYSIS.json`, `../PLAN.json`, `results/federated_v2/tuning_seed7/runs/{SELECTED.json,TUNING_TABLE.csv}`, the four `results/federated/{baseline/20260725-093704-e81518,adaptive/20260613-152226-869730}/phase0/global_state_scale_{best,last}.json`; calls `check_integrity`
  - `check_integrity(root: Path, data: V2Data) -> None` — raises `V2IntegrityError` unless: every path of `analysis["inputs_sha256"]` hashes to its recorded value; `analysis["readme_rules_sha256"] == plan["readme_rules_sha256"]`; `analysis["items"]` has 15 entries, all `classification == "a"`; every `verdict` of `COMPARISONS.csv` is in `REGISTERED_VERDICTS = ("", "supported", "refuted", "inconclusive", "invalid", "pfedrec_higher", "pfedrec_lower", "above_itempop", "below_itempop")` (the codes of `scripts/thesis/v2_final.py`, module docstring and `VERDICT_WORDS`); the binding rows exist: family `H1` × {baseline, personalized, pfedrec} × {all, sparse}, `H2` all, `H2_group` × 3, `placement` × 2, `floor_all` × 5, `floor_sparse` × 5; `MAIN_TABLE.csv` has 144 rows
  - `comparison(data: V2Data, family: str, a: str, b: str, group: str) -> Dict[str, str]` — the one matching row, else `V2IntegrityError`
  - `main_value(data: V2Data, configuration: str, target: str, group: str, metric: str) -> Tuple[float, float]` — `(mean_over_seeds, sd_over_seeds)`
  - `v2_macros(data: V2Data) -> List[Tuple[str, str, str]]` — `(name, value, comment)`; every name starts with `Rev` or `Coll`
- Macro scheme (letters only; configuration names `Baseline`, `Personalized`, `Pfedrec`, `Adaptive`, `AdaptiveCited`, `Itempop`; group suffix empty / `Sparse` / `Medium` / `Dense`):
  - `\RevNdcg<C><G>`, `\RevSdNdcg<C><G>`, `\RevHr<C>`, `\RevSdHr<C>`, `\RevMrr<C>`, `\RevSdMrr<C>` (test item, 4 decimals); `\RevValidNdcg<C>` (same runs, validation item)
  - for every binding comparison and the four descriptive `adaptive_sum − adaptive_module` rows: `\RevD<A>Vs<B><G>` (signed, 4 decimals), `\RevCi<A>Vs<B><G>` (`\mbox{[lo, hi]}`, signed), `\RevP<A>Vs<B><G>` (the Holm-adjusted p in the direction of the verdict; two-sided for placement and floor; format as `RESULT.md` does), `\RevHrD<A>Vs<B><G>` (mean HR@10 difference) for the two Baseline–ItemPop rows
  - `\RevSeeds` (`42, 43, 44`), `\RevTuningSeed`, `\RevNSparse`/`Medium`/`Dense` (809 / 2,322 / 2,909 from `n_users`), `\RevTuningPoints` (150), `\RevGridPointsRegistered` (120), `\RevSel<C>K`, `\RevSel<C>Lr`, `\RevSel<C>Agg` (`row-wise` / `mean`) or `\RevSelPfedrecLrEta`, `\RevTuneValidNdcg<C>` and `\RevTuneItempopValid` (from `SELECTED.json`), `\RevPredictionsHeld`, `\RevPredictionsTotal` (from `analysis["predictions"]`), `\RevBaselineLossFirst`, `\RevBaselineLossLastMin`, `\RevBaselineLossLastMax` (round 1 mean and round 100 min / max over seeds from `LEARNING_CURVES.csv`), `\RevPenaltyUsers` (177) and `\RevPenaltyUsersOriginal` (86) as documented literals (source in the comment: campaign design Section 6)
  - `\CollRatio<Baseline|Adaptive><Best|Last>`, `\CollMeanAbs…` (same four), `\CollInitScale`, `\CollBaselineUserBest` and `\CollBaselineUserInit` from the Phase 0 files (tensor `item_embeddings.weight`: `mean_abs`, `ratio_to_xavier`)

- [ ] **Step 1: Write the failing tests** in `thesis/scripts/tests/test_v2_assets.py` (run from the repository root; the real committed files are the fixture for the positive cases, a tiny synthetic tree under `tmp_path` built by a helper `make_tree(tmp_path, **overrides)` for the negative ones):

```python
ROOT = Path(__file__).resolve().parents[3]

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
```

- [ ] **Step 2:** Run `python3 -m pytest thesis/scripts/tests/test_v2_assets.py -q -p no:cacheprovider`. Expected: collection error or FAIL (module missing).
- [ ] **Step 3:** Implement the interfaces above in `thesis/scripts/v2_assets.py` (self-contained: no import from `build_assets.py`; its own `f4`, `signed`, `ci` and `pfmt`, with the same output format as those of `build_assets.py`: a negative number is `\mbox{-0.0211}`, a positive one `+0.0752`, an interval `\mbox{[-0.0281, -0.0142]}`).
- [ ] **Step 4:** Run the tests. Expected: all pass.
- [ ] **Step 5:** Commit `feat(thesis): generator module for the protocol v2 results (loading, integrity checks, macros)`.

### Task 2: Generated tables and the figure

**Files:**
- Modify: `thesis/scripts/v2_assets.py`, `thesis/scripts/build_assets.py` (imports and `main()` only), `thesis/scripts/tests/test_v2_assets.py`
- Generated (committed): the `thesis/tables/tab_rev_*.tex`, `tab_collapse.tex`, `thesis/figures/fig_rev_curves.pdf`, `thesis/tables/numbers.tex`, `thesis/tables/superseded.json`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `v2_tables(data: V2Data) -> List[Tuple[str, str, str]]` — `(file name, body, header comment)` for:
    `tab_rev_main.tex` (six rows: five configurations and ItemPop; NDCG@10 all / sparse / medium / dense as mean ± SD, HR@10, MRR), `tab_rev_comparisons.tex` (H1 six rows and the overall line, H2, the two placement rows: difference, binding interval, Holm p, r, signs by seed, verdict), `tab_rev_floor.tex` (five configurations × all / sparse), `tab_rev_selected.tex` (selected point, validation NDCG@10 ± SE, edge and axis flags per configuration), `tab_rev_protocols.tex` (the five protocol and seven training differences, two columns original / revised; item 6 of training reads "Baseline: uniform → by number of positives; Personalized, Adaptive: proportional to positives in both; PFedRec: uniform in both"), `tab_rev_asymmetries.tex` (what the revised protocol equalises and what still differs between the four methods), `tab_rev_runs.tex` (fifteen runs: configuration, seed, run id, classification), `tab_collapse.tex` (the four Phase 0 rows), and for Appendix F `tab_rev_per_seed.tex`, `tab_rev_validation.tex`, `tab_rev_bootstrap.tex`, `tab_rev_groups.tex` (medium / dense comparisons), `tab_rev_variants.tex`, `tab_rev_t_seeds.tex`, `tab_rev_predictions.tex` (F1–F10: prediction, observed, outcome), `tab_rev_tuning_grid.tex` (150 rows, `longtable`)
  - `v2_figure(data: V2Data, path: Path, metadata: Dict[str, None]) -> None` — per configuration, the mean over seeds of the in-loop validation NDCG@10 by round and the ItemPop score of the same sampled clients
  - `superseded(numbers: List[Tuple[str, str, str]]) -> Dict[str, List[str]]` — `{"macros": [...], "tables": [...], "figures": [...]}`: every macro of `numbers.tex` whose comment contains `e81518`, `f18e64`, `869730` or `centralized`, plus `SUPERSEDED_TABLES = ("tab_main.tex", "tab_main_groups.tex", "tab_last_round.tex", "tab_hyperparams.tex", "tab_asymmetries.tex")` and `SUPERSEDED_FIGURES = ("fig_training_curves.pdf", "fig_group_bars.pdf")`; `build_assets.main()` writes it to `thesis/tables/superseded.json`
- `build_assets.main()`: `data = v2_assets.load_v2(ROOT)`; add every macro through `num.add`; write every table through `write_table`; draw the figure with `PDF_META`. `tab_runs.tex` keeps only the PFedRec runs; a second generated table `tab_runs_superseded.tex` (listed in `SUPERSEDED_TABLES`) holds the three BPR runs.

- [ ] **Step 1:** Add tests: `test_tables_have_registered_rows` (the H1 block of `tab_rev_comparisons.tex` has six data rows and the line "2 supported, 4 refuted"; `tab_rev_main.tex` contains `0.3713`; `tab_rev_tuning_grid.tex` has 150 data rows; every body contains `\fittable{` or `longtable`), `test_no_banned_terms_in_tables` (no `CPU`, `lean`, `wrapper`, `W\&B`, `workstation` in any body), `test_superseded_lists_old_bpr_macros` (given `[("NdcgBaseline", "0.1882", "e81518 final_metrics.best"), ("NdcgPfedrec", "0.3447", "cf72e0 …")]` returns only `NdcgBaseline`), `test_generation_is_deterministic` (two calls return equal lists).
- [ ] **Step 2:** Run them; expected FAIL.
- [ ] **Step 3:** Implement; wire into `build_assets.main()`.
- [ ] **Step 4:** Run the tests, then `python3 thesis/scripts/build_assets.py` twice and `git status --short thesis/tables thesis/figures` after the second run. Expected: tests pass; the second run changes no file.
- [ ] **Step 5:** Commit `feat(thesis): generated tables and learning-curve figure of the protocol v2 comparison`.

### Task 3: Lint rules, the removable appendix switch, appendix skeletons

**Files:**
- Modify: `thesis/scripts/lint_tex.py`, `thesis/main.tex`
- Create: `thesis/appendices/E_superseded_runs.tex`, `thesis/appendices/F_registered_tables.tex`, `thesis/notes/registered_sentences.md`, `thesis/scripts/tests/test_lint_rules.py`

**Interfaces:**
- `main.tex`: `\newif\ifsupersededappendix \supersededappendixtrue`, `\ifdefined\NoSupersededAppendix \supersededappendixfalse \fi`, `\newcommand{\supersededref}[1]{\ifsupersededappendix #1\fi}`; `\ifsupersededappendix \input{appendices/E_superseded_runs} \fi`; `\input{appendices/F_registered_tables}`. A reference to Appendix E from any other file is written only inside `\supersededref{…}`.
- `lint_tex.py`: `KNOWN_PREFIXES` gains `"Rev"`, `"Coll"`; new functions
  - `check_superseded(files: List[Path], superseded: Dict[str, List[str]], errors: List[str]) -> None` — a superseded macro, `\input{tables/<superseded table>}` or `\includegraphics` of a superseded figure outside `appendices/E_superseded_runs.tex` is an error; so is `\ref{app:superseded…}` outside `\supersededref{}`
  - `check_registered_tags(files: List[Path], notes: Path, errors: List[str]) -> None` — `thesis/notes/registered_sentences.md` is a table `id | form (full/short) | file | Vietnamese original | English rendering`; in the sources a rendered sentence is preceded by a comment line `% reg:<id>`; every `full` id occurs exactly once and in the listed file, every `short` id only in the listed file, no `% reg:` tag without a row
  - `check_banned_terms(files, errors)` — `workstation`, `CPU`, `lean runner`, `wrapper`, `W\&B` in a chapter, appendix or front-matter file
  - environment variable `THESIS_NO_SUPERSEDED=1` makes `collect_files` skip Appendix E (lint of the switched-off variant)
- Appendix E skeleton: section labels `app:superseded`, `app:superseded-defect`, `app:superseded-numbers`, `app:superseded-differences`; inputs `tab_collapse`, `tab_main`, `tab_main_groups`, `tab_runs_superseded`, `tab_rev_protocols`. Appendix F skeleton: label `app:registered`; inputs of the eight Appendix F tables with one-line captions.

- [ ] **Step 1:** Tests in `test_lint_rules.py` on small strings / temporary files: `test_superseded_macro_outside_appendix_fails`, `test_superseded_macro_inside_appendix_passes`, `test_reference_to_appendix_e_needs_guard`, `test_registered_sentence_tags` (duplicate full id → error; unknown id → error; short id in a file not listed → error), `test_banned_terms`.
- [ ] **Step 2:** Run; expected FAIL.
- [ ] **Step 3:** Implement the three checks and call them from `main()`.
- [ ] **Step 4:** Edit `main.tex`; create the two appendix files and `registered_sentences.md` with its header row and the rows of the sentences of `RESULT.md` sections 5–9 that the thesis will use (ids `H1-<x>-<g>`, `H1-overall`, `H1-sparse-floor`, `H2`, `H2-consequence`, `PLACE-<x>`, `FLOOR-<c>-<g>`, `FLAG-<c>`, `SCOPE`, `VARIANT`, `OLDNEW`; Vietnamese original copied from `RESULT.md`, English rendering filled now, `file` = `chapters/05_results.tex` for full forms).
- [ ] **Step 5:** Run the tests and the lint. At this point the lint reports the superseded macros still used in the chapters: record the count in the commit message; it must reach zero by Task 9.
- [ ] **Step 6:** Build both variants: CHECK without the superseded rule failing the build, and `(cd thesis && latexmk -xelatex -interaction=nonstopmode -halt-on-error -jobname=main_noE -usepretex='\def\NoSupersededAppendix{}' main.tex)`; expected: both build; `grep -c undefined thesis/build/main_noE.log` is 0.
- [ ] **Step 7:** Commit `feat(thesis): lint rules for superseded numbers and registered sentences; removable Appendix E; Appendix F skeleton`.

### Tasks 4–9: the chapters

Each chapter task has the same steps: (1) read the spec row(s), the listed record sections and the current text; (2) rewrite; a registered sentence is preceded by `% reg:<id>` and its row in `registered_sentences.md` is completed; (3) CHECK; (4) the task's own greps; (5) `methodology-critic` on `git diff` of the task (angles: registered wording and scope, over-statement, old beside new, advisor rulings), fix, re-run CHECK; (6) commit `docs(thesis): …`.

### Task 4: Chapter 4 (experimental setup)

**Files:** `thesis/chapters/04_experimental_setup.tex`
**Content (spec row "4.2–4.7"):** 4.2 describes both protocols and inputs `tab_rev_protocols`; a new subsection on the selection of hyper-parameters (grid of 24 points per configuration on three axes, equal budget for five configurations, validation item, seed `\RevTuningSeed`, selection rule, the edge rule and that it fired once, `tab_rev_selected` with the flags); 4.3 replaces the shared untuned BPR configuration by the revised-protocol configurations and says that one implementation of the protocol was run twice independently and gave identical per-user scores; 4.4 keeps the PFedRec content, loses the peak-to-tail text on the three BPR runs, and adds the two safeguards the campaign introduced (popularity reference on the same lists; check of the scale of the shared item table); 4.5 adds the registered procedure (seed-averaged per-user NDCG@10; one-sided Wilcoxon with Holm inside a family; interval with the between-seed term; same sign in the three seeds; a comparison is decided only if the three agree); 4.6 adds the two registrations and the two recorded deviations; 4.7 states compute in hours.
**Greps (expected 0):** `grep -c "no hyper-parameter search\|matched BPR" thesis/chapters/04_experimental_setup.tex`.

### Task 5: Chapter 3 (methods and threat model)

**Files:** `thesis/chapters/03_methodology.tex`
**Precondition:** the head initialisation of the released PFedRec code (gitlink `IJCAI-23-PFedRec` at commit `abc2380`, not checked out here). Read the upstream file at that commit if it can be fetched; write what it does and how the revised-protocol runs differ (own draw per user), or "not compared with the released code" if it cannot be read.
**Content (spec row "3.3, 3.6"):** BPR loss without L2 in the revised protocol and why (the defect, with `\supersededref{}` to Appendix E and a forward reference to 6.6); equal initial user vectors for the three BPR methods; client weighting per method; row-wise aggregation of the item table as a tuned option; Adaptive: the two fusion initialisations and which is primary, fixed rule-based α, contrastive term zero; PFedRec without the final calibration epoch in the revised protocol (the calibrated run remains the model of the PFedRec-model studies). 3.6: without weight decay only the rows used in training change in the BPR methods as well; Adaptive still uploads its user vector.
**Greps (expected 0):** `grep -c "weight decay of \$10" thesis/chapters/03_methodology.tex` outside a sentence that says "original".

### Task 6: Chapter 5 (results)

**Files:** `thesis/chapters/05_results.tex`
**Content (spec rows 5.1, 5.2, 5.3/5.4/5.7, 5.5, 5.6):** 5.1 with `tab_rev_main`, `tab_rev_comparisons`, `tab_rev_floor`, `fig_rev_curves`, every verdict in full registered form (spec 7.2) with its `% reg:` tag: H1 six comparisons and the overall verdict, the sparse-floor sentence, H2 with its consequence sentence and the three groups, the two placement sentences with their proviso, the floor sentences, the flag sentence of each configuration, the scope sentence, the as-cited variant sentence; after the Baseline floor sentence the three facts of its margin (upper end of the interval, HR@10 difference `\RevHrDBaselineVsItempop`, the rising training loss, "not analysed"). 5.2 becomes "Selection of the configurations" (tuning summary, `tab_rev_selected`, the four refuted tuning predictions). 5.3, 5.4, 5.7: one opening sentence naming the original protocol; no number changes. 5.5 rewritten around the H1 verdict, the two variants and the prediction on sparse users that was indistinguishable. 5.6: counts regenerated if the revised-protocol dimensions differ; the weight-decay sentence as in 3.6.
**Greps (expected 0 in this file):** `still refuted`, `confirms`, `one seed` in 5.1 / 5.5, `best round` in 5.1 / 5.2 / 5.5.

### Task 7: Chapter 6 (discussion)

**Files:** `thesis/chapters/06_discussion.tex`
**Content (spec rows 6.1, 6.2, 6.4, 6.5, 6.6):** short forms in 6.1 (tags `% reg:<id>-short`); the two explanations of Adaptive's result as hypotheses "not tested on the revised-protocol runs"; 6.4 with `tab_rev_asymmetries` as Table 6.1; 6.6 gains one paragraph each on the defect (with `tab_collapse` evidence by macro, standing without Appendix E), the two protocols, the grid-edge flags, the selection of the grid region, Baseline at popularity level, three seeds, the two deviations of the campaign. Keep the `\enlargethispage` only if the chapter still needs it (check the last page of the chapter).

### Task 8: Chapter 1, abstract, Chapter 7

**Files:** `thesis/chapters/01_introduction.tex`, `thesis/frontmatter/abstract.tex`, `thesis/chapters/07_conclusion.tex`
**Content (spec rows Abstract, 1.2–1.6, 7.1, 7.2):** as the spec; H2 reads "at hyper-parameters selected per configuration on the validation item"; the standing paragraph of the hypotheses says H1 and H2 were registered before the final runs; C1 and C2 in short form; the abstract keeps the advisor's order and one page.
**Greps (expected 0):** `matched BPR hyper-parameters`, `+\\GainPersonalizedVsBaselinePct` in these three files.

### Task 9: Appendices B, C, E, F and the lint at zero

**Files:** `thesis/appendices/B_configurations.tex`, `C_reproducibility.tex`, `E_superseded_runs.tex`, `F_registered_tables.tex`, any chapter the lint still flags
**Content:** B: selected points and flags, the α rule with `\RevPenaltyUsers`; C: `tab_rev_runs`, software versions of the fifteen runs, the bundle contract, the registration identifiers; E: mechanism of the defect, `tab_collapse`, the old numbers (`tab_main`, `tab_main_groups`, `tab_runs_superseded`) with the centralised reference and a sentence on whether the defect concerns it (read the script that produced `results/centralized/bpr_mf_centralized_results.json`; "not examined" if it cannot be established), `tab_rev_protocols` and the fixed sentence; F: the registered tables with one sentence each, the t statistic with its caveat ("three seeds cannot carry a test").
**Verification:** CHECK; `python3 thesis/scripts/lint_tex.py` reports no superseded use and no tag error; `THESIS_NO_SUPERSEDED=1 python3 thesis/scripts/lint_tex.py` passes; the `main_noE` build of Task 3 step 6 passes with 0 undefined references.

### Task 10: Whole-thesis review

- [ ] `numbers-auditor` on every macro of `numbers.tex` with prefix `Rev` or `Coll` and every cell of the `tab_rev_*` tables against the result files; expected 0 mismatches.
- [ ] `methodology-critic` on `git diff 8d8e9e5 HEAD -- thesis` and on `thesis/notes/registered_sentences.md` pair by pair (every rendering against its original; every short form carries protocol, "selected configurations" and the registered verdict word).
- [ ] Apply the findings; CHECK; one re-review of the changed places; commit.

### Task 11: Change log for the advisor

**Files:** `_workspace/H-thesis-v2/Change_log_<date>.md` (git-ignored), a copy of the PDF beside it.
Per section: before, after, why; the list of what did not change; page count before (69) and after. The advisor report draft of 2026-12-18 is not updated here: it is rewritten when the author decides to send it.
