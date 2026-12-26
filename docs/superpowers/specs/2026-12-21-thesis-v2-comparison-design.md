# Thesis revision: the four-method comparison on the protocol v2 runs — design

Date: 2026-12-21. Status: approved by the author on 2026-12-21 (decisions 2 and 3 as proposed; decision 1 kept open, see Section 9).

## 1. Intent and why

The thesis's comparison of the four methods (Sections 5.1, 5.2, 5.5 and every statement that
cites them) rests on three BPR-family runs whose shared item table had collapsed
(`docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`, Sections 1 and 8).
The clean retraining campaign has produced fifteen valid runs under protocol v2 with a
registered analysis (`results/federated_v2/final_runs/RESULT.md`).

On 2026-12-21 the author chose to replace the four-method comparison, and the statements that
rest on it, by these results ("option (d)" of the advisor report draft), and to hold the report
to the advisor for now. The purpose is a thesis whose main table comes from models that trained,
with three seeds, hyper-parameters selected on a validation item, and verdicts fixed by a rule
written before the results.

## 2. Goals

- Every statement about the comparison of the four methods comes from
  `results/federated_v2/final_runs/` (`RESULT.md`, `analysis/`), with H1 and H2 stated and
  decided as registered.
- The optimiser defect is declared: what it was, the evidence, which earlier numbers it affected.
- The results inside the PFedRec model (Sections 5.3, 5.4, 5.7, Appendices A and D) keep their
  numbers and are labelled with the protocol they were measured under.
- Every number is generated from result files; the build, the lint and the one-page abstract hold.
- The advisor's edits of 2026-12-02 (uncommitted in the working tree) are kept.

## 3. Non-goals

- No new run and no new re-score. The PFedRec-model studies are not moved to protocol v2.
- No statistic, table or interpretation beyond the registered record.
- No change to the literature review beyond a sentence that needs it.
- Not sent to the advisor and not merged into `master` by this work; both are the author's steps.

## 4. Anti-goals (these would make the revision a failure even if it builds)

- An old BPR number next to a new one without the two lists of differences and the fixed
  sentence of the registration (README 7.9), or any wording that reads as a test between them
  ("still refuted", "confirms").
- A sentence stronger than the registered verdict: placement as the cause of PFedRec's lead;
  Baseline below ItemPop as a firm ordering; a verdict without its scope
  ("at the configuration selected on the validation item (seed 7) from the registered grid, on
  MovieLens 1M") or without the tuning flag of a configuration selected at a grid edge.
- The explanations of Adaptive's result presented as tested.
- A hand-typed result number; a silently dropped defect; a lost advisor edit.

## 5. Constraints

- **Advisor's structure rulings (2026-12-02):** abstract order (setup; the three firmest
  results first, with the leak caveat pointing to 6.6; then the four-method comparison, the
  Adaptive explanations and the upload of the user vector in one or two sentences; one limitation
  sentence; one closing sentence), one page including keywords. Section 7.1 answers each RQ with
  what was measured and its main limit; detailed limits live in 6.6 only. Section 5.1 points to
  Table 6.1 for the differences between the modules (details in 6.4).
- **Registered record is frozen.** README sections 5–9 of the final runs are hash-bound; the
  fixed sentences, the scope phrase, the flag sentences, 7.9 (old beside new) and 7.10
  (selection optimism) bind what may be said. The thesis is in English, the record in Vietnamese:
  each registered sentence gets one English rendering, listed beside its original for review.
- **Generated numbers rule** of `thesis/`: every own result is a macro of `tables/numbers.tex`
  written by `thesis/scripts/build_assets.py`; `lint_tex.py` knows every macro prefix. Python 3.9.
- **Two protocols coexist.** The PFedRec-model studies rest on the cited PFedRec runs
  (`cf72e0`, `ef41ab`) under the original protocol; the comparison rests on protocol v2. PFedRec
  therefore appears with two numbers (0.3447 original, calibrated run; 0.3713 revised).
- **Registered condition on the thesis.** The registration says the new numbers enter the
  thesis only if the advisor agrees. This work produces a revision on a branch; it becomes the
  submitted text only after she has been told and agrees.
- The working tree holds the uncommitted edits of 2026-12-02 in seven files under `thesis/`.

## 6. Approaches considered

| Approach | What | Trade-off |
|---|---|---|
| **A. Replace the comparison, keep the PFedRec-model studies (chosen: this is option (d))** | Sections 5.1, 5.2, 5.5 and what cites them are rewritten on the v2 runs; 5.3, 5.4, 5.7 keep their numbers with a protocol label; the defect and the superseded numbers go to 6.6 and one appendix | two protocols in one thesis, stated openly; about one week |
| B. Move everything to protocol v2 | also redo head substitution, post-tuning and staleness on the new PFedRec runs | one protocol, but needs new registered re-scores and the workstation; beyond what was chosen |
| C. Swap the table and the sentences that quote it | new numbers in Table 5.1 and nearby prose only | fast, but leaves statements that are no longer true ("matched BPR hyper-parameters", "one seed", best-round text, explanations of the old run) |

## 7. Design

Names in the thesis: **original protocol** (the cited PFedRec runs) and **revised protocol**
(protocol v2). The primary Adaptive variant is the one with the corrected fusion
initialisation; the as-cited variant is a descriptive row, never a second test of H1.

### 7.1 Chapter by chapter

| Place | Change |
|---|---|
| Abstract | Order kept. The comparison sentences are rewritten on the revised protocol (three seeds, registered paired tests, H1 refuted, PFedRec highest); the limitation sentence names the two protocols. One page. |
| 1.2, 1.3 | Problem statement and objectives O1, O2 updated to the revised protocol (the parenthesis on the baseline module's round index goes; it described the old runs). |
| 1.4 | RQ1 and RQ2 keep their questions. Standing of the hypotheses: H1 and H2 were registered before the final runs; H2 reads "at hyper-parameters selected per configuration on the validation item", no longer "matched BPR hyper-parameters". H3 and H4 unchanged. |
| 1.5 | Scope: three seeds for the comparison, one seed for the PFedRec-model studies; a validation item in the revised protocol; the test-item leak concerns the original-protocol runs only; the optimiser defect of the earlier BPR runs is declared. |
| 1.6 | C1 and C2 rewritten on the new results (C2: refuted by a registered test; explanations untested). C3 and C4 keep their content; the defect is declared as an implementation error and not claimed as a contribution, as the leak is. |
| 3.3, 3.6 | Methods as trained under the revised protocol: no weight decay, client weighting per method, row-wise aggregation as a tuned option, equal initial user vectors, the two fusion initialisations, no calibration epoch. The sentence on what a BPR upload reveals changes: without weight decay only the rows used in training change, as for PFedRec. Adaptive still uploads its user vector (verified in `v2_method.py`). |
| 4.2–4.7 | Both protocols described, with one table of their differences (the five of protocol and the seven of training, README 7.9). Tuning: grid, equal budget, selection rule, edge rule, selected points with their flags. Statistics: the registered procedure. Pre-registration practice: the two registrations. Compute in hours of computation, without hardware or tooling names (README 7.8 bans them in thesis text). Section 4.4 keeps its PFedRec content; the peak-to-tail text on the three BPR runs goes. |
| 5.1 | Rewritten: main table (mean ± SD over three seeds; overall and by group; HR@10, MRR; ItemPop), the registered comparisons (H1 six rows and overall, H2 with groups, the two placement rows, the floor on all and on sparse users), each verdict in its full registered form (Section 7.2 below). The centralised BPR-MF row of the present Table 5.1 leaves the table *(Decision 3 below)*. |
| 5.2 | "Best round versus last round" described the old runs. Replaced by the selection of the configurations (tuning summary and the four refuted tuning predictions); what the section says about the calibrated PFedRec run moves to where that run is used. |
| 5.3, 5.4, 5.7 | Numbers unchanged; one opening sentence each names the original protocol. |
| 5.5 | Rewritten around the registered verdict on H1, the two variants (descriptive) and the sparse floor. |
| 5.6 | Parameter and byte counts re-derived for the revised-protocol methods by the generator; the weight-decay sentence as in 3.6. |
| 6.1, 6.2 | H1 refuted and H2 supported by the registered rule, with the H2 consequence sentence (Baseline is at popularity level). The two explanations of Adaptive's result are kept as hypotheses, marked untested on the new runs. |
| 6.4, 6.5 | Fairness of the comparison rewritten: what the revised protocol equalises and what still differs (architecture, loss, negatives, dimension, optimiser). Table 6.1 regenerated. |
| 6.6 | Adds: the optimiser defect and the superseded runs; two protocols; every selected point at a grid edge; the grid region was set by someone who had seen test numbers of exploratory runs; Baseline at popularity level with a rising training loss, not analysed; three seeds; the two deviations of the campaign. |
| 7.1, 7.2 | RQ1 and the Adaptive part of RQ2 rewritten. The future-work item "seeds and a validation item" is done; it is replaced by what remains (the PFedRec-model studies under the revised protocol; ablations of Adaptive; a wider grid). |
| Appendix B, C | Selected points with their flags; run ids, seeds, software versions and registration commits of the fifteen runs. |
| New Appendix F | The tables the registrations assign to an appendix (they are part of the registered reporting, so they are a floor, not an option): per-seed table, validation table, bootstrap intervals, medium / dense comparisons, the difference between the two Adaptive variants, the t statistic over seeds with its fixed caveat, learning curves (final-runs README 7.8); the predictions F1–F10 with their outcomes; the two tuning tables, the second with the whole grid of 150 points (tuning README 7.6). |
| New Appendix E | The optimiser defect and the superseded runs: mechanism, the Phase 0 table, the old numbers of the three runs and of the centralised reference (the only place they appear), both lists of differences and the fixed sentence. Self-contained and removable with one switch *(Decision 1 below: kept for now, left open)*. |

### 7.2 How a registered verdict is stated (my call; a reading of README 7.8)

- **Full form, once:** in Section 5.1 (H1 again in 5.5) every verdict stands as the registered
  sentence in English, with the scope phrase, the flag sentence of each flagged configuration,
  the H2 consequence sentence, the placement proviso, the definition of "sparse" and the 0.01
  wording margin where it applies.
- **Short form elsewhere** (abstract, 1.6, 6.1, 7.1), because the advisor's rulings leave no
  room for the full form there: the registered verdict word (refuted, supported, higher,
  below); "under the revised protocol, at the configurations selected on the validation item";
  no difference without its interval; a reference to Section 5.1 (not in the abstract, whose
  limitation sentence names the dataset, the three seeds and the selected configurations).
- Each short form is an entry of the list of English renderings and is reviewed like the full
  ones. If the author prefers the strict reading (flag sentence with every restatement), the
  abstract's part on the PFedRec-model results has to shrink; that would touch an advisor ruling.

### 7.3 Generator and lint

- `build_assets.py` reads `results/federated_v2/final_runs/analysis/{MAIN_TABLE,COMPARISONS,LEARNING_CURVES}.csv`,
  `ANALYSIS.json`, `PLAN.json`, the tuning's `SELECTED.json` and `TUNING_TABLE.csv`, and the four
  Phase 0 files. New macros carry one prefix of their own; new tables and one figure (in-loop
  validation curves against the popularity score of each round's sample) are generated.
- The generator refuses to build if `ANALYSIS.json`'s input hashes do not match the files, or if a
  verdict string is not one of the registered codes.
- New lint rule: a macro of the three superseded BPR runs (or of the centralised reference) may appear only in Appendix E.

### 7.4 Process

1. Branches *(Decision 2 below)*.
   Precondition from the registrations (final-runs README 13.2, tuning README 2.6): before the
   PFedRec paragraph of Section 3.3 is written, check in the released PFedRec code (pinned
   commit `abc2380` of `IJCAI-23-PFedRec`, not checked out on the laptop) whether every user's
   head starts from one shared copy or from its own draw; the revised-protocol runs use an own
   draw per user. If the check cannot be made, the text says "not compared".
2. Order: generator and tables → Chapters 4 and 3 → Chapter 5 → Chapter 6 → Chapter 1, abstract,
   Chapter 7 → appendices. Build, lint, overfull, abstract page and near-empty pages after each.
3. Review: methodology critic on the diff (leakage, statistics, advisor alignment) and numbers
   auditor on every macro; findings applied; one re-review.
4. Deliverables: the PDF, a change log for the advisor (before and after, per section), and the
   advisor report rewritten for the situation at the time it is sent.

## 8. Risks

- The advisor may choose another option when she is told; the work is then partly unused.
- Two protocols can confuse a reader: one table of differences and a label wherever a number of
  the original protocol appears.
- The English renderings of the registered sentences can drift from the record: the review
  compares them pair by pair.
- The abstract has no slack; the thesis grows by about ten pages (Appendices E and F).

## 9. Decisions and who made them

- Author (2026-12-21): option (d); the report to the advisor is held for now; "we still have time".
- Author (2026-12-21, answers to the three questions of this design):
  1. The old numbers of the three superseded runs: **not settled**. For now they are kept in
     Appendix E; whether they stay in the thesis is left open. My reading, to build on: Appendix
     E is self-contained and can be dropped with one switch (a single `\input` guarded by one
     flag in `main.tex`); nothing outside it depends on the old numbers, and the declaration of
     the defect in 6.6 stands on its own without them. The lint rule then allows the superseded
     macros in Appendix E only.
  2. Branches and commits: **agreed.** The edits of 2026-12-02 are committed on
     `docs/thesis-advisor-notes-v5`; `docs/thesis-v2-comparison` is created from it with
     `feat/clean-retraining-campaign` merged in (the generator needs the result files); the
     revision is committed there step by step. No merge into `master`, no pull request and no
     push until the author asks.
  3. The centralised BPR-MF reference (0.3332, untuned, scored on the original protocol's
     lists): **agreed.** It leaves the main table and is mentioned once in Appendix E with its
     protocol; whether the defect concerns that run is checked by the builder and stated. A
     centralised reference under the revised protocol would need a new registered run, which is
     outside this revision. (If Appendix E is dropped later, the reference goes with it.)
- My calls, open to correction: everything in Section 7, including the names of the two
  protocols, the replacement of Section 5.2, keeping four contributions, Appendices E and F, and
  the short form of a verdict outside Section 5.1 (Section 7.2).

## 10. Left to the builder

The prose; table layouts; the figure; where the PFedRec content of the old Section 5.2 lands;
how the abstract fits on one page.

## 11. Acceptance

- The thesis builds with no error, no overfull box, no placeholder; the lint passes; the
  abstract is one page.
- Numbers auditor: no mismatch on any macro. Methodology critic: nothing blocking.
- No number of the three superseded runs outside Appendix E (lint rule); the thesis still builds and lints with Appendix E switched off.
- Every registered verdict in the thesis carries its scope and flags; the list of English
  renderings has been reviewed against the record.
- A change log for the advisor exists.
