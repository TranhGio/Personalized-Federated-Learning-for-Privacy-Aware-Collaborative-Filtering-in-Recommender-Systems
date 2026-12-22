# Review of `scripts/thesis/v2_baseline_user_rows.py` against the registration (methodology-critic + registrar, 2026-12-22)

Result of the review: an independent re-implementation of every Block A and Block B quantity, of the 16
comparisons, the counts, the reporting case and the prediction rules at every boundary matched the tool on the
test fixture (0 mismatches, tolerance 1e-9 to 1e-12); 50 tests pass; order of checks, probe (OWN only), exit
codes, `weights_only=True`, exact T1/T2/T3 comparisons, the case inequalities and `group_outside_margin` are as
registered. No blocking finding. Line numbers refer to the tool as reviewed.

## To fix in the tool, tests and wrapper (rulings by the orchestrator: all "apply")
- M1 (major) A full run can write to any folder (tool 325–336, 1477–1479): with the registered settings the
  command line accepts any `--out`, so a complete Block A + B run into another folder is possible before the
  registered run. Fix: in `AnalyseConfig.__post_init__`, when preconditions, registration and bundle are the
  registered ones and the call is not the probe, require `out.resolve() == _registered_out()`; refuse otherwise
  (exit 2). The tests inject their own settings and stay unaffected.
- m1 A missing manifest skips the T1 manifest checks on the fallback (tool 574–581, 588–601): with
  `--states-dir` and no `MANIFEST.sha256`, both files come from the re-run even when the archived files are
  intact. Fix: always require the manifest and its sha256 = the recorded value; replace a file only if it is
  missing or fails its manifest line.
- m2 Operator error reported as a T1 failure (tool 607–608): `--states-dir` for a seed whose archive is intact
  must raise `Refused("arguments")` (exit 2), not `CheckFailed` T1.
- m3 The round-1 file is read twice (tool 591, 603): read the bytes once, hash them, then
  `torch.load(io.BytesIO(...), weights_only=True)`. Same for round 100 if it is read twice.
- m4 Finiteness of the substituted tables: build the S1, S2 and S3 tables and check that they are finite
  BEFORE Block A is computed; the finiteness of their scores stays where it is (it can only be known while
  scoring).
- m5 The `counts` check message must not print `n_nonzero` or the counts (they are Block B numbers).
- m6 Assert the registered counts after T4: 5,436 users not in round 1 (each seed), 364 users with more than
  512 training items, groups 809 / 2,322 / 2,909. A mismatch is a failed check, exit 3, nothing written.
- m7 Add `scripts/thesis/v2_final.py`, `scripts/thesis/gate_stats.py` and
  `scripts/thesis/inspect_global_state.py` to the paths of the `git diff --quiet 6a87dbd HEAD` precondition
  (they are identical to that commit today). Record the scipy and pandas versions in `environment` if they are
  not there yet.
- m8 Wrapper (lines 96, 67): pre-flight `[ -z "$(git rev-list @{u}..HEAD)" ]` is wrong for this flow (the
  registration, tool and wrapper are committed and pushed before the run, so nothing may be unpushed at
  start): refuse to start when the branch has unpushed commits, so that the final `git push` pushes only the
  output commit; print the measured `torch.get_num_threads()` instead of the fixed string.
- m9 A crash between the two writes leaves `PER_USER.csv.gz` without `ANALYSIS.json` (tool 1232–1233): write
  both to temporary names in the output folder, then rename both; on any exception remove the temporaries.
- m10 `FEDREC_FOUNDATION_V2_DATA_DIR` redirects the bundle (`bundle.py` 63–68; tool 1249–1253): refuse to run
  (exit 2) when the variable is set and the settings are the registered ones; record the loaded bundle path in
  `ANALYSIS.json` `inputs`.
- m11 Tests: (h) must check the argument order a = X, x = OWN on all 16 calls; (f) must cover the boundary
  values of A2–A4, B2 and B3 as well; add assertions for the cosine, the ‖p_u^100‖/‖p_u^0‖ median, the two
  shares, the two Spearman values and the S1 rank-change share and median |Δrank| (hand computation on the
  fixture); test (i) must assert something on every machine (inject the host name).
- R1 (registrar) The re-execution fallback does not check the machine: compare the re-run `results.json`
  `environment` (host name, python, torch, numpy) with the registered values; a mismatch fails T1.
- R2 (registrar) The wrapper's `ARCHIVE_ROOT` override: keep it, but print the path it resolved to and make
  sure `inputs.archive_path_matches_run_json` is false in `ANALYSIS.json` when it differs from the path in
  `RUN.json` (the README will require declaring it in RESULT section 5).

## Not to change now
- M3 A Block-A-only mode for case (iv): not built. It is needed only if the author answers "no" to question 1
  of README section 13 (Block B in scope); the answer must be known before the tool is committed.
- M2 The README command block: already corrected in README v1.2.
- m12 Cases are decided on the unrounded L and U (README amendment, no tool change).

## Template cells with no JSON key (by hand, by design)
Registration commit and README version; the author's answers; the test count and `bash -n`; sha256 of the
wrapper; `sha256sum -c` of the three manifests (wrapper log); the probe (log only); the START time of the full
run (`created_at` is the end, in the machine's local time zone, plus `wall_clock_seconds.total`); output
commit, deleted temporary folder, refused or repeated runs, who saw what, advisor; CROSSCHECK `identical` (only
`status: pass`); score finiteness per seed (one global note); C1–C7 still verbatim; deviations.
Reading note for the audit: `PER_USER.csv.gz` holds full `repr` precision; read it with
`float_precision="round_trip"`.
