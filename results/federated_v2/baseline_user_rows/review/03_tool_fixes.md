# Tool fixes after the review (tooling-engineer, 2026-12-22): what the README must state

All of M1, m1–m11, R1, R2 of `04_tool_review_findings.md` are applied. No registered number changed: the tool
before and after the fixes gives identical `block_a`, `block_b`, `reporting`, `predictions`, `derangement` and a
byte-identical `PER_USER.csv.gz` on the fixture. 98 tests, 98 passed (re-run by the orchestrator); `bash -n`
passes; on the laptop the registered command refuses at the precondition (exit 2) and a full run with another
`--out` is refused (exit 2, folder not created). Registered code identical to `6a87dbd` on the five paths.
sha256: tool `39663a1c188cc5ebf7b7025bb22ebd0a8164d81866310f4afccf455899164264`; tests
`a694535c4a4cae5df2eb3e7b99b16998b633eb585a722c65e2a4a023b0d6d87e`; wrapper
`e4e64c54a8d01025fbbe3a558dcb8fe48b119e8e0cf9f14daf522eb1cefea713`.

## Behaviour changes (one line each)
1. M1: with the registered settings the full run writes only into `results/federated_v2/baseline_user_rows`;
   any other `--out` is refused (exit 2). The probe writes nowhere.
2. m1: `MANIFEST.sha256` is required on the fallback route as well; a missing manifest fails T1 (exit 3). This
   REPLACES the v1.2 T1 clause "vắng thì cả hai tệp coi như không nguyên vẹn".
3. m2: a `--states-dir` for a seed whose two archived files are intact is refused as an argument error (exit 2)
   before any state of that seed is read. This REPLACES "→ T1 hỏng" in the T1 row.
4. m3: each state file is read once; its sha256 is taken over the same bytes that are loaded.
5. m4: the S1/S2/S3 tables (and the derangement) are built and checked finite after T3 and before Block A; a
   non-finite table stops before Block A; only a non-finite SCORE during Block B scoring stops after Block A was
   computed in memory. This AMENDS the T5 row.
6. m5: the `counts` failure message names the comparison only, no number.
7. m6: T4 also asserts 5,436 users not in round 1 (each seed), 364 users with more than 512 training items and
   groups 809 / 2,322 / 2,909; a mismatch fails T4 (exit 3).
8. m7: the precondition `git diff --quiet 6a87dbd HEAD` also covers `scripts/thesis/v2_final.py`,
   `gate_stats.py` and `inspect_global_state.py`.
9. m8: the wrapper refuses to start when the branch has no upstream or has commits not on it (register, push,
   then start); it prints the measured torch thread counts.
10. m9: the two output files are published together through temporary files in the output folder, without
    overwriting; a failure leaves neither file; temporaries `.ANALYSIS.json.*.tmp` / `.PER_USER.csv.gz.*.tmp`
    can remain only after a hard kill.
11. m10: `FEDREC_FOUNDATION_V2_DATA_DIR` set with the registered settings is refused (exit 2); `inputs.bundle_dir`
    records the loaded bundle directory.
12. R1: the fallback re-run's `results.json` environment (host, python, torch, numpy) must equal the registered
    values, otherwise T1 fails.
13. R2: the wrapper prints `ARCHIVE_ROOT`, the folder read and its resolved path, with a NOTE on override;
    `archive_path_matches_run_json` compares the absolute folder path read (symlinks not resolved) as a string
    with `RUN.json` `archive_path`; when false, declare it in RESULT section 5.
14. New metadata keys in `ANALYSIS.json` (no results): `trust_checks.T4.population`,
    `trust_checks.T4.<seed>.users_not_in_round_1`, `inputs.bundle_dir`, `inputs.<seed>.archive_path_read`,
    `inputs.<seed>.reexecution.environment`, `preconditions.bundle_env_override`,
    `wall_clock_seconds.substituted_tables`.
15. Console: one new status line "substituted tables S1, S2, S3: finite", with no number.
16. Section 12: the test count is now 98 tests, 98 passed.

## From the review, README only (no tool change)
17. m12: the reporting case and every prediction are decided on the UNROUNDED values; sentences print four
    decimals, so a printed −0.0100 can belong to case (i) (say so in sections 5 and 7).
18. M3: there is no Block-A-only mode in the tool. If the author answers "no" to question 1 of section 13, the
    tool must be changed (and re-reviewed) before it is committed; say so next to question 1.
19. Reading note for RESULT.md: `PER_USER.csv.gz` holds full `repr` precision; read it with
    `float_precision="round_trip"`. Cells with no JSON key are filled by hand (list in
    `04_tool_review_findings.md`, last section): add the START time of the full run to row 0 as "by hand"
    (`created_at` is the end time in the machine's local time zone).
20. Timing measured on the laptop at real scale with a random state (timing only): the full run takes under one
    minute, plus the wrapper's `sha256sum -c` (1–3 minutes, estimated). Section 10 may say so.
