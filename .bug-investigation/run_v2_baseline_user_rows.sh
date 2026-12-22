#!/usr/bin/env bash
# Registered diagnostic: the Baseline's user rows at its selected configuration (K = 1, lr = 1.28, row-wise item
# aggregation), descriptive. Registration (binding): results/federated_v2/baseline_user_rows/README.md (v1.1),
# sections 3-9 and 12; fill-only template RESULT.md in the same folder.
#
# What it runs (CPU only, NO federation, NO training, NO GPU): pre-flight (the HDD archive of the three Baseline
# items of the final runs is mounted, `sha256sum -c` of their three MANIFEST.sha256), then
# scripts/thesis/v2_baseline_user_rows.py analyse twice:
#   1. the probe: preconditions, T4, T1, T2, T5, then OWN on the first 200 users (T3 on those users);
#      PASS/FAIL lines and timing only; writes nothing;
#   2. the full run: preconditions, T4, T1, T2, T5, T3 on every user, then Block A (displacement of the user rows,
#      round 0 -> 100) and Block B (re-scoring with the mean row S1, the initial rows S2, another user's row of the
#      same group S3) and the statistics, into results/federated_v2/baseline_user_rows/{ANALYSIS.json,PER_USER.csv.gz};
# then `git add` of exactly those two files, commit and push. Any refusal (exit 2) or failed trust check (exit 3)
# stops the wrapper before anything is written or committed; an existing output is never overwritten.
# The tool prints no Block A / Block B number: they are only in the two output files (README sections 6 and 9).
#
# Inputs that exist only on this machine: global_state_round_{001,100}.pt of the three items, read in place from
# $ARCHIVE_ROOT/federated_v2/final_runs/baseline/seed<S>/<run_id>/global/ (never copied, never written).
# Fallback (README section 6), NOT automated here: only if a manifest check fails for an archived round-1 or
# round-100 file, re-run the lean runner of that seed on this machine (README section 12) and call
# `analyse --route reexecution --states-dir S=DIR` by hand; record it in RESULT.md section 0.
#
# Pre-flight on the laptop 2026-12-22: tool tests (a)-(i) of README section 12 and the review fixes pass on
# synthetic lean runs, `bash -n` passes, the wrapper stops cleanly when the archive folder is absent and refuses to
# start with commits that are not on the upstream (tested in a throwaway clone). Expected wall-clock here: a few
# minutes (README section 10; the probe prints an estimate of Block B).
#
# Start (workstation), after the registration, the tool and this wrapper are committed AND pushed:
#   MIN_FREE_GB=5 scripts/remote/start_run.sh .bug-investigation/run_v2_baseline_user_rows.sh baseline-user-rows
# ARCHIVE_ROOT overrides the HDD archive root (default as scripts/remote/finish_run.sh); the wrapper prints the
# folder it resolved to, and ANALYSIS.json then records archive_path_matches_run_json = false (declare it in
# RESULT.md section 5).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
PY=/home/bes/miniconda3/bin/python3; [ -x "$PY" ] || PY=python3

WRAPPER=.bug-investigation/run_v2_baseline_user_rows.sh
TOOL=scripts/thesis/v2_baseline_user_rows.py
OUT=results/federated_v2/baseline_user_rows
R=results/federated_v2/final_runs/runs/baseline
ARCHIVE_DEFAULT=/mnt/nfs-data/vinh_dataset/movie-rec
ARCHIVE_ROOT="${ARCHIVE_ROOT:-$ARCHIVE_DEFAULT}"
A="$ARCHIVE_ROOT/federated_v2/final_runs/baseline"
SEEDS="42 43 44"

fail() { echo "[user-rows] ABORT: $*" >&2; exit 1; }
step() { echo; echo "[user-rows] == $* ($(date '+%Y-%m-%d %H:%M:%S %z'))"; }

step "0. pre-flight"
[ -f "$TOOL" ] || fail "$TOOL missing (wrong branch?)"
{ [ -f "$OUT/README.md" ] && [ -f "$OUT/RESULT.md" ]; } \
  || fail "$OUT/README.md or RESULT.md missing: the diagnostic is not registered on this branch"
for f in ANALYSIS.json PER_USER.csv.gz; do
  [ ! -e "$OUT/$f" ] || fail "$OUT/$f exists: a registered output is never overwritten; move it aside first"
done
echo "[user-rows] ARCHIVE_ROOT=$ARCHIVE_ROOT; the three items are read from $A"
if [ "$ARCHIVE_ROOT" != "$ARCHIVE_DEFAULT" ]; then
  echo "[user-rows] NOTE: ARCHIVE_ROOT overrides $ARCHIVE_DEFAULT: ANALYSIS.json records archive_path_matches_run_json = false; declare it in RESULT.md section 5"
fi
[ -d "$A" ] || fail "archive folder $A is absent (HDD not mounted?): the archive is the registered route (README section 6)"
echo "[user-rows] archive folder resolved: $(readlink -f "$A")"
for S in $SEEDS; do
  [ -f "$A/seed$S/MANIFEST.sha256" ] || fail "$A/seed$S/MANIFEST.sha256 missing"
  [ -f "$R/seed$S/RUN.json" ] || fail "$R/seed$S/RUN.json missing (the final runs are not on this branch)"
done
command -v git >/dev/null || fail "git not found"
command -v sha256sum >/dev/null || fail "sha256sum not found"
for f in "$WRAPPER" "$TOOL" "$OUT/README.md" "$OUT/RESULT.md"; do
  git ls-files --error-unmatch -- "$f" >/dev/null 2>&1 || fail "$f is not committed"
done
git diff --quiet HEAD -- "$WRAPPER" "$TOOL" "$OUT/README.md" "$OUT/RESULT.md" \
  || fail "uncommitted changes to the wrapper, the tool or the registration"
git diff --cached --quiet || fail "files are already staged; this wrapper commits exactly its two output files"
# The registration, the tool and this wrapper are committed AND pushed before the run: nothing may be unpushed now,
# so that the final push carries only the output commit (start_run.sh has just pulled the upstream).
UPSTREAM="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null)" \
  || fail "branch $(git branch --show-current) has no upstream: set it (git branch --set-upstream-to) before the run"
AHEAD="$(git rev-list --count '@{u}..HEAD')" || fail "git rev-list @{u}..HEAD failed"
[ "$AHEAD" = "0" ] \
  || fail "$AHEAD commit(s) of this branch are not on its upstream $UPSTREAM: push them from the laptop first, so that the final push carries only the output commit"
echo "[user-rows] ok: branch in sync with $UPSTREAM"
"$PY" -c "import torch, numpy, pandas, scipy" 2>/dev/null || fail "torch / numpy / pandas / scipy not importable with $PY"
"$PY" -c "import sys, socket, platform, torch, numpy; print('[user-rows] host=%s python=%s (%s) torch=%s numpy=%s' % (socket.gethostname(), sys.executable, platform.python_version(), torch.__version__, numpy.__version__))" \
  || fail "$PY does not run"
"$PY" -c "import torch; d = torch.get_num_threads(); torch.set_num_threads(1); print('[user-rows] torch threads: default %d, measured after torch.set_num_threads(1) (what the tool does with --threads 1): %d' % (d, torch.get_num_threads()))" \
  || fail "$PY does not run"
echo "[user-rows] ok: code=$(git rev-parse HEAD) archive=$A"

step "0b. sha256sum -c of the three item manifests (README section 12)"
for S in $SEEDS; do
  (cd "$A/seed$S" && sha256sum -c --quiet MANIFEST.sha256) \
    || fail "sha256sum -c failed in $A/seed$S: an archived file is missing or corrupted (README section 6: fallback)"
  echo "[user-rows] ok: seed $S manifest verified"
done

step "1. probe: OWN on the first 200 users after T4, T1, T2, T5 (PASS/FAIL and timing only; writes nothing)"
"$PY" "$TOOL" analyse --route archive --runs-dir "$R" --states-root "$A" --threads 1 --limit-users 200 --no-write \
  || fail "probe failed (exit $?: 2 = refused to run, 3 = a trust check failed); nothing written"

step "2. full analysis -> $OUT"
"$PY" "$TOOL" analyse --route archive --runs-dir "$R" --states-root "$A" --threads 1 --out "$OUT" \
  || fail "analysis failed (exit $?: 2 = refused to run, 3 = a trust check failed); nothing written"
for f in ANALYSIS.json PER_USER.csv.gz; do
  [ -f "$OUT/$f" ] || fail "$OUT/$f was not written"
done

step "3. commit exactly the two output files and push"
git add -- "$OUT/ANALYSIS.json" "$OUT/PER_USER.csv.gz" || fail "git add failed"
STAGED="$(git diff --cached --name-only | sort | tr '\n' ' ')"
EXPECTED="$(printf '%s\n' "$OUT/ANALYSIS.json" "$OUT/PER_USER.csv.gz" | sort | tr '\n' ' ')"
[ "$STAGED" = "$EXPECTED" ] || fail "the staged files are not exactly the two outputs: $STAGED"
git commit -q -m "chore(results): Baseline user rows at the selected configuration (registered diagnostic) — ANALYSIS.json, PER_USER.csv.gz" \
  || fail "git commit failed"
git push -q || fail "git push failed — push manually from this checkout"
echo "[user-rows] pushed $(git rev-parse --short HEAD). On the laptop: git pull, then fill $OUT/RESULT.md from ANALYSIS.json."
echo "[user-rows] DONE $(date '+%Y-%m-%d %H:%M:%S %z')"
