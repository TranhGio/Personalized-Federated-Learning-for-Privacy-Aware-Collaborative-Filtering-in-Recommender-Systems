#!/usr/bin/env bash
# Phase 3 of the clean retraining campaign: hyper-parameter tuning under protocol v2, on the
# VALIDATION item only. Registration (binding): results/federated_v2/tuning_seed7/README.md
# Design: docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md (Section 8, Phase 3).
#
# What it runs: the 120 points of results/federated_v2/tuning_seed7/GRID.json (5 configurations x 24
# points: baseline, personalized, pfedrec, adaptive_sum, adaptive_module) with the lean runner
# (python -m fedrec_foundation.v2.lean_run): seed 7, 100 rounds, 604 of 6,040 clients per round,
# one torch thread per run, CPU ONLY (no GPU, no Flower, no W&B). No test-item metric is computed.
# Then: the tuning table and the selection, the registered edge rule (at most one extension of the
# learning-rate range, for every configuration alike), a determinism re-check of one point per
# method, commit + push of the small files (tables, selection, ranks, hashes, re-check reports).
# The per-point run directories stay on this machine.
#
# Mirrors no earlier run: it is the first registered experiment of protocol v2.
# Resumable at every step: a point whose results.json exists is skipped, tables are rebuilt from the
# files, and the edge rule is applied once. Start the same wrapper again after an interruption.
# All points must come from ONE machine and ONE library build (the table step refuses a mix), and
# the code must be the registered commit's code (step 0 refuses anything else).
#
# Measured on the laptop (one run alone, one thread; 16 local epochs extrapolated): per run about
# 8 / 18 / 15 / 50 minutes at one local epoch, 18 / 44 / 34 / 89 at four and 55 / 146 / 109 / 244 at
# sixteen (personalized / baseline / pfedrec / adaptive); 162 CPU-hours in total, 102 of them for the
# two adaptive configurations; about 7 GB of memory per adaptive run and 2.5 GB per other run.
# Expected wall-clock here: printed in step 0 from the number of workers (for example about 17 h
# with 6 adaptive + 4 other workers), plus about one hour for the re-check; each side of the edge
# rule adds about 40 CPU-hours. Workers are chosen from the free memory and half of the cores;
# override with TUNE_ADAPTIVE_WORKERS / TUNE_OTHER_WORKERS. TUNE_NO_COMMIT=1 leaves the small files
# uncommitted (for a run outside the workstation flow).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=/home/bes/miniconda3/bin/python3; [ -x "$PY" ] || PY=python3

EXP=results/federated_v2/tuning_seed7
GRID=$EXP/GRID.json
OUT=$EXP/runs
TOOL=scripts/thesis/v2_tuning.py
WRAPPER=.bug-investigation/run_v2_tuning_seed7.sh
GRID_SHA256=c7a04454dbc3782de418bb04898865b6444496fae27169ef799f2fe7caf53602
ADAPTIVE="adaptive_sum adaptive_module"
OTHERS="baseline personalized pfedrec"
# everything a number of this experiment depends on: runner, the four methods, tool, wrapper, bundle, grid
CODE_PATHS="scripts/foundation/fedrec_foundation federated-baseline-cf/federated_baseline_cf federated-personalized-cf/federated_personalized_cf federated-pfedrec/federated_pfedrec federated-adaptive-personalized-cf/federated_adaptive_personalized_cf data/derived_v2"
# determinism re-check: one registered point per method (the cheapest one; for pfedrec the paper's)
RECHECK_ADAPTIVE="adaptive_sum k1_lr0.005_mean"
RECHECK_OTHERS="personalized:k1_lr0.005_mean baseline:k1_lr0.005_mean pfedrec:k1_lr0.1_eta80"

fail() { echo "[tuning] ABORT: $*" >&2; exit 1; }
step() { echo; echo "[tuning] == $* ($(date '+%Y-%m-%d %H:%M:%S'))"; }

run_grid() {  # <grid file>: both pools side by side; a failed point (crash) aborts, an invalid one does not
  local grid="$1"
  # shellcheck disable=SC2086
  "$PY" "$TOOL" run --grid "$grid" --out "$OUT" --parallel "$A_WORKERS" --only $ADAPTIVE &
  local pid_a=$!
  # shellcheck disable=SC2086
  "$PY" "$TOOL" run --grid "$grid" --out "$OUT" --parallel "$O_WORKERS" --only $OTHERS &
  local pid_o=$!
  local bad=0
  wait "$pid_a" || bad=1
  wait "$pid_o" || bad=1
  [ "$bad" -eq 0 ] || fail "at least one point failed to run; see $OUT/<configuration>/<point>.log, then start again (finished points are kept)"
}

step "0. pre-flight"
[ -f "$TOOL" ] || fail "$TOOL missing (wrong branch?)"
[ -f "$GRID" ] || fail "$GRID missing (wrong branch?)"
[ -f "$EXP/README.md" ] || fail "$EXP/README.md missing: the tuning is not registered on this branch"
[ "$(sha256sum "$GRID" | cut -d' ' -f1)" = "$GRID_SHA256" ] || fail "$GRID is not the registered grid (sha256 differs)"
# The code that runs must be the registered code: the registered commit is the last one that changed the
# grid file; since then nothing a number depends on may have changed, and nothing may be uncommitted.
REGISTERED=$(git log -1 --format=%H -- "$GRID")
[ -n "$REGISTERED" ] || fail "$GRID is not committed: the tuning is not registered"
# shellcheck disable=SC2086
git diff --quiet "$REGISTERED" HEAD -- $CODE_PATHS "$TOOL" "$WRAPPER" "$GRID" \
  || fail "runner, methods, tool, wrapper, bundle or grid changed since the registered commit ${REGISTERED:0:7}"
# shellcheck disable=SC2086
[ -z "$(git status --porcelain --untracked-files=all -- $CODE_PATHS "$TOOL" "$WRAPPER" "$GRID")" ] \
  || fail "uncommitted changes in the runner, the methods, the tool, the wrapper, the bundle or the grid"
"$PY" -c "import torch, numpy, pandas" 2>/dev/null || fail "torch / numpy / pandas not importable with $PY"
PYTHONPATH=scripts/foundation "$PY" -c "from fedrec_foundation.v2.bundle import load_bundle_v2; load_bundle_v2()" \
  || fail "the pinned protocol v2 bundle does not load (data/derived_v2)"
if git cat-file -e "HEAD:$OUT/SELECTED.json" 2>/dev/null; then
  fail "$OUT/SELECTED.json is already committed: this tuning is finished; results are never overwritten"
fi
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || fail "another instance of this wrapper is running on $OUT"
# Probe: the whole flow (run, table, edge rule, re-check) for the four methods on a tiny synthetic bundle.
# A machine whose libraries cannot run or tabulate fails here, in a minute, not after the grid.
PROBE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/v2tune_probe_XXXXXX") || fail "could not create a directory for the probe"
if ! "$PY" "$TOOL" probe --out "$PROBE_DIR/probe" > "$PROBE_DIR/probe.log" 2>&1; then
  tail -n 30 "$PROBE_DIR/probe.log"
  fail "the probe failed: this machine cannot run or tabulate the grid as registered (log: $PROBE_DIR/probe.log)"
fi
echo "[tuning] probe passed: run, table, edge rule and re-check work here (synthetic bundle, $PROBE_DIR)"

MEM_GB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
CORES=$(nproc)
MEM_BUDGET=$(( MEM_GB * 70 / 100 ))          # leave 30% of the free memory to the other users
CORE_BUDGET=$(( CORES / 2 ))                 # shared machine: half of the cores
O_WORKERS=$(( CORE_BUDGET * 3 / 8 )); [ "$O_WORKERS" -gt 8 ] && O_WORKERS=8; [ "$O_WORKERS" -lt 1 ] && O_WORKERS=1
A_BY_MEM=$(( (MEM_BUDGET - 3 * O_WORKERS) / 8 ))
A_WORKERS=$(( CORE_BUDGET - O_WORKERS )); [ "$A_WORKERS" -gt "$A_BY_MEM" ] && A_WORKERS=$A_BY_MEM
[ "$A_WORKERS" -gt 12 ] && A_WORKERS=12
A_WORKERS=${TUNE_ADAPTIVE_WORKERS:-$A_WORKERS}
O_WORKERS=${TUNE_OTHER_WORKERS:-$O_WORKERS}
[ "$A_WORKERS" -ge 1 ] || fail "not enough free memory for one adaptive run plus $O_WORKERS other run(s): ${MEM_GB} GB available (an adaptive run needs about 7 GB)"
[ "$O_WORKERS" -ge 1 ] || fail "TUNE_OTHER_WORKERS must be at least 1"
NEED_GB=$(( 8 * A_WORKERS + 3 * O_WORKERS ))
[ "$NEED_GB" -le "$MEM_GB" ] || fail "$A_WORKERS adaptive + $O_WORKERS other workers need about ${NEED_GB} GB, only ${MEM_GB} GB are available"
echo "[tuning] ok: code=$(git rev-parse --short HEAD), registered commit=${REGISTERED:0:7}, host=$(hostname)"
"$PY" -c "import sys, torch, numpy, pandas; print('[tuning] python=%s (%s), torch=%s, numpy=%s, pandas=%s' % (sys.executable, sys.version.split()[0], torch.__version__, numpy.__version__, pandas.__version__))"
echo "[tuning] cores=$CORES, memory available=${MEM_GB} GB -> $A_WORKERS adaptive worker(s) + $O_WORKERS other worker(s), about ${NEED_GB} GB"
echo "[tuning] expected wall-clock: about $(( 102 / A_WORKERS + 1 )) h (adaptive pool) and $(( 60 / O_WORKERS + 1 )) h (other pool), side by side"

step "1. run the 120 registered points (validation item only)"
run_grid "$GRID"

step "2. tuning table and selection on the registered grid"
if [ ! -f "$OUT/GRID_EXT.json" ]; then   # once the grid is extended, the first table is kept as it is
  "$PY" "$TOOL" table --grid "$GRID" --out "$OUT" || fail "the table step failed; no selection was made"
fi

step "3. registered edge rule (at most one extension, for every configuration alike)"
if [ ! -f "$OUT/GRID_EXT.json" ]; then
  "$PY" "$TOOL" extend --grid "$GRID" --out "$OUT" || fail "the edge-rule step failed"
fi
FINAL_GRID=$GRID
if [ -f "$OUT/GRID_EXT.json" ]; then
  if [ ! -f "$OUT/SELECTED_stage1.json" ]; then   # the table of the registered points, before any extended table
    cp "$OUT/TUNING_TABLE.csv" "$OUT/TUNING_TABLE_stage1.csv" || fail "could not keep the first table"
    cp "$OUT/SELECTED.json" "$OUT/SELECTED_stage1.json" || fail "could not keep the first selection"
  fi
  run_grid "$OUT/GRID_EXT.json"
  "$PY" "$TOOL" table --grid "$OUT/GRID_EXT.json" --out "$OUT" || fail "the table step of the extended grid failed"
  FINAL_GRID=$OUT/GRID_EXT.json
else
  echo "[tuning] the edge rule was not triggered: the registered points are the whole tuning"
fi

step "4. determinism re-check: one point per method run again, compared byte for byte"
RECHECK_STATUS=0
# shellcheck disable=SC2086
"$PY" "$TOOL" recheck --grid "$GRID" --out "$OUT" --configuration ${RECHECK_ADAPTIVE% *} --point ${RECHECK_ADAPTIVE#* } &
pid_recheck=$!
for pair in $RECHECK_OTHERS; do
  "$PY" "$TOOL" recheck --grid "$GRID" --out "$OUT" --configuration "${pair%%:*}" --point "${pair#*:}" || RECHECK_STATUS=1
done
wait "$pid_recheck" || RECHECK_STATUS=1
[ "$RECHECK_STATUS" -eq 0 ] || echo "[tuning] CHECK: a re-run differs from the first run — the table is NOT citable until understood"

step "5. record the small files (no per-point directories) and push"
FILES="$OUT/TUNING_TABLE.csv $OUT/SELECTED.json $OUT/VALID_RANKS.csv.gz $OUT/RUNS_SHA256.txt"
for extra in "$OUT"/RECHECK_*.json "$OUT/GRID_EXT.json" "$OUT/TUNING_TABLE_stage1.csv" "$OUT/SELECTED_stage1.json"; do
  [ -f "$extra" ] && FILES="$FILES $extra"
done
echo "[tuning] final grid: $FINAL_GRID"
if [ "${TUNE_NO_COMMIT:-0}" = "1" ]; then
  echo "[tuning] TUNE_NO_COMMIT=1: nothing committed; the small files are: $FILES"
else
  # shellcheck disable=SC2086
  git add $FILES || fail "git add failed"
  git commit -q -m "chore(results): protocol v2 tuning, seed 7 — table and selection (validation item only)" \
    || fail "git commit failed (nothing staged?)"
  git push -q || fail "git push failed: the result commit exists only in this checkout — run 'git push' here again before anything else is pushed to the branch"
  echo "[tuning] pushed. On the laptop: git pull."
fi
if [ "$RECHECK_STATUS" -eq 0 ]; then
  echo "[tuning] [OK] DONE $(date '+%Y-%m-%d %H:%M:%S')"
else
  echo "[tuning] [CHECK] DONE with a failed determinism re-check $(date '+%Y-%m-%d %H:%M:%S')"
fi
