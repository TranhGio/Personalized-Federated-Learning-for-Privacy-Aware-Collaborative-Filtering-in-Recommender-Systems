#!/usr/bin/env bash
# Phases 4-5 of the clean retraining campaign: the fifteen registered final runs of protocol v2
# (5 configurations x seeds 42, 43, 44) on the TEST item, each with a lean cross-check on this machine.
# Registration (binding): results/federated_v2/final_runs/README.md (v1.1), sections 3, 7.7, 7.11, 8, 11,
# 12 and 14; the plan: results/federated_v2/final_runs/PLAN.json (built by scripts/thesis/v2_final.py plan
# from the committed tuning selection, P1/P8).
#
# What it runs: step 0 (every start) = this machine's environment (below), then
# scripts/thesis/v2_final_queue.py run, which checks PLAN.json, REG_RUN and the bound paths, K0, K3, K11, runs
# the four equivalence gates of section 14.3 (or reuses committed ones of this machine and code), commits
# QUEUE.json with the gate files, and then runs the fifteen items in the order of PLAN.json: per item a Flower
# simulation (federated-v2, CPU, 8 client processes, targets="both", save-states="all", W&B validation only)
# and the lean runner (one process, one thread) side by side, each in its own process group under the item's
# timeout; classification (a)-(f) of section 3, at most three attempts per path, the lean run replaces an item
# after three infrastructure aborts; CROSSCHECK.json; a commit of RUN.json + CROSSCHECK.json only; the
# private and global states archived to the HDD (sha256 manifest checked before any original is replaced by a
# link). After the fifteenth item, every per-user table of both paths in ONE commit, then "[DONE] 15/15".
# The terminal shows item, attempt, status and classification only; the Flower and lean output (the lean
# runner prints test numbers) goes to runs/<configuration>/seed<S>/{flower,lean}.log, never read before the
# fifteen items are classified (section 7.11).
#
# Mirrors the tuning wrapper (.bug-investigation/run_v2_tuning_seed7.sh): registered-commit check, flock,
# resumability, commit + push of small files. Unlike it, the logic lives in a Python runner with tests
# (scripts/foundation/tests/test_v2_final_queue.py; P3, P6), so the bound paths include that runner.
#
# Expected duration: 12-70 h wall-clock for the fifteen Flower runs (README section 12; printed in step 0
# from PLAN.json's expected_minutes), plus the four gates (minutes). Memory: the lean Adaptive run holds
# about 6.8 GiB; Flower 8 x 0.6 GB. Disk: an Adaptive item needs 10 GB free on the private-state file system
# (3 GB otherwise) and keeps about 4.9 GB there until the archive step of that item.
#
# Start (workstation): scripts/remote/start_run.sh .bug-investigation/run_v2_final_runs.sh v2final
# Restart after an interruption or a [CHECK]: the same command. Items classified (a), (b) or replaced by lean
# are skipped; an unfinished attempt is recorded as aborted and run again with a new run id; an item stopped
# at (d)/(e)/(f) is redone only after README section 15 records the cause (section 7.7). Exit codes: 0 done,
# 1 stopped at an item, 2 crashed (traceback in runs/queue_crash.log), 3 refused at step 0 (nothing run),
# 130 interrupted.
# ARCHIVE_ROOT overrides the HDD archive root (default as scripts/remote/finish_run.sh).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
PY=/home/bes/miniconda3/bin/python3; [ -x "$PY" ] || PY=python3

F=results/federated_v2/final_runs
QUEUE=scripts/thesis/v2_final_queue.py
ARCHIVE_ROOT="${ARCHIVE_ROOT:-/mnt/nfs-data/vinh_dataset/movie-rec}"

fail() { echo "[final] ABORT: $*" >&2; exit 1; }
step() { echo; echo "[final] == $* ($(date '+%Y-%m-%d %H:%M:%S'))"; }

step "0. pre-flight: environment of this machine"
[ -f "$QUEUE" ] || fail "$QUEUE missing (wrong branch?)"
[ -f "$F/README.md" ] || fail "$F/README.md missing: the final runs are not registered on this branch"
[ -f "$F/PLAN.json" ] || fail "$F/PLAN.json missing: the plan is not built and committed yet (README P8)"
command -v git >/dev/null || fail "git not found"
command -v flock >/dev/null || fail "flock not found"
# flwr of the same environment as $PY (the lean runs, the gates and the Flower runs use one library build)
PY_BIN=$("$PY" -c 'import os, sys; print(os.path.dirname(sys.executable))') || fail "$PY does not run"
export PATH="$PY_BIN:$PATH"
command -v flwr >/dev/null || fail "flwr not found next to $PY ($PY_BIN)"
"$PY" -c "import flwr, ray, torch, numpy, pandas, scipy, wandb" 2>/dev/null \
  || fail "flwr / ray / torch / numpy / pandas / scipy / wandb not importable with $PY"
"$PY" -c "import sys, wandb; sys.exit(0 if wandb.api.api_key else 1)" 2>/dev/null \
  || fail "W&B is not logged in on this machine (wandb login): the fourth gate and the final runs log to W&B"
PYTHONPATH=scripts/foundation "$PY" -c "from fedrec_foundation.v2.bundle import load_bundle_v2; load_bundle_v2()" \
  || fail "the pinned protocol v2 bundle does not load (data/derived_v2)"
mkdir -p "$F/runs" || fail "cannot create $F/runs"
exec 9>"$F/runs/.lock"
flock -n 9 || fail "another instance of this wrapper is running on $F/runs"
"$PY" -c "import sys, torch, numpy, pandas, flwr, ray; print('[final] host=%s python=%s (%s) torch=%s numpy=%s pandas=%s flwr=%s ray=%s' % (__import__('socket').gethostname(), sys.executable, sys.version.split()[0], torch.__version__, numpy.__version__, pandas.__version__, flwr.__version__, ray.__version__))"
echo "[final] archive root: $ARCHIVE_ROOT"

step "0-10. the queue (checks, gates, fifteen items, per-user tables)"
"$PY" "$QUEUE" run --archive-root "$ARCHIVE_ROOT"
STATUS=$?
case "$STATUS" in
  0) echo "[final] [OK] queue finished or nothing left to do $(date '+%Y-%m-%d %H:%M:%S'). On the laptop: git pull (merge, never rebase)." ;;
  2) echo "[final] [CHECK] the queue runner crashed (its traceback is in $F/runs/queue_crash.log, not shown); nothing was classified by the crash; find the cause before starting again" ;;
  1) echo "[final] [CHECK] the queue stopped at an item (see the line above and runs/<configuration>/seed<S>/wrapper.log); record the cause in README section 15 before starting again" ;;
  3) echo "[final] [CHECK] refused at step 0, nothing was run (see the line above)" ;;
  *) echo "[final] [CHECK] the queue ended with status $STATUS; start the same command again to continue" ;;
esac
exit "$STATUS"
