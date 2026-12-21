#!/usr/bin/env bash
# Phase 0 of the clean retraining campaign: do the saved models of the cited BPR runs show a
# collapsed item table? Design: docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md
# (Section 8, Phase 0). Read-only, CPU, NO federation, NO cache access; a few seconds.
#
# What it tests: the diagnosis that optimizer-level weight decay, with a fresh Adam at every client
# participation, pulled every item row toward zero and FedAvg collapsed the item table in the cited
# Baseline and Adaptive runs (shown at unit level on the laptop; here on the real checkpoints).
#
# Prediction, fixed before this check (laptop simulation, not citable): item_embeddings.weight
# (3706 x 64) has mean |w| about 0.0005 against an initial scale of 0.0199, i.e. a ratio of
# about 0.025.
# Reading rule, fixed before this check, per run, on item_embeddings.weight of global_state_best.pt:
#   ratio_to_xavier <= 0.25  -> COLLAPSED     (the diagnosis holds for this run)
#   ratio_to_xavier >= 0.50  -> NOT COLLAPSED (the diagnosis does not hold for this run)
#   in between               -> INTERMEDIATE  (look at the row-norm quantiles before concluding)
# Gate: COLLAPSED for baseline e81518 AND adaptive 869730 -> the campaign may be registered and run.
# Anything else -> stop; nothing of the campaign is registered or run on the GPU until understood.
#
# Inputs that exist only on this machine: results/federated/<module>/<run_id>/global_state_{best,last}.pt
#   baseline     20260725-093704-e81518   (cited)
#   adaptive     20260613-152226-869730   (cited)
#   personalized 20260610-064423-f18e64   (cited; inspected only if it saved a global state)
# Mirrors no training run and changes no knob: this is an inspection of existing files.
# Writes only <run>/phase0/global_state_scale_{best,last}.json, then commits and pushes those files.
# Pre-flight on the laptop 2026-12-15: tool tests 4 passed, wrapper syntax checked, wrapper aborts
# cleanly when the checkpoints are absent. Expected wall-clock here: under one minute.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
PY=/home/bes/miniconda3/bin/python3; [ -x "$PY" ] || PY=python3

TOOL=scripts/thesis/inspect_global_state.py
REQUIRED_RUNS="baseline/20260725-093704-e81518 adaptive/20260613-152226-869730"
OPTIONAL_RUNS="personalized/20260610-064423-f18e64"

fail() { echo "[phase0] ABORT: $*" >&2; exit 1; }
step() { echo; echo "[phase0] == $* ($(date '+%Y-%m-%d %H:%M:%S'))"; }

step "0. pre-flight"
[ -f "$TOOL" ] || fail "$TOOL missing (wrong branch?)"
"$PY" -c "import torch" 2>/dev/null || fail "torch not importable with $PY"
for run in $REQUIRED_RUNS; do
  [ -f "results/federated/$run/global_state_best.pt" ] \
    || fail "results/federated/$run/global_state_best.pt missing"
done
for run in $REQUIRED_RUNS $OPTIONAL_RUNS; do
  if ls "results/federated/$run/phase0/"*.json >/dev/null 2>&1; then
    fail "outputs already exist in results/federated/$run/phase0 — never overwritten; move them aside first"
  fi
done
echo "[phase0] ok: python=$PY, code=$(git rev-parse --short HEAD)"

step "1. inspect the saved global states"
OUTPUTS=""
for run in $REQUIRED_RUNS $OPTIONAL_RUNS; do
  for which in best last; do
    state="results/federated/$run/global_state_${which}.pt"
    if [ ! -f "$state" ]; then
      echo "[phase0] absent, skipped: $state"
      continue
    fi
    out="results/federated/$run/phase0/global_state_scale_${which}.json"
    mkdir -p "$(dirname "$out")"
    "$PY" "$TOOL" "$state" --json "$out" || fail "inspection failed for $state (exit $?)"
    OUTPUTS="$OUTPUTS $out"
  done
done

step "2. reading by the rule in the header (item_embeddings.weight)"
"$PY" - $OUTPUTS <<'PY' || fail "could not read the summaries"
import json, sys

def reading(ratio):
    if ratio <= 0.25:
        return "COLLAPSED"
    if ratio >= 0.50:
        return "NOT COLLAPSED"
    return "INTERMEDIATE"

gate = {}
for path in sys.argv[1:]:
    summary = json.load(open(path))
    rows = {row["name"]: row for row in summary["tensors"]}
    row = rows.get("item_embeddings.weight")
    if row is None or "ratio_to_xavier" not in row:
        print(f"[phase0] {path}: no item_embeddings.weight table -> not read")
        continue
    verdict = reading(row["ratio_to_xavier"])
    print(f"[phase0] {path}: mean|w|={row['mean_abs']:.6f} initial={row['xavier_mean_abs']:.6f} "
          f"ratio={row['ratio_to_xavier']:.4f} -> {verdict}")
    if path.endswith("_best.json") and ("/baseline/" in path or "/adaptive/" in path):
        gate[path] = verdict
ok = len(gate) == 2 and all(v == "COLLAPSED" for v in gate.values())
print(f"[phase0] GATE: {'PASSED - diagnosis confirmed on both cited checkpoints' if ok else 'NOT PASSED - stop and look'}")
PY

step "3. record the small summary files (no .pt) and push"
git add $OUTPUTS || fail "git add failed"
git commit -q -m "chore(results): Phase 0 — scale of the saved global states of the cited BPR runs" \
  || fail "git commit failed (nothing staged?)"
git push -q || fail "git push failed — push manually from this checkout"
echo "[phase0] pushed. On the laptop: git pull."
echo "[phase0] DONE $(date '+%Y-%m-%d %H:%M:%S')"
