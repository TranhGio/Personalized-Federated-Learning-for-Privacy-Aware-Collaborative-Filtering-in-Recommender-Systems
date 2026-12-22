# Federated v2 — protocol v2 for the four methods as one Flower app

> Thin transport. The protocol is `scripts/foundation/fedrec_foundation/v2/` (server loop, aggregation,
> ranking, bundle); each method is its module's `v2_method.py`. This app only packs the loop's calls
> into Flower messages and keeps each client's private state on disk.

**Role in thesis**: the final runs of the clean retraining campaign (4 methods x 3 seeds) run here; the
lean runner (`python -m fedrec_foundation.v2.lean_run`) runs the same code in one process for tuning.

## Run

```bash
flwr run . --run-config 'method="personalized" run-seed=42'
flwr run . --run-config 'method="adaptive" run-seed=42 targets="both" save-states="all" hparams="local_epochs=5 lr=0.05"'
# `flwr run` exits 0 even when the app fails: success = results.json exists with "status": "ok".
```

## Gotchas

- `targets = "valid"` is the default: test lists are not scored. `targets="both"` only for registered final runs.
- Private states: `federated-v2/.private_state/<run_id>/user_<u>.pt` (git-ignored; about 0.8 MB per user for
  Adaptive, 4.8 GB per run). Override with `FEDREC_V2_PRIVATE_DIR`. Results: `results/federated_v2/<method>/<run_id>/`.
- A reply with an error, a missing reply (also after `message-timeout`) or a duplicate aborts the run; nothing is
  aggregated over a partial round. A client whose stored private state is missing (or present when it should not
  be) refuses to work: a deleted state directory aborts the run instead of becoming a silent cold start.
- `save-states` saves the GLOBAL state per round; the private states are never copied, they stay in the directory
  above (its path is in `results.json` under `transport`). Nothing deletes old runs' private states.
- The client pool is capped at 8 processes (`options.backend.init-args.num-cpus`); the server is the bottleneck, and
  the lean runner is faster on one core. Final runs use Flower with a lean cross-check of the per-user table.
- One torch thread per process (`torch-threads = 1`): results differ in the last bits between thread counts.
- The bundle is pinned (`EXPECTED_CONTRACT_SHA256`); `unpinned=true` exists for tests only.
- Equivalence with the lean runner: `python scripts/thesis/v2_equivalence_gate.py --out <dir>`.
- A method may signal a diverged local training (`fedrec_foundation.v2.method.NonFiniteTraining`). The lean runner
  ends such a run as `invalid_nonfinite`; over Flower the client's error aborts the run (a selected configuration
  never diverges, so the final runs are not affected).
- W&B: off by default (tests, gates, tuning). `wandb-enabled=true` logs the training loss and the in-loop scores per
  round to the project `federated-cf-protocol-v2` and ends with an `[OK]` / `[CHECK]` alert; a W&B failure after the
  start is printed and ignored, and logging never changes a result (tested: identical per-user table on and off).
- No test-item score is shown by W&B, the alert or the console, also when `targets="both"`: the numbers are in
  `results.json` / `per_user.csv` only and are read by the registered analysis once every final run is classified.
