# BPR optimizer fix and checkpoint check — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A client's training step in the three BPR modules no longer moves embedding rows the client did not use, and a read-only tool shows whether the saved models of the cited runs carry the effect of the old behaviour.

**Architecture:** One helper in the shared foundation package adds the L2 gradient only where the task gradient is non-zero (row-wise for embedding tables). The three modules build Adam without weight decay and call the helper between `loss.backward()` and `optimizer.step()`. The old behaviour stays reachable behind one flag so that runs made before the fix can be reproduced and re-scored.

**Tech Stack:** Python 3.9 syntax, PyTorch, Flower run-config (TOML), pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md` (Phase 0 and Phase 1 item 1). Protocol v2 (Phase 1 items 2–6) and the lean runner (Phase 2) are separate plans.

## Global Constraints

- Type hints in pre-3.10 syntax (`typing.Dict`, `List`, `Optional`); NumPy-style docstrings on public functions.
- No commits. The author commits on request; each task ends by listing the files it changed.
- Do not touch `IJCAI-23-PFedRec/`, `federated-pfedrec/` (SGD without L2, not affected) or anything under `thesis/`.
- Numbers produced on the laptop are never cited.
- Module tests are run as
  `cd <module> && FEDREC_SKIP_SLOW=1 PYTHONPATH=<repo>/scripts/foundation:<repo>/<module> python -m pytest tests/<file> -q -p no:cacheprovider`
  and foundation tests as `cd scripts/foundation && python -m pytest tests/<file> -q -p no:cacheprovider`.
- State of the suites before this plan: baseline 27 passed / 1 skipped, personalized 39 passed, adaptive 89 passed. No test that passed before may fail after.
- Flag name everywhere: `legacy_dense_weight_decay` (Python), `legacy-dense-weight-decay` (run config), default `False` / `false`.

## Review Focus

1. Several local epochs: a row used in an early step keeps moving through Adam's momentum in later steps (expected); a row never used in the participation stays byte-identical. Pinned in Tasks 2–4 (`epochs=3` test).
2. `weight_decay = 0`: the helper changes no gradient. Pinned in Task 1.
3. A parameter whose task gradient is exactly zero (the scalar `global_bias` under BPR) is not pulled toward zero. Pinned in Task 1.
4. The private dense layers of the adaptive model still receive weight decay. Pinned in Task 4.
5. A run made before the fix is re-scored with the old behaviour: `results.json` without the flag means legacy. Pinned in Task 5.

---

### Task 1: Row-sparse weight decay helper

**Files:**
- Create: `scripts/foundation/fedrec_foundation/sparse_decay.py`
- Test: `scripts/foundation/tests/test_sparse_decay.py`

**Interfaces:**
- Produces: `apply_row_sparse_weight_decay(model: torch.nn.Module, weight_decay: float) -> None`, imported as `from fedrec_foundation.sparse_decay import apply_row_sparse_weight_decay`. Called after `loss.backward()` (and after any gradient mask), before `optimizer.step()`.

Behaviour: raises `ValueError` if `weight_decay < 0`; returns at once if it is `0`. For the weight of every `torch.nn.Embedding` in `model.modules()` that has a gradient: adds `weight_decay * w[row]` to the gradient of each row whose gradient has a non-zero entry, and nothing to the other rows. For every other parameter that has a gradient with a non-zero entry: adds `weight_decay * w` to the whole gradient. Parameters without a gradient are skipped. Runs under `torch.no_grad()`.

- [ ] **Step 1: Write the failing tests**

Toy model: `table = nn.Embedding(6, 3)`, `dense = nn.Linear(3, 1)`, `unused = nn.Parameter(torch.ones(1))`; `forward(idx) = dense(table(idx)).sum() + 0.0 * unused.sum()`; rows used `[1, 4]`, rows not used `[0, 2, 3, 5]`; decay `0.5`.

- `test_only_rows_with_gradient_receive_decay`: after backward + helper, `table.weight.grad[[0,2,3,5]]` equals zeros exactly; `table.weight.grad[[1,4]]` is `allclose` to the saved gradient plus `0.5 * w[[1,4]]`.
- `test_dense_parameters_receive_full_decay`: `dense.weight.grad` and `dense.bias.grad` are `allclose` to saved gradient plus `0.5 * w`.
- `test_parameter_with_zero_gradient_is_not_decayed`: `unused.grad` equals `zeros(1)` exactly.
- `test_parameter_without_gradient_is_skipped`: with `unused.requires_grad_(False)` the call does not raise.
- `test_zero_weight_decay_changes_nothing`: every gradient `torch.equal` to its saved copy.
- `test_negative_weight_decay_raises`: `pytest.raises(ValueError)`.
- `test_fresh_adam_step_leaves_unused_rows_identical`: `Adam(lr=0.1, weight_decay=0.0)`, backward, helper, step → unused rows `torch.equal` to before, used rows not equal.
- `test_dense_adam_weight_decay_moves_every_row`: `Adam(lr=0.1, weight_decay=0.5)` without the helper → all 6 rows changed (documents the defect the helper replaces).

- [ ] **Step 2: Run** `python -m pytest tests/test_sparse_decay.py -q -p no:cacheprovider` in `scripts/foundation` — expected: collection error, `No module named 'fedrec_foundation.sparse_decay'`.
- [ ] **Step 3: Implement** the function as specified.
- [ ] **Step 4: Run** the same command — expected: 8 passed.

### Task 2: Baseline module

**Files:**
- Modify: `federated-baseline-cf/federated_baseline_cf/task.py` (`train_basic_mf` ~130–256, `train_bpr_mf` ~378–557, `train` ~624–702)
- Modify: `federated-baseline-cf/federated_baseline_cf/client_app.py:199-214` (call of `train_fn`)
- Modify: `federated-baseline-cf/federated_baseline_cf/server_app.py:842-853` (`federated_config` of `results.json`)
- Modify: `federated-baseline-cf/pyproject.toml:64`
- Test: `federated-baseline-cf/tests/test_optimizer_row_isolation.py`

**Interfaces:**
- Consumes: `apply_row_sparse_weight_decay` (Task 1).
- Produces: keyword-only `legacy_dense_weight_decay: bool = False` on `train_basic_mf` and `train_bpr_mf`; `train(..., legacy_dense_weight_decay=...)` forwards it; run-config key `legacy-dense-weight-decay`; `results.json["federated_config"]` gains `"weight_decay"` and `"legacy_dense_weight_decay"`.

Change in both train functions: `optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay if legacy_dense_weight_decay else 0.0)`; after `_apply_user_row_grad_mask(model, user_idx)` and before the snapshot, `if not legacy_dense_weight_decay: apply_row_sparse_weight_decay(model, weight_decay)`. The snapshot/restore bracket stays.

- [ ] **Step 1: Write the failing tests**

Fixture values: `BPRMF(num_users=5, num_items=40, embedding_dim=8, dropout=0.0)` after `torch.manual_seed(0)`; client `USER = 2`; positives `[3, 7, 11, 19, 23, 31]`; loader = list of dict batches of size 4 with keys `user`, `item`, `rating` (4.0); `lr=0.05`, `num_negatives=1`, `run_seed=42`, `round_num=1`, `exclude_items=np.asarray(positives)`, `device="cpu"`; strong decay `5.0`. `changed_rows(before, after, key)` = set of row indices where any entry differs.

- `test_weight_decay_moves_only_item_rows_in_the_batches` (parametrised over `item_embeddings.weight`, `item_bias.weight`): changed rows with decay 5.0 equal changed rows with decay 0.0; the positives are a subset; at most 12 rows.
- `test_other_users_rows_do_not_move`: changed rows of `user_embeddings.weight` equal `{2}`; changed rows of `user_bias.weight` are a subset of `{2}`.
- `test_weight_decay_still_acts_on_the_rows_in_the_batches`: positives' rows of `item_embeddings.weight` differ between decay 5.0 and decay 0.0.
- `test_unused_rows_stay_identical_over_several_epochs`: `epochs=3`, same equality of changed-row sets; at most 24 rows.
- `test_legacy_flag_keeps_the_dense_decay`: `legacy_dense_weight_decay=True`, decay 5.0 → 40 of 40 item rows changed.
- `test_basic_mf_moves_only_item_rows_in_the_batches`: `BasicMF(num_users=5, num_items=40, embedding_dim=8)` through `train_basic_mf`: changed rows of `item_embeddings.weight` equal `set(positives)` with decay 5.0.
- `test_train_dispatcher_forwards_the_flag`: `train(model, loader, 1, 0.05, "cpu", model_type="bpr", weight_decay=5.0, user_idx=2, exclude_items=..., legacy_dense_weight_decay=True)` → 40 rows changed.
- `test_run_config_declares_the_flag`: `tomllib` on `pyproject.toml`: `cfg["legacy-dense-weight-decay"] is False`.

- [ ] **Step 2: Run** `tests/test_optimizer_row_isolation.py` — expected: failures (`unexpected keyword argument 'legacy_dense_weight_decay'`, key missing). Before adding the keyword to the tests' helper, the first test also fails on today's code with 40 changed rows against at most 12: run it once without the keyword and record that output.
- [ ] **Step 3: Implement** the changes above; in `client_app.py` pass `legacy_dense_weight_decay=bool(context.run_config.get("legacy-dense-weight-decay", False))`; in `pyproject.toml` add `legacy-dense-weight-decay = false` under `weight-decay` and reword the `weight-decay` comment to "L2 strength, applied to the embedding rows a client uses"; in `server_app.py` add the two keys to `federated_config`.
- [ ] **Step 4: Run** the new file — expected: 9 passed; then the whole `tests/` — expected: 36 passed, 1 skipped.

### Task 3: Personalized module

**Files:**
- Modify: `federated-personalized-cf/federated_personalized_cf/task.py` (`train_basic_mf` ~207–336, `train_bpr_mf` ~338–523, `train` ~526–610)
- Modify: `federated-personalized-cf/federated_personalized_cf/client_app.py:530-548`
- Modify: `federated-personalized-cf/federated_personalized_cf/server_app.py:1033-1044`
- Modify: `federated-personalized-cf/pyproject.toml:64`
- Test: `federated-personalized-cf/tests/test_optimizer_row_isolation.py`

**Interfaces:** as Task 2 (same flag, same keys). The model is the single-row one: `BPRMF(num_users=5, num_items=40, embedding_dim=8, dropout=0.0)`, forward takes item ids only, the private row is the parameter `local_user_row`.

Change: same optimizer line; `if not legacy_dense_weight_decay: apply_row_sparse_weight_decay(model, weight_decay)` between `loss.backward()` and `optimizer.step()`.

- [ ] **Step 1: Write the failing tests** — the Task 2 list without `test_other_users_rows_do_not_move`, plus `test_private_user_row_is_regularised`: `local_user_row` differs between decay 5.0 and decay 0.0. `train_bpr_mf` is called with `run_seed=42, user_idx=2, round_num=1` (they are `None` by default here, and without them the unseeded sampler is used).
- [ ] **Step 2: Run** — expected failures as in Task 2.
- [ ] **Step 3: Implement** (train functions, dispatcher, client app, pyproject, `federated_config`).
- [ ] **Step 4: Run** the new file — expected: 9 passed; whole `tests/` — expected: 48 passed.

### Task 4: Adaptive module

**Files:**
- Modify: `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf/task.py` (`train_basic_mf` ~359–430, `train_bpr_mf` ~441–597, `train_dual_personalized` ~600–680, `train` ~682–745)
- Modify: `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf/client_app.py:703-725`
- Modify: `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf/server_app.py:1447-1458`
- Modify: `federated-adaptive-personalized-cf/pyproject.toml:92`
- Test: `federated-adaptive-personalized-cf/tests/test_optimizer_row_isolation.py`

**Interfaces:** as Task 2; `train_dual_personalized` also takes and forwards the flag.

Model for the tests: `DualPersonalizedBPRMF(num_users=5, num_items=40, embedding_dim=8, mlp_hidden_dims=[8, 4], dropout=0.0, fusion_type="concat")`, then `set_alpha(0.7)` and `set_global_prototype(torch.zeros(8))`, trained through `train_dual_personalized` with `run_seed=42, user_idx=2, round_num=1`.

- [ ] **Step 1: Write the failing tests** — the Task 2 list (dual model in place of BPRMF; `test_other_users_rows_do_not_move` on `user_embeddings.weight`), plus `test_private_dense_layers_still_receive_weight_decay`: at least one `personal_mlp.*` weight tensor differs between decay 5.0 and decay 0.0.
- [ ] **Step 2: Run** — expected failures as in Task 2.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new file — expected: 10 passed; whole `tests/` — expected: 99 passed.

### Task 5: Re-scoring keeps the behaviour a run was trained with

**Files:**
- Modify: `scripts/thesis/reeval.py` (`ReevalConfig` ~140–200, its builder ~318–345, the calibration call ~875–890)
- Test: `scripts/foundation/tests/test_reeval_qu.py` (add one test)

**Interfaces:**
- Consumes: `federated_config["legacy_dense_weight_decay"]`, `federated_config["weight_decay"]` (Tasks 2–4).
- Produces: `ReevalConfig.legacy_dense_weight_decay: bool`; for the BPR family it is `bool(fed_cfg.get("legacy_dense_weight_decay", True))` (a `results.json` without the key was written before the fix), and `weight_decay` is `float(fed_cfg.get("weight_decay", 1e-5))`. For PFedRec the field is `False` and unused. The calibration call passes `legacy_dense_weight_decay=cfg.legacy_dense_weight_decay`.

- [ ] **Step 1: Write the failing test** `test_config_without_flag_is_legacy_and_with_flag_follows_it`: build the config from a `federated_config` without the key → `True`; with `"legacy_dense_weight_decay": False, "weight_decay": 0.001` → `False` and `0.001`. Use the builder function the existing tests of this file use.
- [ ] **Step 2: Run** `python -m pytest tests/test_reeval_qu.py -q -p no:cacheprovider` — expected: the new test fails, the others pass.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_reeval_qu.py tests/test_reeval_pfedrec.py tests/test_gate_stats.py` — expected: all pass.

### Task 6: Checkpoint inspection tool (Phase 0)

**Files:**
- Create: `scripts/thesis/inspect_global_state.py`
- Test: `scripts/foundation/tests/test_inspect_global_state.py`

**Interfaces:**
- Produces: `summarise_state(state: Dict[str, torch.Tensor]) -> List[Dict[str, object]]` (one dict per tensor: `name`, `shape`, `mean_abs`, and for 2-D tensors `row_norm_q05`, `row_norm_q50`, `row_norm_q95`, `xavier_mean_abs` = half the Xavier-uniform bound `sqrt(6 / (rows + cols))`, `ratio_to_xavier` = `mean_abs / xavier_mean_abs`); CLI `python scripts/thesis/inspect_global_state.py <path.pt> [--json <out.json>]` that loads with `torch.load(path, map_location="cpu", weights_only=True)`, prints one line per tensor and writes nothing unless `--json` is given.

- [ ] **Step 1: Write the failing tests**: a state with `item_embeddings.weight` = Xavier-uniform `(3706, 64)` gives `ratio_to_xavier` within `[0.95, 1.05]`; the same tensor divided by 40 gives a ratio within `[0.02, 0.03]`; a 0-D or 1-D tensor yields a row without the row-norm and Xavier keys; the CLI on a temporary file exits 0 and prints the tensor name.
- [ ] **Step 2: Run** — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 4 passed.
- [ ] **Step 5: Hand the author the workstation command** (read-only; no code is edited there):

```bash
python -c "import torch; [print(k, tuple(v.shape), 'mean|w|=%.6f' % v.float().abs().mean().item()) for r in ('baseline/20260725-093704-e81518', 'adaptive/20260613-152226-869730') for k, v in torch.load('results/federated/%s/global_state_best.pt' % r, map_location='cpu', weights_only=True).items()]"
```

Reading: a healthy `item_embeddings.weight` of shape `(3706, 64)` has mean |w| near 0.020 or above; the diagnosis predicts about 0.0005. The result is recorded in `_workspace/G-improvement-recon-20261214/PHASE0_RESULT.md`. Once the campaign branch is on the workstation, the same check is repeated with the tool and `--json`.

### Task 7: Whole-suite check and notes

**Files:**
- Modify: `federated-baseline-cf/claude.md`, `federated-personalized-cf/claude.md`, `federated-adaptive-personalized-cf/claude.md` (one "Gotchas" line each)

- [ ] **Step 1: Run** the three module suites and `scripts/foundation` tests `test_sparse_decay.py test_inspect_global_state.py test_reeval_qu.py test_reeval_pfedrec.py test_gate_stats.py test_rng.py test_split.py test_exclusion.py test_mode.py` — expected: module counts of Tasks 2–4; foundation failures limited to the ones listed as pre-existing in `.claude/skills/thesis-tooling/SKILL.md`.
- [ ] **Step 2: Add the gotcha line** to each module's `claude.md`: "Weight decay is applied only to the embedding rows a client uses (`fedrec_foundation.sparse_decay`). `legacy-dense-weight-decay=true` restores the old optimizer-level decay, which pulled every unused item row toward zero at each participation; all runs before 2026-12-15 were trained with it."
- [ ] **Step 3: Repeat the laptop diagnostic** `_workspace/G-improvement-recon-20261214/wd_micro.py` on the fixed code (decay 1e-5, real model size): expected about 100–250 item rows changed instead of 3,706. Diagnostic only, not cited.
