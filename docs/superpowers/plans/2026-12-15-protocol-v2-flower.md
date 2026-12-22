# Protocol v2 over Flower and the equivalence gate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The protocol v2 server loop and the four methods run as one Flower app, and a gate shows that this run and the lean runner give the same per-user table.

**Architecture:** A new thin module `federated-v2/` holds a `ServerApp` that calls `fedrec_foundation.v2.server.run_protocol_v2` with a `FlowerTransport`, and a `ClientApp` whose two handlers call the same `Method.client_fit` / `client_scores` as the in-process transport. Private states live on the client side on disk under the run id. Everything that is not message packing stays in `fedrec_foundation.v2` and in the modules' `v2_method.py`. The four legacy Flower apps are not touched.

**Tech Stack:** Python 3.9 syntax, Flower 1.25 Message API (`flwr.app`, `flwr.clientapp`, `flwr.serverapp`; `grid.create_message` / `grid.send_and_receive`, as the legacy apps use them), PyTorch, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`, Section 8 Phase 2 ("How this is built", "Runner as built") and the equivalence gate; Section 9.

## Global Constraints

- Pre-3.10 type hints; NumPy docstrings on public functions; no commits unless the author asks.
- Legacy apps, `IJCAI-23-PFedRec/` and `scripts/remote/*.sh` are not modified.
- The Flower path must compute exactly what the lean path computes: same `Method` objects, same server loop, same seeds; a client is identified by its partition id = user index; a reply with an error, or a missing reply, aborts the run (a silently dropped client would change the aggregation).
- Client processes run with one torch thread; the gate is run at one thread on CPU on one machine.
- Gate criterion: for each of the four methods, the per-user table and the final global state of a short run are identical between the two transports. If they are not bit-identical, the difference is explained before the fallback tolerance of the spec (1e-4 in NDCG@10) is even considered.
- Results of v2 runs go to `results/federated_v2/<method>/<run_id>/` (`run_id` = `YYYYMMDD-HHMMSS-<6 hex>` from `fedrec_foundation.manifest.generate_run_id`); client private states to `federated-v2/.private_state/<run_id>/user_<u>.pt` (git-ignored).
- Laptop numbers are never cited; the laptop's root file system has 1.6 GB free, so gate runs keep `save-states = "none"` and few clients.

## Review Focus

1. A reply with an error, a duplicate reply or a missing client aborts the run with the users named.
2. The first-participation flag and the initial private state of a client that never trained are the same in both transports.
3. Arrays survive the message round trip bit for bit (dtype, shape, values), including 0-d / 1-element tensors and float64 server state.
4. Two Flower runs in sequence with different run ids never read each other's private states.
5. The client process caches (bundle, method object, scoring model) never serve another run's method or hyper-parameters.

---

### Task 1: Round callback in the server loop

**Files:** Modify `scripts/foundation/fedrec_foundation/v2/server.py`; Test `scripts/foundation/tests/test_v2_server.py`

**Interfaces — produces:** `run_protocol_v2(..., on_round: Optional[Callable[[Dict[str, Any]], None]] = None)`; after every round it is called with `{"round", "num_rounds", "train_loss", "in_loop"}` (`in_loop` is that round's row or None). Used for console / W&B logging by the Flower server and for progress by the lean command (`--progress`).

- [ ] **Step 1: failing test** — a recording callback receives `ROUNDS` calls with rounds 1..4 and an `in_loop` row exactly at rounds 2 and 4.
- [ ] **Step 2–4:** run (fails: unexpected keyword), implement, run (passes).

### Task 2: Message packing

**Files:** Create `federated-v2/federated_v2/__init__.py`, `federated-v2/federated_v2/wire.py`; Test `federated-v2/tests/test_wire.py`

**Interfaces — produces** (pure functions, no Flower runtime needed beyond the record classes):
- `pack_state(state: Dict[str, torch.Tensor]) -> ArrayRecord`, `unpack_state(record: ArrayRecord) -> Dict[str, torch.Tensor]`.
- `pack_server_state(state: Dict[str, np.ndarray]) -> ArrayRecord`, `unpack_server_state(record) -> Dict[str, np.ndarray]`.
- `fit_request(global_state, server_state, run_seed, round_num, run_id, method, hparams_json, threads) -> RecordDict` and `read_fit_request(content) -> Tuple[...]`.
- `fit_reply(result: FitResult) -> RecordDict` (records `global_update`, `own_rows`, `uploads`, `metrics` with `user`, `num_examples`, `train_loss`; the private state is NOT sent) and `read_fit_reply(content) -> FitResult` (`private_state = {}`).
- `score_request(global_state, server_state, run_seed, run_id, method, hparams_json, threads, target) -> RecordDict`, `read_score_request`, `score_reply(user, scores) -> RecordDict`, `read_score_reply(content) -> Tuple[int, np.ndarray]`.

- [ ] **Step 1: failing tests** — every pack/unpack pair is the identity: dtypes float32 / float64 / int64, shapes `()`, `(1,)`, `(3, 4)`, an empty dict; a `FitResult` with own rows and uploads round-trips except for the private state; `train_loss` and `num_examples` exact; scores float64 exact including negative zero.
- [ ] **Step 2–4.**

### Task 3: Client side

**Files:** Create `federated-v2/federated_v2/client_logic.py`, `federated-v2/federated_v2/client_app.py`; Test `federated-v2/tests/test_client_logic.py`

**Interfaces — produces:**
- `private_state_dir(run_id: str) -> Path` (`<module>/.private_state/<run_id>`, overridable by env `FEDREC_V2_PRIVATE_DIR`).
- `class ClientRuntime`: process-wide cache keyed by `(method, hparams_json)` holding the bundle and the method object; `get(method: str, hparams_json: str) -> Method`.
- `handle_fit(content: RecordDict, user: int, runtime: ClientRuntime) -> RecordDict`: reads the request, sets `torch.set_num_threads`, loads `user_<u>.pt` if present (`is_first_participation = not present`), else `method.initial_private(run_seed, user)`; `method.client_fit(...)`; writes the new private state atomically; returns `fit_reply`.
- `handle_score(content, user, runtime) -> RecordDict`: same state resolution without writing; `method.client_scores` on the bundle's list for the target.
- `client_app.py`: `app = ClientApp()`; `@app.train()` → `handle_fit`; `@app.evaluate()` → a `discover_only` request is answered with the partition id, otherwise `handle_score`. The user is `int(context.node_config["partition-id"])`.

- [ ] **Step 1: failing tests** (synthetic bundle through `FEDREC_FOUNDATION_V2_DATA_DIR` and an `unpinned` flag in the request; `FEDREC_V2_PRIVATE_DIR` = `tmp_path`): `handle_fit` twice for one user equals two `InProcessTransport.fit` calls (global update, own rows, uploads, loss bit-identical; the second call is not a first participation); `handle_score` for a user that never trained equals the in-process score and writes no file; two run ids do not share private states; a runtime asked for other hyper-parameters builds another method object.
- [ ] **Step 2–4.**

### Task 4: Server side

**Files:** Create `federated-v2/federated_v2/transport.py`, `federated-v2/federated_v2/server_app.py`, `federated-v2/pyproject.toml`, `federated-v2/claude.md`; Modify `.gitignore` (add `federated-v2/.private_state/`); Test `federated-v2/tests/test_transport.py`

**Interfaces — produces:**
- `class FlowerTransport(Transport)`: `__init__(self, grid, node_of_user: Dict[int, int], run_id: str, method: str, hparams_json: str, threads: int, unpinned: bool)`; `fit` / `score` build one message per user, `grid.send_and_receive`, raise `RuntimeError` naming the users on any error reply, missing reply or duplicate; results in ascending user order.
- `discover(grid, expected_users: int) -> Dict[int, int]` (partition id → node id; `RuntimeError` if the set is not exactly `range(expected_users)`).
- `server_app.py`: `@app.main()` reads the run config (`method`, `run-seed`, `num-server-rounds`, `fraction-train`, `eval-every`, `weight-policy` ("" = the method's own), `item-aggregation`, `targets`, `save-states`, `hparams` (a `key=value` list separated by spaces), `torch-threads`, `run-label`, `unpinned`, `wandb-enabled`), builds the method with `build_method`, runs `run_protocol_v2` into `results/federated_v2/<method>/<run_id>/`, logs each round to the console (and W&B if enabled), and sends the end-of-run alert.
- `pyproject.toml`: components, every config key above with its default (`targets = "valid"`, `save-states = "none"`, `torch-threads = 1`), federation `local-simulation` with `options.num-supernodes = 6040` and `options.backend.client-resources.num-cpus = 1`, `num-gpus = 0`.

- [ ] **Step 1: failing tests** with a fake grid that runs `handle_fit` / `handle_score` in process: `FlowerTransport` + `run_protocol_v2` gives the same `per_user.csv` and final state as `InProcessTransport` for the toy-free real methods on the synthetic bundle (all four); an error reply, a dropped reply and a duplicated reply each raise with the user named; `discover` rejects a missing partition; every key the server reads is declared in `pyproject.toml`.
- [ ] **Step 2–4.**

### Task 5: Equivalence gate

**Files:** Create `scripts/thesis/v2_equivalence_gate.py`; Test: the gate itself

**Interfaces — produces:** `python scripts/thesis/v2_equivalence_gate.py --out DIR [--methods ...] [--rounds 3] [--fraction-train 0.02] [--seed 7]`: for each method runs the lean command and `flwr run federated-v2 local-simulation` with the same settings (validation only, one thread, no states), then compares `per_user.csv` byte for byte and the scalar rows of `results.json` (`train_loss_per_round`, `in_loop`, `selected_clients_per_round`); writes `GATE.json` (`{"method": {"identical": bool, "max_abs_ndcg_diff": float, ...}}`) and exits 0 only if every method is identical.

- [ ] **Step 1:** run the gate on the laptop for the four methods (real bundle, 3 rounds, 2% of the users); expected: identical for all four. A difference is investigated with superpowers:systematic-debugging before anything else.
- [ ] **Step 2:** record the outcome in the ledger and in the design document (laptop, a property of the code, not a result).
