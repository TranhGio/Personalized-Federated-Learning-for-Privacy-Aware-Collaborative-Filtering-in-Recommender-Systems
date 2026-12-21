# Protocol v2 runner (server loop, four methods, lean transport) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One implementation of protocol v2 that trains and scores the four methods in one process, with every random draw derived from the run seed, and writes the per-user table, the per-round global states and a results file.

**Architecture:** `fedrec_foundation.v2` gets the server loop, the aggregation rules, the seeding helpers and a transport interface with an in-process implementation. Each of the four modules gets one new file `v2_method.py` that implements the method interface by calling the module's own model classes and training functions. The existing Flower apps are not touched. The Flower transport and the equivalence gate are the next plan and plug into the same interface.

**Tech Stack:** Python 3.9 syntax, PyTorch, NumPy, pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md` — Section 6 (rows Reported number, Selection, Seeds, Client sampling; "Fixed for all runs"; "Initial user vectors"; "As built"), Section 8 Phase 1 items 3–5 and Phase 2 ("How this is built").

## Global Constraints

- Pre-3.10 type hints; NumPy docstrings on public functions; `@dataclass` configs with `__post_init__` validation.
- No commits unless the author asks. Legacy `client_app.py` / `server_app.py` / `task.py` / `models/` of the four modules and `IJCAI-23-PFedRec/` are not modified.
- Protocol constants: N = 6,040 users of the bundle, C = 0.1 (604 clients per round), R = 100; client sampling `server_rng(run_seed).sample(range(N), K)` exactly as the legacy servers (the same clients per round as the thesis runs for the same seed).
- Reported number: all users at the last round, each with the private state it holds then (a user never sampled has its initial private state). No best round, no restore, no final extra epoch.
- Training negatives exclude the user's TRAINING items only. Proximal coefficient 0. `weight-decay` 0. Adaptive: per-user learnable alpha off, item perturbation off, contrastive coefficient 0, prototype momentum 0.9, dual model, concat fusion, hierarchical-conditional alpha with the values of the module's `pyproject.toml`.
- Initial user vector of user `u` for the three BPR methods: one draw per `(run_seed, u)`, uniform in `[-b, b]` with `b = sqrt(6 / (6040 + dim))`; identical in the three methods. Initial item table and item bias: one draw per `run_seed`, identical in the three BPR methods (`b = sqrt(6 / (num_items + dim))`, bias normal with std 0.01).
- Scores passed to `rank_of_target` are taken before any squashing. A non-finite score never aborts silently and is never skipped: the run is marked `invalid_nonfinite` with the list of users.
- Every aggregation iterates clients in ascending user index and accumulates in float64, so the result does not depend on the order in which replies arrive.
- Module tests: `cd <module> && FEDREC_SKIP_SLOW=1 PYTHONPATH=<repo>/scripts/foundation:<repo>/<module> python -m pytest tests/<file> -q -p no:cacheprovider`; foundation tests from `scripts/foundation`.
- Laptop numbers are never cited.

## Review Focus

1. A user that is never sampled is scored with its seeded initial private state, and that state is the same one it would have started training from.
2. Two runs with the same seed give identical per-user tables and global states; a different seed changes them; the evaluation lists do not change.
3. The baseline's sparse own-row upload aggregates to exactly what averaging full user tables gives.
4. The row-wise rule leaves a row that no client changed bit-identical, and never applies to a user table.
5. A method's client participation equals the module's own training function on the same inputs and draws (no silent re-implementation of training).

---

### Task 1: Seeding helpers

**Files:** Create `scripts/foundation/fedrec_foundation/v2/seeding.py`; Test `scripts/foundation/tests/test_v2_seeding.py`

**Interfaces — produces:**
- `initial_user_vector(run_seed: int, user: int, dim: int, num_users: int) -> torch.Tensor` (shape `(dim,)`, float32; generator `torch_gen(run_seed, user, -1, "model_init")`, first draw).
- `initial_user_bias(run_seed: int, user: int) -> torch.Tensor` (shape `(1,)`; same generator recreated, a draw AFTER `dim` uniform draws is not needed: use a second generator `torch_gen(run_seed, user, -2, "model_init")`, normal std 0.01).
- `initial_item_tables(run_seed: int, num_items: int, dim: int) -> Tuple[torch.Tensor, torch.Tensor]` (table `(num_items, dim)` uniform Xavier bound, bias `(num_items, 1)` normal std 0.01; generator `torch_gen(run_seed, -1, -1, "model_init")`, table first).
- `seed_torch(run_seed: int, user: int, round_num: int) -> int`: `torch.manual_seed` with a seed derived from `np_rng(run_seed, user, round_num, "model_init")`; returns the seed. Used before building a private network and before a client's training (dropout, any unseeded shuffle inside a module's training function).
- `class SeededBatches`: `__init__(self, user: int, items: np.ndarray, batch_size: int, rng: np.random.Generator)`; iterating yields dict batches `{"user": LongTensor, "item": LongTensor}` over a NEW permutation of `items` at every iteration (one permutation per epoch, all from `rng`); `__len__` = number of batches; attribute `dataset_size`.

- [ ] **Step 1: failing tests** — same `(seed, user)` gives the same vector, another user or seed another; all entries within the bound for `(6040, 64)` (0.0314) and the bias scale near 0.01 over 2,000 users; item tables reproducible and within `sqrt(6 / (3706 + 64))`; `SeededBatches` covers every item exactly once per iteration, differs between two iterations, and two objects built from equal generators yield equal sequences; `seed_torch` makes `torch.rand(3)` reproducible.
- [ ] **Step 2: run** — import error. **Step 3: implement. Step 4: run** — all pass.

### Task 2: Aggregation rules

**Files:** Create `scripts/foundation/fedrec_foundation/v2/aggregate.py`; Test `scripts/foundation/tests/test_v2_aggregate.py`

**Interfaces — produces:**
- `client_weights(num_examples: Sequence[int], policy: str) -> np.ndarray`: `"uniform"` → equal, `"num_positives"` → proportional to `num_examples`; float64, sums to 1; `ValueError` on another policy or a non-positive total.
- `aggregate_mean(updates: Sequence[torch.Tensor], weights: np.ndarray) -> torch.Tensor`: weighted mean, float64 accumulation, result in the dtype of the inputs.
- `aggregate_rowwise(old: torch.Tensor, updates: Sequence[torch.Tensor], weights: np.ndarray) -> torch.Tensor`: for each row (first dimension), the weighted mean over the clients whose row differs from `old` (weights renormalised over them); a row no client changed is `old`'s row, bit-identical.
- `aggregate_own_rows(old: torch.Tensor, rows: Sequence[Tuple[int, torch.Tensor]], weights: np.ndarray) -> torch.Tensor`: the plain weighted mean of full tables in which client `k` changed only row `rows[k][0]`: `new[u] = old[u] + w_k * (row_k - old[u])`; two clients with the same row index add up.

- [ ] **Step 1: failing tests** — weights for both policies and the error cases; `aggregate_mean` against a hand computation; row-wise: a row changed by one client equals that client's row exactly, a row changed by two equals their renormalised weighted mean, untouched rows `torch.equal` to `old`; `aggregate_own_rows` equals `aggregate_mean` of explicitly built full tables (`allclose`, atol 1e-7) for 5 clients on a `(12, 4)` table, including two clients sharing a row; permuting the client order with the weights leaves all three results unchanged.
- [ ] **Step 2–4** as Task 1.

### Task 3: Method interface, transport interface, in-process transport

**Files:** Create `scripts/foundation/fedrec_foundation/v2/method.py`, `scripts/foundation/fedrec_foundation/v2/transport.py`; Test `scripts/foundation/tests/test_v2_transport.py` (uses a toy method defined in `scripts/foundation/tests/v2_toy_method.py`)

**Interfaces — produces:**
- `State = Dict[str, torch.Tensor]`.
- `@dataclass FitResult`: `user: int`, `global_update: State` (full tensors of the keys the client may change anywhere), `own_rows: Dict[str, torch.Tensor]` (for tables where the client can change only its own row: key → that row), `private_state: State`, `num_examples: int`, `train_loss: float`, `uploads: Dict[str, np.ndarray]` (method-specific, e.g. the user prototype).
- `class Method(ABC)` with attributes `name: str`, `item_side_keys: Tuple[str, ...]`, `own_row_keys: Tuple[str, ...]`, and methods
  `initial_global(self, run_seed: int) -> State`,
  `initial_server_state(self) -> Dict[str, np.ndarray]`,
  `initial_private(self, run_seed: int, user: int) -> State`,
  `client_fit(self, global_state: State, private_state: State, server_state: Dict[str, np.ndarray], user: int, train_items: np.ndarray, run_seed: int, round_num: int, is_first_participation: bool) -> FitResult`,
  `client_scores(self, global_state: State, private_state: State, server_state: Dict[str, np.ndarray], user: int, candidates: np.ndarray) -> np.ndarray`,
  `update_server_state(self, server_state: Dict[str, np.ndarray], results: Sequence[FitResult], weights: np.ndarray) -> Dict[str, np.ndarray]` (default: unchanged).
- `class Transport(ABC)`: `fit(self, users: Sequence[int], global_state: State, server_state, run_seed: int, round_num: int) -> List[FitResult]` (returned in ascending user order) and `score(self, users: Sequence[int], global_state: State, server_state, targets: str) -> Dict[int, np.ndarray]` with `targets` in `("valid", "test")`.
- `class InProcessTransport(Transport)`: `__init__(self, method: Method, bundle: BundleV2, run_seed: int)`; private states kept in a dict; a user without a stored state gets `method.initial_private(run_seed, user)` (for scoring it is NOT stored); `participated: Set[int]`.

- [ ] **Step 1: failing tests** (toy method: global = one `(num_items, 2)` table and a scalar; private = a 2-vector; fit adds 1 to the rows of the user's train items and to the private vector) — fit returns results in ascending user order whatever the input order; the private state of a user persists across two fits and `is_first_participation` is True only the first time; scoring a never-fitted user uses `initial_private` and stores nothing; scoring uses the candidate list of the requested target from the bundle.
- [ ] **Step 2–4** as Task 1.

### Task 4: Server loop and outputs

**Files:** Create `scripts/foundation/fedrec_foundation/v2/server.py`; Test `scripts/foundation/tests/test_v2_server.py`

**Interfaces — produces:**
- `@dataclass RunConfig`: `method: str`, `run_seed: int`, `num_rounds: int = 100`, `fraction_train: float = 0.1`, `eval_every: int = 5`, `weight_policy: str = "num_positives"`, `item_aggregation: str = "mean"` (`"mean"` | `"rowwise"`), `save_states: str = "all"` (`"all"` | `"last"` | `"none"`), `hparams: Dict[str, float]`; `__post_init__` validates ranges and choices (`1 <= eval_every <= 5`).
- `run_protocol_v2(method: Method, transport: Transport, bundle: BundleV2, config: RunConfig, out_dir: Path) -> Dict[str, object]`.

Loop: `sampler = server_rng(run_seed)`; `K = max(1, int(N * fraction_train))`; per round `selected = sampler.sample(range(N), K)` (recorded as drawn), fit, weights from `num_examples`, per key: `own_row_keys` → `aggregate_own_rows`, `item_side_keys` with `item_aggregation == "rowwise"` → `aggregate_rowwise`, every other key → `aggregate_mean`; then `update_server_state`; at rounds `eval_every, 2*eval_every, ...` and at the last round, in-loop scores of that round's clients on both targets (mean HR@10 / NDCG@10 recorded with the round); `save_states`. After the last round: scores of ALL users on both targets → `per_user_frame` → `write_per_user_csv(out_dir / "per_user.csv", frame, contract)`.

Files in `out_dir`: `results.json` (`schema_version`, `status` = `"ok"` | `"invalid_nonfinite"`, `config`, `bundle_contract`, `git_commit`, `selected_clients_per_round`, `train_loss_per_round`, `in_loop` rows, `summary` = `summarise(frame)`, `never_sampled_users`, `nonfinite_users`), `per_user.csv` + sidecar, `global_state_round_XXX.pt`. With a non-finite score: the user's rank is not computed, the user is listed, `status` is `invalid_nonfinite`, `per_user.csv` is NOT written, the states are still saved, and the function returns normally (the caller decides the exit code). `out_dir` must not already hold a `results.json` (`FileExistsError`).

- [ ] **Step 1: failing tests** (toy method, synthetic bundle of 40 users, `fraction_train=0.25`, 4 rounds, `eval_every=2`): selected clients equal `server_rng(seed).sample` replayed; two runs with one seed give byte-identical `per_user.csv` and equal final states, another seed gives other selections; in-loop rows exist for rounds 2 and 4; `never_sampled_users` are scored with the initial private state (toy scores make this checkable); `save_states="last"` writes one state file, `"all"` four; `item_aggregation="rowwise"` is applied to `item_side_keys` only (a toy own-row key is aggregated by `aggregate_own_rows` under both settings); a toy method that returns NaN for one user gives `status == "invalid_nonfinite"`, that user in `nonfinite_users`, no `per_user.csv`; an existing `results.json` raises.
- [ ] **Step 2–4** as Task 1.

### Task 5: Personalized method

**Files:** Create `federated-personalized-cf/federated_personalized_cf/v2_method.py`; Test `federated-personalized-cf/tests/test_v2_method.py`

**Interfaces — produces:** `class PersonalizedMethod(Method)`, `__init__(self, num_users: int, num_items: int, embedding_dim: int = 64, dropout: float = 0.1, local_epochs: int = 1, lr: float = 0.005, batch_size: int = 256, num_negatives: int = 1, device: str = "cpu")`; `name = "personalized"`; global keys `item_embeddings.weight`, `item_bias.weight`, `global_bias` (item-side: the first two); private keys `local_user_row`, `local_user_bias`; `own_row_keys = ()`.

`client_fit`: `seed_torch(run_seed, user, round_num)`; build the module's single-row `BPRMF`; load global and private state; `train_bpr_mf(model, SeededBatches(...), local_epochs, lr, device, weight_decay=0.0, num_negatives=..., proximal_mu=0.0, run_seed=run_seed, user_idx=user, round_num=round_num, exclude_items=train_items, rng=np_rng(run_seed, user, round_num, "train_neg"))`; `num_examples = len(train_items)`. `client_scores`: bias + dot product through the module's own scoring in eval mode.

- [ ] **Step 1: failing tests** — `initial_private` equals `seeding.initial_user_vector` / zeros for the bias; `initial_global` equals `seeding.initial_item_tables` and a zero `global_bias`; trust test: `client_fit` output equals a direct call of the module's `train_bpr_mf` on a model prepared by hand with the same seeds (all tensors `torch.equal`); only the rows of the positives and the drawn negatives change in the item table; the validation and the test item can be drawn as negatives (over 200 rounds of draws for a user with few items, at least one draw hits one of them; with the legacy exclusion it never would); scores equal `model.predict` on the candidates and change when the private row changes.
- [ ] **Step 2–4** as Task 1.

### Task 6: Baseline method

**Files:** Create `federated-baseline-cf/federated_baseline_cf/v2_method.py`; Test `federated-baseline-cf/tests/test_v2_method.py`

**Interfaces — produces:** `class BaselineMethod(Method)` with the constructor of Task 5; `name = "baseline"`; global keys `user_embeddings.weight`, `user_bias.weight`, `item_embeddings.weight`, `item_bias.weight`, `global_bias`; `own_row_keys = ("user_embeddings.weight", "user_bias.weight")`; `item_side_keys` = the two item tables; no private state (`initial_private` returns `{}`).

`initial_global`: user table row `u` = `initial_user_vector(run_seed, u, ...)` and `initial_user_bias(run_seed, u)` for every user (the same vectors as the private rows of the other BPR methods); item tables from `initial_item_tables`. `client_fit` calls the module's `train_bpr_mf` on the full model and returns the two item tables and `global_bias` in `global_update` and the client's own user row and bias in `own_rows`.

- [ ] **Step 1: failing tests** — row `u` of the initial user table equals `PersonalizedMethod.initial_private(seed, u)` (import through a path bootstrap) and the item tables equal Task 5's; trust test against the module's `train_bpr_mf`; no user row but the client's own differs after fit; aggregating two clients' `own_rows` with `aggregate_own_rows` equals `aggregate_mean` of the two full user tables.
- [ ] **Step 2–4** as Task 1.

### Task 7: PFedRec method

**Files:** Create `federated-pfedrec/federated_pfedrec/v2_method.py`; Test `federated-pfedrec/tests/test_v2_method.py`

**Interfaces — produces:** `class PFedRecMethod(Method)`, `__init__(self, num_users: int, num_items: int, latent_dim: int = 32, local_epochs: int = 1, lr: float = 0.1, lr_eta: float = 80.0, batch_size: int = 256, num_negatives: int = 4, device: str = "cpu")`; `name = "pfedrec"`; global keys `embedding_item.weight`, `affine_output.bias` (item-side: the first); private key `affine_output.weight`.

`initial_global` / `initial_private`: the module's default initialisation of `PFedRecMLP` under `seed_torch(run_seed, -1, -1)` and `seed_torch(run_seed, user, -1)`. `client_fit`: `seed_torch`, `prepare_user_train_data(user, train_items, num_items=..., num_negatives=..., run_seed=run_seed, round_num=round_num, exclude_items=train_items)`, `train_pfedrec_single_user(...)` with `l2_regularization=0.0`, `proximal_mu=0.0`. `client_scores`: `affine_output(embedding_item(candidates))` before the sigmoid.

- [ ] **Step 1: failing tests** — trust test against the module's two functions; scores are pre-sigmoid (`sigmoid(scores)` equals the model's forward); the private head persists; the training negatives never include a training item and can include the validation or test item.
- [ ] **Step 2–4** as Task 1.

### Task 8: Adaptive method

**Files:** Create `federated-adaptive-personalized-cf/federated_adaptive_personalized_cf/v2_method.py`; Test `federated-adaptive-personalized-cf/tests/test_v2_method.py`

**Interfaces — produces:** `class AdaptiveMethod(Method)`, `__init__(self, num_users: int, num_items: int, user_stats: Dict[int, PerUserStats], embedding_dim: int = 64, mlp_hidden_dims: Sequence[int] = (512, 256, 128), dropout: float = 0.1, local_epochs: int = 1, lr: float = 0.005, batch_size: int = 256, num_negatives: int = 1, prototype_momentum: float = 0.9, device: str = "cpu")`; `name = "adaptive"`; global keys as Task 5; private keys `user_embeddings.weight` `(1, dim)`, `user_bias.weight` `(1, 1)`, every `personal_mlp.*`, `fusion_layer.weight`, `fusion_layer.bias`; server state `{"global_prototype": (dim,) array}` (absent before the first aggregation).

The model is the module's `DualPersonalizedBPRMF` built for ONE user (`num_users=1`, user index 0) with concat fusion. `alpha_of(user) -> float`: `create_alpha_computer(AlphaConfig(...), hc_config=HierarchicalConditionalAlphaConfig(...)).compute_from_stats(stats)` with the module's `pyproject.toml` values and the bundle's v2 statistics. `client_fit` mirrors the legacy client: set global, set private, `set_alpha(alpha)`, `set_global_prototype` if the server state has one, `train_dual_personalized(..., contrastive_lambda=0.0, is_cold_round=is_first_participation, weight_decay=0.0, proximal_mu=0.0, exclude_items=train_items)`, upload `compute_user_prototype(0)`. `update_server_state`: `new = sum(w_k * prototype_k)`; first time `new`, afterwards `0.9 * old + 0.1 * new`. `initial_private`: user row from `initial_user_vector`, user bias from `initial_user_bias`, the private network and fusion layer from the module's initialisation under `seed_torch(run_seed, user, -1)`.

- [ ] **Step 1: failing tests** — the alpha configuration equals the module's `pyproject.toml` values for every `alpha-*` key the legacy client reads; `alpha_of` equals the factory's value on hand-made statistics, and a user with fewer than 20 interactions gets a lower alpha than the same statistics with 40; the initial user row equals the other BPR methods'; trust test against `train_dual_personalized` on a hand-prepared one-user model; first participation trains with alpha 0 and later ones with `alpha_of(user)` (checked through the module's `get_alpha` during training via a recording wrapper of `train_bpr_mf`); the prototype EMA against a hand computation over two rounds; the private state holds no table over all users (largest first dimension among private tensors with a user axis is 1) and the private network has 197,633 parameters at `dim = 64`.
- [ ] **Step 2–4** as Task 1.

### Task 9: Lean runner command

**Files:** Create `scripts/foundation/fedrec_foundation/v2/lean_run.py`; Test `scripts/foundation/tests/test_v2_lean_run.py`

**Interfaces — produces:** `build_method(name: str, bundle: BundleV2, hparams: Dict[str, float], device: str) -> Method` (adds the four module directories to `sys.path` from `repo_root()` and imports the method class by name; `ValueError` on an unknown name or an unknown hyper-parameter); `python -m fedrec_foundation.v2.lean_run --method {baseline,personalized,pfedrec,adaptive} --seed INT --out DIR [--rounds 100] [--fraction-train 0.1] [--eval-every 5] [--weight-policy num_positives] [--item-aggregation mean] [--save-states last] [--device cpu] [--set key=value ...] [--bundle DIR --unpinned]`; exit code 0 for status `ok`, 3 for `invalid_nonfinite`. `main(argv: Optional[Sequence[str]] = None) -> int`.

- [ ] **Step 1: failing tests** (synthetic bundle, `--unpinned`, 2 rounds, `--fraction-train 0.5`, each of the four methods, CPU): exit 0; `results.json` status `ok` with the method name, the seed and the bundle contract; `per_user.csv` covers every user; an unknown `--set` key exits with an error naming it; the same command twice into two directories gives identical `per_user.csv` for each method.
- [ ] **Step 2–4** as Task 1.
- [ ] **Step 5: smoke on the real bundle** (laptop, not cited): each method, seed 7, 2 rounds, `--save-states none`; expected: exit 0 and a wall-clock per round that makes 100 rounds a matter of minutes; record the timings in the ledger.
