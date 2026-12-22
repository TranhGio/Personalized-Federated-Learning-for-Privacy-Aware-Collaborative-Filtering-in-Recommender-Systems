# Protocol v2 data bundle, ranking rule and ItemPop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A second derived data bundle with a validation item, clean training-item tables and fixed evaluation lists, one ranking rule shared by every method, and the item-popularity reference computed with it.

**Architecture:** A new subpackage `fedrec_foundation.v2` next to the existing foundation code, which stays untouched. The bundle is built once from `data/ml-1m` and the existing `mapping.json`, written to `data/derived_v2/`, and verified by content hashes at load. Everything that later trains or scores under protocol v2 (lean runner, Flower app, ItemPop) reads this bundle and uses `v2.ranking`.

**Tech Stack:** Python 3.9 syntax, NumPy, pandas, pytest. No torch in this subpackage except through `fedrec_foundation.rng`.

**Spec:** `docs/superpowers/specs/2026-12-15-clean-retraining-campaign-design.md`, Section 6 (rows Split, Training negatives, Evaluation candidates, Popularity reference) and Phase 1 items 2 and 6. The runner, seeding of models, outputs of runs and the Flower side are the next plan.

## Global Constraints

- Type hints in pre-3.10 syntax; NumPy-style docstrings on public functions; `@dataclass` for records.
- No commits; the author commits on request. Existing files of `fedrec_foundation` and `data/derived/` are not modified.
- Test = latest interaction, validation = second-latest, train = the rest, in the existing order (stable sort by `user_idx, timestamp, item_idx`). The test item of every user equals the one in `data/derived/split_manifest.json`.
- Evaluation lists: 99 negatives per user and target, drawn from the items the user never interacted with (train, validation and test items all excluded), from the constant `EVAL_LIST_SEED = 20261215`; they never depend on a run seed, a round or a method.
- Training-item table = train items only. The validation and the test item are NOT in it, so a training sampler that excludes this table can draw them (the clean pool of the spec).
- User groups keep the thesis's definition and membership: `classify_user_group(number of interactions without the test item)`; on ML-1M 809 / 2,322 / 2,909 users.
- Per-user statistics for the adaptive method (`PerUserStats`) come from the v2 train rows only.
- Numbers printed on the laptop are never cited.
- Tests: `cd scripts/foundation && python -m pytest tests/<file> -q -p no:cacheprovider`.

## Review Focus

1. Scores with NaN or infinity must raise, never rank (a comparison with NaN is false, which would rank the target first).
2. Ties: with all scores equal the target's rank is its list position + 1, so a constant model scores HR@10 near 0.10, not 1.
3. A user whose pool of never-seen items is smaller than 99 raises with the user index.
4. Building twice gives identical content hashes; publishing a different bundle over an existing one is refused; a changed file is detected at load.
5. No list contains an item the user interacted with other than its own target (the test list never contains the validation item and the reverse).

---

### Task 1: Split with a validation item

**Files:**
- Create: `scripts/foundation/fedrec_foundation/v2/__init__.py`, `scripts/foundation/fedrec_foundation/v2/split.py`
- Test: `scripts/foundation/tests/test_v2_split.py`

**Interfaces:**
- Consumes: `fedrec_foundation.split.PerUserStats`, `fedrec_foundation.split._compute_genre_entropy`, `fedrec_foundation.user_groups.classify_user_group`, `fedrec_foundation.mapping.CanonicalMapping`.
- Produces:
  - `@dataclass SplitV2` with fields `schema_version: int`, `raw_data_hash: str`, `mapping_sha256: str`, `split_hash: str`, `num_users: int`, `num_items: int`, `num_train: int`, `test_item: np.ndarray` (int32, `(num_users,)`), `valid_item: np.ndarray` (int32), `train_items: np.ndarray` (int32, flat, sorted within a user), `train_indptr: np.ndarray` (int64, `(num_users + 1,)`), `user_group: List[str]`, `train_user_stats: Dict[int, PerUserStats]`; method `train_items_of(self, user_idx: int) -> np.ndarray`.
  - `build_split_v2(ratings_df: pd.DataFrame, mapping: CanonicalMapping, movies_df: pd.DataFrame, mapping_sha256: str, raw_data_hash: str) -> SplitV2`.
  - `compute_split_hash_v2(train_keys, valid_keys, test_keys, mapping_sha256: str, raw_data_hash: str) -> str` (sha256 over `b"v2;"`, the two fingerprints and the three sorted key lists, in the byte layout of `compute_split_hash`).
  - `SPLIT_V2_SCHEMA_VERSION = 1`.

`build_split_v2` raises `ValueError` naming the first user with fewer than 3 interactions. `PerUserStats.user_group` holds the same value as `SplitV2.user_group[u]`.

- [ ] **Step 1: Write the failing tests** (synthetic frame: 3 users; user A rates items 10, 20, 30, 40 at times 1–4; user B rates 10, 30, 40 at times 5, 5, 5; user C rates 20, 10, 40, 30, 50 at times 9, 8, 7, 6, 5):
  - `test_latest_is_test_and_second_latest_is_validation`: A → test 40, valid 30, train {10, 20}; C → test 20, valid 10, train {30, 40, 50} (mapped indices).
  - `test_equal_timestamps_break_ties_by_item_index`: B → test = item with the largest index, valid = the middle one.
  - `test_train_table_holds_neither_validation_nor_test_item`: for every user, `valid_item` and `test_item` not in `train_items_of(u)`; `num_train == 6`; `train_indptr[-1] == 6`; rows sorted.
  - `test_hash_changes_when_validation_item_changes`: swapping two timestamps of A's first three ratings so that the validation item changes gives another `split_hash`; rebuilding unchanged data gives the same hash.
  - `test_user_with_two_interactions_raises`.
  - `test_groups_use_the_count_without_the_test_item`: a synthetic user with 31 interactions is `medium` (30 without the test item), one with 30 is `sparse`.
  - `test_stats_come_from_train_rows`: `train_user_stats[A].n_interactions == 2`.
- [ ] **Step 2: Run** `tests/test_v2_split.py` — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 7 passed.

### Task 2: Fixed evaluation lists

**Files:**
- Create: `scripts/foundation/fedrec_foundation/v2/candidates.py`
- Test: `scripts/foundation/tests/test_v2_candidates.py`

**Interfaces:**
- Consumes: `SplitV2` (Task 1), `fedrec_foundation.rng.np_rng`.
- Produces: `EVAL_LIST_SEED = 20261215`, `NUM_EVAL_NEGATIVES = 99`; `@dataclass EvalLists` with `test_candidates: np.ndarray` (int32, `(num_users, num_negatives + 1)`), `test_pos_index: np.ndarray` (int16), `valid_candidates`, `valid_pos_index`, `seed: int`; `build_eval_lists(split: SplitV2, seed: int = EVAL_LIST_SEED, num_negatives: int = NUM_EVAL_NEGATIVES) -> EvalLists`.

Algorithm per user `u` (this order is part of the contract): `rng = np_rng(seed, u, 0, "eval_neg")`; `pool` = ascending array of items not in train ∪ {valid, test}; `test_neg = rng.choice(pool, num_negatives, replace=False)`; `valid_neg = rng.choice(pool, num_negatives, replace=False)`; `test_pos = int(rng.integers(0, num_negatives + 1))`; `valid_pos = int(rng.integers(0, num_negatives + 1))`; each row is the negatives with the target inserted at its position. `ValueError` naming the user if `len(pool) < num_negatives`.

- [ ] **Step 1: Write the failing tests** (synthetic split with 4 users and 30 items built through `build_split_v2`, `num_negatives=9`):
  - `test_target_sits_at_its_recorded_position`.
  - `test_rows_hold_distinct_items_and_no_seen_item_but_the_target`: 10 distinct items per row; negatives disjoint from train ∪ {valid, test}.
  - `test_lists_are_reproducible_and_depend_on_the_seed`.
  - `test_lists_of_one_user_do_not_depend_on_other_users`: building for a frame without the last user gives the same rows for the others.
  - `test_too_small_pool_raises_with_the_user_index`.
- [ ] **Step 2: Run** — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 5 passed.

### Task 3: Ranking rule and per-user table

**Files:**
- Create: `scripts/foundation/fedrec_foundation/v2/ranking.py`
- Test: `scripts/foundation/tests/test_v2_ranking.py`

**Interfaces:**
- Produces:
  - `rank_of_target(scores: np.ndarray, pos_index: int) -> int`: 1 + number of scores above the target's + number of equal scores at earlier list positions; `ValueError` if any score is not finite or `scores` is not 1-D.
  - `hit_at_k(rank: int, k: int = 10) -> float`; `ndcg_at_k(rank: int, k: int = 10) -> float` (`1 / log2(rank + 1)` if `rank <= k` else 0).
  - `PER_USER_COLUMNS = ("user_idx", "user_group", "valid_rank", "valid_hr10", "valid_ndcg10", "test_rank", "test_hr10", "test_ndcg10")`.
  - `per_user_frame(user_group: Sequence[str], valid_rank: Sequence[int], test_rank: Sequence[int]) -> pd.DataFrame` with exactly those columns, one row per user in index order.
  - `summarise(frame: pd.DataFrame) -> Dict[str, Dict[str, float]]`: keys `overall`, `sparse`, `medium`, `dense`; each maps to `n`, and the means of the four metric columns.

- [ ] **Step 1: Write the failing tests:**
  - `test_rank_counts_higher_scores`: scores `[0.1, 0.9, 0.5, 0.7]`, target at 2 → rank 3.
  - `test_ties_are_broken_by_list_position`: all scores equal, target at 0 → 1, at 3 → 4; scores `[1, 1, 0, 1]`, target at 1 → 2.
  - `test_constant_model_scores_one_tenth`: 100 candidates, constant scores, target positions 0..99 → mean HR@10 == 0.10.
  - `test_non_finite_scores_raise` (NaN and inf).
  - `test_metrics_at_the_cutoff`: rank 10 → HR 1.0, NDCG `1 / log2(11)`; rank 11 → 0.0, 0.0; rank 1 → 1.0, 1.0.
  - `test_per_user_frame_and_summary`: 4 users in two groups; columns equal `PER_USER_COLUMNS`; group means and `n` checked by hand.
- [ ] **Step 2: Run** — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 6 passed.

### Task 4: Bundle on disk, build command

**Files:**
- Create: `scripts/foundation/fedrec_foundation/v2/bundle.py`, `scripts/foundation/fedrec_foundation/v2/build.py`
- Test: `scripts/foundation/tests/test_v2_bundle.py`

**Interfaces:**
- Consumes: Tasks 1–2; `fedrec_foundation.paths.repo_root`, `data_derived`, `ml1m_dir`; `fedrec_foundation.hashing.sha256_file`, `compute_raw_data_hash`; `fedrec_foundation.mapping.load_mapping`; `fedrec_foundation.atomic.atomic_write_json`.
- Produces:
  - `derived_v2_dir() -> Path`: env `FEDREC_FOUNDATION_V2_DATA_DIR` if set, else `repo_root() / "data" / "derived_v2"`.
  - `array_sha256(array: np.ndarray) -> str`: sha256 over `dtype.str`, shape and `tobytes()` of the C-contiguous array.
  - `@dataclass BundleV2` with `split: SplitV2`, `lists: EvalLists`, `index: Dict[str, object]`.
  - `publish_bundle_v2(out_dir: Path, mapping_path: Path, split: SplitV2, lists: EvalLists) -> Dict[str, object]`: writes `mapping.json` (byte copy), `split_v2.npz` (test_item, valid_item, train_items, train_indptr), `split_v2.json` (scalars, hashes, `user_group`, `train_user_stats`), `eval_lists.npz` (four arrays), then `index_v2.json` last. Index keys: `schema_version`, `split_hash`, `raw_data_hash`, `mapping_sha256`, `eval_list_seed`, `num_eval_negatives`, `arrays` (name → `array_sha256`), `split_json_sha256`, `contract_sha256` (sha256 over the sorted `arrays` items, `split_hash`, `mapping_sha256`, `eval_list_seed`). Raises `ValueError` if `index_v2.json` exists with another `contract_sha256`; returns the existing index unchanged if it is the same.
  - `load_bundle_v2(out_dir: Optional[Path] = None, verify: bool = True) -> BundleV2`: `RuntimeError` if a file is missing or, with `verify`, if a recomputed array hash, the mapping sha or the contract hash differs from the index.
  - `python -m fedrec_foundation.v2.build`: builds from `ml1m_dir()` and `data_derived() / "mapping.json"`, checks that every test item equals the one in `data_derived() / "split_manifest.json"` (`RuntimeError` otherwise), publishes to `derived_v2_dir()`, prints the hashes and the group sizes. `main() -> int`.

- [ ] **Step 1: Write the failing tests** (synthetic split and lists, `tmp_path`):
  - `test_publish_then_load_round_trips`: arrays equal, `user_group` and stats equal, index keys present.
  - `test_publishing_the_same_bundle_twice_is_a_no_op` and `test_publishing_a_different_bundle_is_refused`.
  - `test_load_detects_a_changed_array`: rewrite `eval_lists.npz` with one changed entry → `RuntimeError`; `verify=False` loads it.
  - `test_load_reports_a_missing_file`.
  - `test_env_override_selects_the_directory` (monkeypatch).
  - `test_real_bundle_matches_the_thesis_split` (skipped unless `data/ml-1m/ratings.dat` and `data/derived/split_manifest.json` exist; builds into `tmp_path` through `main()` with the env override): 6,040 users, 3,706 items, `num_train == 988129`, test items equal the v1 manifest for all users, group sizes 809 / 2,322 / 2,909, every list row has 100 distinct items.
- [ ] **Step 2: Run** — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 7 passed (the real-data test takes about a minute).

### Task 5: Item-popularity reference

**Files:**
- Create: `scripts/foundation/fedrec_foundation/v2/itempop.py`
- Test: `scripts/foundation/tests/test_v2_itempop.py`

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces: `item_popularity(split: SplitV2) -> np.ndarray` (int64 counts over the train table, `(num_items,)`); `itempop_ranks(split: SplitV2, lists: EvalLists) -> Tuple[np.ndarray, np.ndarray]` (validation ranks, test ranks, through `rank_of_target`); `python -m fedrec_foundation.v2.itempop [--bundle DIR] [--out CSV]`: prints `summarise(...)` and, with `--out`, writes the per-user table. `main(argv: Optional[Sequence[str]] = None) -> int`.

- [ ] **Step 1: Write the failing tests:**
  - `test_popularity_counts_train_rows_only`: on the synthetic split the count of an item that is only ever a validation or test item is 0.
  - `test_ranks_follow_popularity`: a hand-made split and list where the target is the 3rd most popular candidate → rank 3; equal counts → list position decides.
  - `test_cli_writes_the_per_user_table` (synthetic bundle published to `tmp_path`): exit 0, CSV columns equal `PER_USER_COLUMNS`, one row per user.
- [ ] **Step 2: Run** — expected: import error.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — expected: 3 passed.

### Task 6: Build the bundle and check the whole suite

- [ ] **Step 1: Run** `cd scripts/foundation && python -m fedrec_foundation.v2.build` — expected: `data/derived_v2/` with five files, printed group sizes 809 / 2,322 / 2,909; run it a second time — expected: "unchanged" and the same contract hash.
- [ ] **Step 2: Run** `python -m fedrec_foundation.v2.itempop` — expected: a table for validation and test, overall and by group (laptop output, not cited; the cited value is produced with the results package).
- [ ] **Step 3: Run** the whole foundation suite with `FEDREC_SKIP_SLOW=1` — expected: only the four known `test_cross_module_imports[*]` failures; then `git status --short data/derived` — expected: empty.
