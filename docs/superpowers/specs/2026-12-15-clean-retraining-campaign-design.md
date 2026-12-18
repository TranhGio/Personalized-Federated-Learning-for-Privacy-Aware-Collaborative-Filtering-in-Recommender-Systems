# Clean retraining campaign — design

Date: 2026-12-15. Status: the three open questions of the design check were put to the author
with a proposal each; the author answered "continue" without changing a proposal, so the
proposals stand as my calls (Section 12) and the work proceeds to the implementation plan. The
author can still correct any call listed in Section 11.

## 1. Intent and why

The main comparison table of the thesis rests on three BPR-based federated runs (Baseline,
Personalized, Adaptive) that never trained. Diagnostics on the laptop (exploratory, not citable;
scripts and logs in `_workspace/G-improvement-recon-20261214/`) show:

- An item-popularity ranker scores NDCG@10 0.2400 under the thesis protocol. The three BPR runs
  score 0.1882 / 0.2275 / 0.2144, and are below popularity on the same clients in 100 of 100
  rounds each. PFedRec (0.3447) is not affected.
- Cause: the three BPR modules rebuild `optim.Adam(model.parameters(), lr, weight_decay=1e-5)` at
  every participation. Adam's first step normalises the L2 gradient, so every item row the client
  did not touch moves by about one learning rate toward zero. One client step of the baseline
  module's own `train_bpr_mf` changes 3,706 of 3,706 item rows (mean 0.0045 per coordinate against
  an initial scale of 0.020). After FedAvg the item table shrinks about 40 times within 10 rounds
  and the BPR loss stays at ln 2. The modules revert this leak for the user table only.
- Removing the weight decay alone brings the baseline only to popularity level (0.233): with one
  local epoch and Adam at 0.005 a user's vector receives about ten small steps in a whole run.
  With five local epochs, a learning rate of 0.05 and row-wise aggregation the same simulator
  reaches 0.289 at round 40 and is still rising, so a fixed and tuned federated BPR model does
  train within the protocol. (Throwaway simulator; every 2-D tensor aggregated row-wise.)
- The "best round" of each run is an easy client sample, not a better model (rounds 33 and 83 are
  the 2nd and 4th easiest of the 100 samples by their popularity score).

The author chose to retrain rather than only re-word the thesis: there is no near deadline and the
training workstation's GPU is available for about two weeks. The purpose of this campaign is a
main table whose numbers come from models that trained, under a protocol without the known
defects, with seeds, so that the placement question and the test of the adaptive method are
answered on valid runs, whichever way they come out.

## 2. Goals

1. Confirm the diagnosis on the real checkpoints before anything is registered or run on the
   workstation GPU (the check needs the workstation; laptop code work proceeds in parallel, see
   Phase 0).
2. Fix the optimizer defect in the three BPR modules, with a regression test.
3. Introduce protocol v2 (Section 6) next to the current one; old runs stay reproducible.
4. Choose each method's training configuration on a validation item, with the same tuning budget
   for all four methods, registered before the final runs.
5. Final runs: 4 methods x 3 seeds, in Flower on the workstation, with per-user scores saved.
6. A results package (table with seed variation, paired per-user tests, popularity reference)
   that the thesis can be rewritten from.

## 3. Non-goals

- Rewriting thesis chapters. That is a follow-up once results exist. (A short note to the advisor
  now is the author's action, not part of the build.)
- New datasets, a privacy attack, the Flower Deployment Engine, the stale-cost measurements
  (the saved per-round tables make them possible later).
- Changing the architecture of any method. Adaptive keeps the cited design: dual model, concat
  fusion, hierarchical-conditional alpha, prototype momentum 0.9, learnable per-user alpha off.

## 4. Anti-goals (these would make the campaign a failure even if it runs)

- Any choice made on the test item: hyper-parameters, round, grid ranges.
- Unequal tuning effort between methods, or widening a grid after seeing that a method loses.
- Reporting a best round selected on sampled clients.
- Test-item numbers from the laptop entering the thesis at all, or lean-runner numbers entering
  the main table, except under the contingency of Section 9 (lean runner on the workstation,
  seeds 43 and 44 only, labelled). Lean-runner tuning runs (validation item only) are reported
  in an appendix under that label.
- Editing code on the workstation, or touching `IJCAI-23-PFedRec/`.

## 5. Constraints

- Repository rules of `CLAUDE.md`: Python 3.9 typing, NumPy docstrings, `@dataclass` configs with
  validation, per-call seeding, CSV + console + W&B logging, full config in `results.json`,
  branch prefixes, three-machine workflow, one federation at a time on the GPU, heavy files stay
  on the workstation.
- Every number that reaches the thesis comes from a pre-registered experiment and an audited
  table (`fl-thesis-orchestrator`, `experiment-preregistration`, `analyze-results`); runs are
  launched with `train-remote`.
- GPU budget: about 14 days. The four cited runs took 22 / 41 / 15 / 23 wall-clock hours, so
  twelve runs at the old speed are about 300 hours: feasible with little slack. The start of the
  window is not known; it is planned conservatively as counting from 2026-12-15 (Section 9).

## 6. Protocol v2 (my proposals; the author approves or corrects)

A new mode profile (working name `thesis_crossdevice_v2`) and a new derived data bundle with its
own hashes. The existing profile, bundle and results are not modified.

| Element | Current | Protocol v2 | Reason |
|---|---|---|---|
| Split | test = latest; no validation | test = latest, validation = second-latest, train = rest | selection without the test item; same rule as the released PFedRec code, not the same held-out items (see "As built" below) |
| Training negatives | never the user's test item | uniform over items not in the user's train set (validation and test items can be drawn) | removes the declared leak |
| Evaluation candidates | 99 negatives, redrawn per round index | one fixed list per user and target (test, validation), independent of round, method and training seed | every method and seed ranks the same lists; scores are paired |
| Reported number | full population at a best round chosen on sampled clients' test items | full population at the last round R = 100, each client with the private state it holds then; no restore, no final extra epoch | the best round is a sampling artefact; removes the restore mismatch and the calibration asymmetry |
| Selection | none | validation NDCG@10, full population, last round | — |
| Seeds | one run, unseeded init / dropout / data order | every random draw derived from the run seed; tuning seed 7, final seeds 42, 43, 44 | seed variation; tuning seed kept apart from reported seeds |
| Client sampling | 604 of 6,040 per round from the run seed | unchanged (C = 0.1, N = 6,040, R = 100) | protocol identity with the thesis |
| Popularity reference | none | ItemPop on the v2 lists, test and validation | floor for every table |

Fixed for all runs: FedAvg with proximal coefficient 0 (the cited runs applied 0.01 under a FedAvg
label); the contrastive term of Adaptive set to 0 (it is identically zero with one user per
client); the baseline module passes the round index and applies the configured client weights.

Initial user vectors: one distribution for the three BPR methods (Xavier-uniform with the bound
of the 6,040 x 64 table, about 0.031), and the same draw per (run seed, user) in every method, so
that the three methods start from identical user vectors. Today Personalized starts about ten
times larger than the two others, a declared confound. Item tables likewise start identical
across the three methods for a given seed.

**As built on 2026-12-15** (plan `docs/superpowers/plans/2026-12-15-protocol-v2-bundle.md`,
code `scripts/foundation/fedrec_foundation/v2/`, bundle `data/derived_v2/`; reviewed by the
methodology critic, nothing blocking). These are my calls unless marked otherwise.

- The bundle is pinned: contract `84c2ce45c7ddd6ce81af1e30cf9324650ae8a38ec421a6c0e3954fc8658c64dd`
  (`EXPECTED_CONTRACT_SHA256`). Loading any other bundle raises; the build refuses to publish
  another one. It must be committed so that the laptop and the workstation read the same bytes
  (the author's action; nothing is committed yet). Every per-user table is written with the
  contract of the bundle it was scored on, and tables of different bundles are not paired.
- Test items equal the thesis's split for all 6,040 users; 988,129 training rows.
- Ties between equal timestamps are broken by item index, as in the thesis's test split. ML-1M
  has many equal timestamps (the validation item is decided by a tie for about 61% of users), and
  the NCF-lineage rule of the released PFedRec code breaks ties by file order, which would give
  another held-out item for about 2,600 users (the reference code is not checked out on the
  laptop, so this is the critic's reconstruction). The thesis may say "same rule", not "same
  split". The tie-break is systematic: among simultaneous ratings the highest movie id is held
  out (slightly newer, less popular films); it is the same for every method and as in the thesis.
- User groups keep the thesis's membership: `classify(interactions without the test item)`,
  809 / 2,322 / 2,909. The basis is recorded in the bundle. It is a reporting label only.
- The adaptive method's statistics come from the v2 training rows, one interaction fewer than in
  the thesis's runs: its `n < 20` penalty applies to 177 users instead of 86. To be stated in any
  old-against-new comparison.
- Evaluation lists: seed constant 20261215; the test and the validation list of a user are drawn
  independently and share 2.8 negatives on average; neither contains the other's target.
- Ranking rule: ties are resolved by list position and the target sits at a seeded random
  position, so a model that scores all candidates equally reaches HR@10 0.10 (the old evaluators
  put the target first: 1.0). Every method passes scores before any squashing (a float32 sigmoid
  is exactly 1 above a logit of about 17). A non-finite score is an error: the runner saves all
  state before the final evaluation, lists the affected users and marks the run invalid; it never
  skips or substitutes.
- When old and new numbers stand side by side, five differences are stated: fixed lists against
  per-round draws; the tie rule; one training interaction fewer per user; last round against best
  round; clean against leaky training negatives.
- L2 is not used in protocol v2 (`weight-decay = 0` for the three BPR methods, as PFedRec has
  `l2 = 0`): after the optimizer fix the cited strength 1e-5 changes an update by about 0.0003%,
  and a strength that matters would be a further tuning dimension.
- Adaptive in protocol v2: learnable per-user alpha off (as the cited run, which pinned it off
  through its launch wrapper although the module default is on), item perturbation off (its
  regulariser moves private rows outside the batch under a fresh optimizer: the same class of
  defect, left as it is because the feature is not part of the method), contrastive term 0.
- Popularity reference on this bundle (laptop, deterministic, to be re-produced with the results
  package before it is cited): test NDCG@10 0.2397, HR@10 0.4444.

## 7. Approaches considered

| Approach | What | Trade-off |
|---|---|---|
| A. Flower only | fix, then tune and run everything in Flower on the workstation | faithful, but one tuning point costs 15–41 GPU hours; no real tuning fits in two weeks |
| **B. Lean tuning, Flower finals (chosen)** | an in-process runner (no simulation engine) calling the same client and aggregation code tunes on the validation item in minutes per run; the twelve final runs are Flower runs | needs a proof that the lean runner computes the same thing as Flower; finals still use the whole GPU window |
| C. Lean only | everything in the lean runner | fastest, but the thesis reports Flower runs; kept as the contingency of Section 9 |

The author's answers (no near deadline, GPU for two weeks) select B.

## 8. Design

### Phase 0 — confirm on the real checkpoints (gate)

A read-only script prints, for a `global_state_best.pt`, the mean absolute value and row-norm
quantiles of each tensor. Run on the workstation for the Baseline run `e81518` and the Adaptive
run `869730` (the Personalized run `f18e64` saved no global state). Expected if the diagnosis
holds: item embeddings around 5e-4, about 40 times below their initial scale. If the item tables
are healthy, stop: the diagnosis is wrong for the cited runs and nothing is registered or run on
the workstation until it is understood.

The check needs the workstation and the author. Laptop work of Phases 1 and 2 proceeds in
parallel, on a branch that is not merged before the check is recorded: the defect itself is shown
at unit level by the regression test of Phase 1.1 (it fails on the code revision the cited runs
were made with, `weight-decay = 1e-5`), and Phase 0 adds only that the saved models of the cited
runs show its effect.

**Result (2026-12-15, workstation; wrapper `.bug-investigation/run_phase0_global_state_scale.sh`,
which fixed the prediction and the reading rule beforehand; files
`results/federated/<module>/<run>/phase0/global_state_scale_{best,last}.json`, commit `921c722`).
Gate passed: the item table is collapsed in both cited checkpoints.**

| Run | Saved state | `item_embeddings.weight`, mean abs | Ratio to the initial scale 0.019947 | Reading (rule: <= 0.25) |
|---|---|---|---|---|
| Baseline `e81518` | best (round 83) | 0.000431 | 0.0216 | collapsed |
| Baseline `e81518` | last (round 100) | 0.000520 | 0.0260 | collapsed |
| Adaptive `869730` | best (round 83) | 0.001121 | 0.0562 | collapsed |
| Adaptive `869730` | last (round 100) | 0.001604 | 0.0804 | collapsed |

- The prediction (ratio about 0.025, from the laptop simulation of the baseline) is met by the
  Baseline. The Adaptive table is two to three times less shrunk than predicted and still 12 to
  18 times below its initial scale; why it is less shrunk was not examined.
- The item biases shrank likewise: mean abs 0.00047–0.00058 against about 0.008 at
  initialisation (normal, std 0.01).
- The Baseline's user table is at its initial scale (mean abs 0.015691 / 0.015694 against
  0.015676; row-norm quantiles 0.131 / 0.145 / 0.158, those of a freshly initialised table). The
  cited Baseline run therefore had neither a trained item table nor learned user vectors, which
  is what plain averaging of a user table over 604 clients predicts (Phase 2).
- The Personalized run `f18e64` saved no global state and could not be inspected.

### Phase 1 — fixes and protocol v2 (laptop, tests first)

1. **Optimizer.** In the three BPR modules no embedding table receives optimizer-level weight
   decay. L2 regularisation, if used, is a loss term on the rows that appear in the batch.
   Dense layers (the private network of Adaptive) may keep optimizer weight decay. Regression
   test per module: after one client step, every row of every embedding table that is neither the
   client's own user row nor an item in its batch is byte-identical.
2. **Protocol v2** as in Section 6: split with validation item, clean exclusion table, fixed
   candidate lists, new profile, last-round rule, new derived bundle.
3. **Baseline module.** Round index sent to clients; client weights as configured.
4. **Seeding.** Model initialisation, dropout, data order and negatives derived from
   (run seed, user, round, purpose) through the existing RNG module; evaluation lists derived
   from a constant so that they do not change with the run seed.
5. **Outputs of every run.** Per-user test and validation NDCG@10 / HR@10 at round R (CSV);
   in-loop validation and test metrics of the sampled clients at a fixed cadence (the builder
   picks it, at most every 5 rounds); the global state of every round on the workstation;
   `results.json` with the full configuration and seed.
6. **ItemPop scorer** on the v2 lists, with a unit test, feeding the table generator.

### Phase 2 — lean runner and its equivalence gate

One code path: each module exposes the client-side training step, the client-side evaluation and
the server-side aggregation as plain functions; the Flower apps and the lean runner both call
them. The lean runner keeps private state in memory and loops over rounds in one process.

**How this is built (my call, 2026-12-15, after reading the four modules; open to correction
before the runner plan is executed).** The code reading showed that changing the four Flower
apps in place would keep four protocol implementations: each server app is its own loop of
1,000–1,650 lines with its own best-round, restore and calibration logic; the baseline server
never sends the round index; the declared weight policy is applied by no module; the evaluators
rank the target first on ties; every client message builds a model and re-reads the raw ratings;
and the adaptive client stores the full 6,040 x 64 user table once per user. So:

- `fedrec_foundation.v2` gets ONE server loop for protocol v2 (client sampling from the run
  seed, training, aggregation in user order, in-loop evaluation at a fixed cadence, last-round
  full-population evaluation on the validation and test lists, per-round global state, per-user
  table, results file). The loop reaches clients through a small transport interface.
- Each of the four modules gets one new file that defines its method for that loop: initial
  global state, initial private state of a user, one client training participation, the scores
  of a candidate list, and which global tables are item-side. It reuses the module's model
  classes and training functions unchanged. The existing `client_app.py` / `server_app.py` of
  the four modules are not modified, so every old run stays reproducible with the old code path.
- Two transports: in-process (the lean runner; private state in memory) and Flower (one thin
  app whose client calls the same method functions and keeps private state on disk under the
  run id, and whose server runs the same loop over Flower messages).
- The equivalence gate then tests what differs between the two: serialisation, the private-state
  store and message ordering. The protocol code itself is shared.
- A user's private state holds only that user's parameters (for Adaptive: its own user vector
  and bias, its private network and fusion layer), not a table over all users. The network and
  its training are those of the cited design.
- Trust check of the new path against the old one, registered with the tuning: each method's
  client participation under the new path, given the same inputs, random draws and settings as
  the old client, returns the same parameters as the module's own training function.

**Runner as built on 2026-12-15** (plan `docs/superpowers/plans/2026-12-15-protocol-v2-runner.md`;
reviewed, one fix pass, 32 of 32 seeded defects caught by the tests). In-process transport only;
the Flower transport and the equivalence gate are the next plan.

- Command: `python -m fedrec_foundation.v2.lean_run --method {baseline,personalized,pfedrec,adaptive}
  --seed S --out DIR`. Defaults are the safe ones: only the validation lists are scored and written
  (`--targets valid`; `both` is for registered final runs only), no state files, one torch thread,
  CPU, and the method's own client weighting (PFedRec: uniform, as in the paper and the cited run;
  the three BPR methods: by number of training interactions).
- A client participation of each method is bit-identical to its module's own training function on
  the same inputs and draws (tested with default and non-default hyper-parameters, first and later
  participations). Client sampling per round equals the thesis runs for the same seed.
- A result is reproducible for a fixed machine, device, thread count and library build: Adaptive
  and PFedRec differ in the last bits between thread counts, and CPU differs from GPU. Each
  `results.json` records the code revision, whether the tree was clean, a hash of the source files,
  device, threads, library versions and host. The equivalence gate is to be run at one thread.
- Laptop speed at one thread and one local epoch: about 8 / 18 / 15 / 50 minutes per 100 rounds for
  Personalized / Baseline / PFedRec / Adaptive. Adaptive keeps about 4.8 GB of private state.

**Flower transport and equivalence gate, as built on 2026-12-15** (plan
`docs/superpowers/plans/2026-12-15-protocol-v2-flower.md`; new module `federated-v2/`).

- One Flower app for the four methods: its server runs the same loop over Flower messages, its
  client handlers call the same method functions and keep each client's private state on disk under
  the run id. A reply with an error, a missing reply or a duplicate aborts the run.
- Gate (script `scripts/thesis/v2_equivalence_gate.py`; laptop, pinned bundle, seed 38, 3 rounds,
  2% of the clients per round, validation lists, one thread, CPU; 12 users train more than once,
  so stored private states are read and overwritten): for Baseline, Personalized, PFedRec and
  Adaptive the per-user table of the Flower simulation is byte-identical to the lean runner's, the
  hashes of the final global state and of the server state are equal, and the client selections,
  training losses, in-loop scores and summaries are equal. (Two earlier gates at seed 7 also
  passed but contained no repeat participation; this one supersedes them.)
  This is a property of the code on one machine, not an experimental result. The gate is to be
  repeated on the workstation before the first final run.
- Consequence for the schedule: a client message no longer re-reads the ratings or loads a table
  over all users. (Client processes run in parallel, but the server process is the bottleneck: the
  lean runner on one core needed 505 s for the run that took Flower 883 s, by the reviewer's
  measurement; the client pool is therefore capped at 8 processes.) The 3-round gate run of Personalized
  took 21 s of protocol time including the scoring of all 6,040 users, so a 100-round Flower run is
  expected to take minutes to tens of minutes instead of 15-41 hours. The GPU window of Section 9
  is then no longer the binding constraint, and the contingency of taking seeds 43 / 44 from the
  lean runner should not be needed. Measured on the laptop (12 cores, one thread per client): a
  full-length Flower run of Personalized (100 rounds, 604 clients per round, validation lists, one
  local epoch) took 883 s. A second gate with row-wise aggregation, two local epochs and learning
  rate 0.05 also passed for the four methods.

- After the review of the Flower path (no defect that changes numbers; a full-length Personalized run
  was byte-identical between the two transports): a client now refuses to work when its stored
  private state is missing or unexpected, so a deleted state directory aborts a run instead of
  becoming a silent cold start; every exchange has a timeout; run-config values are read with their
  exact type; the gate requires users that trained more than once and compares a hash of the final
  global state. `flwr run` exits 0 even when the app fails: success is `results.json` with status ok.
- Preconditions of the workstation handoff, not built yet: W&B logging and the end-of-run alert for
  the new app; a launch wrapper that runs under a timeout, decides success by the results file and
  commits the small result files; a clean-up or archive step for the clients' private states
  (4.8 GB per Adaptive run); the gate repeated on the workstation; and, as a registered rule, a lean
  cross-check of every final run (byte-identical per-user table on the workstation).

**To declare with the tuning registration.**

- Two exploratory runs were made before any registration, with validation AND test metrics computed
  and seen (Personalized only, seed 7, protocol v2, laptop): the cited settings (validation NDCG@10
  0.2347, test 0.2209) and five local epochs, learning rate 0.05, row-wise aggregation (0.3343 /
  0.3111). ItemPop: 0.2496 / 0.2397. Grid ranges are to be set from validation values only; the
  validation-only default now prevents a repetition.
- Property of the Adaptive method as run, kept: on a first participation with a prototype present
  (any round after the first) training uses alpha 0, the user's own vector takes no part in the
  scores and does not move, and what the client uploads as its prototype is its untrained initial
  vector, which enters the server's average with full weight.
- Differences between the modules' training functions that remain: Personalized applies one dropout
  mask to the user vector per forward call, Baseline and Adaptive one per example; with more than one
  training negative Baseline draws distinct negatives and the two others draw with replacement; all
  three rebuild Adam at every participation.

**Decided by the author on 2026-12-15: option (c)** — both variants are registered, the corrected
initialisation as the primary Adaptive method and the as-cited one as a second row. In the code:
`AdaptiveMethod(fusion_init="sum")` (primary) and `fusion_init="module"` (as cited; the code
default, so that nothing changes unless the variant is named). Both get the same tuning budget.
The question as it was put: the private fusion
layer of the Adaptive model (`nn.Linear(2, 1)` on the CF score and the network's score) is
Xavier-initialised in [-1.41, 1.41] by the module, so about half of the users start with a NEGATIVE
weight on the CF score (50.7% at seed 7, measured by the reviewer; after 6 rounds at learning rate
0.005 the weight had flipped for 5 of 2,809 trained users). Such clients push the shared item table
in the opposite direction. This is the cited method, and this design forbids architecture changes;
an initialisation is arguably not architecture. Options: (a) keep and declare; (b) correct the
initialisation (for instance weights 1 and 1, bias 0, i.e. the sum of the two scores at the start)
and declare the correction; (c) register both as two variants of Adaptive, naming the primary one
beforehand. My recommendation is (c) with the corrected variant as primary: H1 is then tested on
the method without a known initialisation artefact, and the as-cited variant shows what the
artefact costs.

What changes for the thesis text: the four methods are compared under one protocol
implementation, which removes the module differences that Section 6.4 of the thesis has to
declare today (negative draws, candidate lists, client weights, initial scales).

Gate, per method: a short run (a few rounds, same seed) in Flower and in the lean runner must
give the same global parameters and the same per-round metrics within a tolerance the builder
sets and justifies (not looser than 1e-4 in NDCG@10). The lean runner is used for nothing until
all four methods pass.

Aggregation gets a second rule for the BPR family, selectable by configuration: each row of an
item-side table (item embeddings, item bias) is averaged over the sampled clients whose local
copy of that row changed, and keeps its value otherwise. Plain averaging dilutes sparse row
updates; PFedRec compensates with its item learning rate and FCF sums gradients. Which rule is
used is decided by tuning, not by hand.

The rule never applies to the baseline's user table, which is always plainly averaged over all
sampled clients: that averaging is what defines the all-global placement. A baseline user row
therefore moves by about 1/604 of its local update per participation, the baseline learns
almost no user vectors, and it is presented as the non-personalised lower bound. (With the
row-wise rule on the user table the baseline would compute what Personalized computes, and the
comparison between the two would be empty.)

### Phase 3 — tuning on the validation item (registered before it runs)

- Lean runner, tuning seed 7, selection by full-population validation NDCG@10 at round 100.
- Same number of grid points for each of the four methods. For the three BPR methods the same
  grid: local epochs, learning rate, aggregation rule (no L2, see Section 6). For PFedRec
  a grid of the same size around the paper's values, which must contain the paper configuration.
- A short pilot on the tuning seed, validation only, may set the grid ranges; the grid is then
  frozen in the registration.
- A configuration that does not beat ItemPop on validation is reported as such, not hidden.
- Output: the chosen configuration per method and the full tuning table.

**As registered on 2026-12-15** (`results/federated_v2/tuning_seed7/README.md`, grid `GRID.json`, tool
`scripts/thesis/v2_tuning.py`, wrapper `.bug-investigation/run_v2_tuning_seed7.sh`; reviewed by two
methodology critics and the numbers auditor, nothing blocking, 10 major findings fixed before the
registration). These are my calls unless marked otherwise.

- Five configurations with 24 points each (120 runs): Baseline, Personalized, Adaptive with the
  corrected fusion initialisation (primary), Adaptive as cited, PFedRec. BPR family: local epochs
  1 / 4 / 16 x learning rate 0.005 / 0.02 / 0.08 / 0.32 x aggregation mean / row-wise. PFedRec: local
  epochs 1 / 4 / 16 x learning rate 0.025 / 0.1 / 0.4 / 1.6 x item-rate factor 80 / 20, plain averaging;
  the paper's configuration is one of the points. Sixteen local epochs were added after the review:
  with at most four, the private network of Adaptive gets about 13 to 51 optimizer steps per user in
  a whole run.
- No pilot. A registered edge rule replaces it: if the selected point of any configuration sits on
  the lowest (highest) learning rate, every configuration gets one more value on that side, once.
- A run that diverges ends as invalid (reported, never selected): a method signals it
  (`NonFiniteTraining`), and the server loop also stops when the aggregated global state is not
  finite. The equivalence gate was repeated on the changed runner and passed for the four methods.
- Declared in the registration, against this design's "grid ranges from validation values only":
  the ranges were set by someone who had seen test numbers (the diagnosis of Section 1 and the two
  exploratory runs); the selection inside the grid uses the validation item only.
- Cost: about 162 CPU-hours, no GPU. The registration recommends the workstation (the wrapper picks
  its workers from the free memory; an Adaptive run holds about 7 GB) and keeps the laptop as a
  fallback of more than two days; all points come from one machine. This replaces the settlement of
  Section 12.3 as far as the tuning is concerned. Chosen by the author on 2026-12-15: the
  workstation, and the grid with sixteen local epochs is kept.
- The final runs become fifteen (five configurations x three seeds); H1 is judged on the primary
  Adaptive variant only.

**As run** (workstation, finished 2026-12-17): 150 points, all valid. The edge rule fired once on
the high side (Baseline selected the highest learning rate), so every configuration got six more
points (30 in all). The table, the selection and the verdicts on the registered predictions are in
`results/federated_v2/tuning_seed7/RESULT.md`; the numbers serve the selection only.

### Phase 4 — final runs (Flower, workstation)

Twelve runs: Baseline, Personalized, PFedRec, Adaptive at their chosen configurations, seeds 42,
43, 44. Order: all four methods at seed 42 first, so that a complete one-seed table exists early;
then seed 43, then 44. Registered before launch with the hypotheses of Section 10. The lean
runner repeats the same twelve runs as a cross-check.

**As registered on 2026-12-15 / 16** (`results/federated_v2/final_runs/README.md`, version 1.2 =
commit `0eca653`, pushed to `origin/registration/v2-final-runs` before any tuning result existed;
plan `PLAN.json`, tools `scripts/thesis/v2_final.py` and `scripts/thesis/v2_final_queue.py`, wrapper
`.bug-investigation/run_v2_final_runs.sh`; reviewed by two methodology critics and the numbers
auditor before the registration, and the two tools once each after they were built). These are my
calls unless marked otherwise.

- Fifteen runs, not twelve: the five configurations of the tuning at seeds 42, 43, 44, in the
  order above. The plan builder copies the hyper-parameters from the tuning's `SELECTED.json`;
  the commit that adds the plan (`3af9eef`) is the one the code of every run is checked against.
- Unit of analysis: each user's test NDCG@10 averaged over the three seeds. A comparison is
  decided only if three conditions agree: the Holm-adjusted one-sided Wilcoxon p is below 0.05,
  the 95% interval of the mean difference excludes zero, and the difference has the same sign in
  all three seeds.
- H1 is six comparisons: the primary Adaptive variant against Baseline, Personalized and PFedRec,
  on all users and on the 809 sparse users. It is supported only if all six are, and refuted if
  any one is. H2, the two placement comparisons and the popularity floor are families of their own.
- Chosen by the author on 2026-12-15, before any tuning result: the interval includes the variance
  between seeds; no minimum effect size (a margin of 0.01 only governs the wording); the advisor
  is not told before the runs, and every verdict is reported to her whatever the outcome; the
  registration is pushed to a remote branch of its own as evidence of the order.
- A Flower run counts only if the lean runner, on the same machine, gives a byte-identical
  per-user table. Four equivalence gates run on the workstation before the first item. No
  automatic channel shows a test number before all fifteen items are classified.

**As run** (workstation, 2026-12-17 15:32 to 2026-12-18 07:57, one start): the four gates passed
and all fifteen items were valid at their first attempt. The registered analysis is in
`results/federated_v2/final_runs/analysis/` and the verdicts are in
`results/federated_v2/final_runs/RESULT.md`.

### Phase 5 — results package

Main table: mean and standard deviation over the three seeds, overall and by user group, with
ItemPop. Paired per-user comparisons between methods (the lists are shared, so scores pair by
user), with the statistics already used in the thesis (bootstrap interval, Wilcoxon, Holm).
Learning curves with the popularity score of each round's sample as reference. Audited before
anything is written into the thesis.

## 9. Risks and contingencies

- **GPU time.** The window is planned as ending on 2026-12-29 (two weeks from the day the author
  announced it) unless the author gives another date. The four Flower runs at seed 42 are the
  committed minimum and are launched first. Every further Flower run (seed 43, then 44) is
  launched only if its expected duration, taken from the same method's seed-42 run plus 20%,
  fits before the end of the window. Runs that do not fit are taken from the lean runner on the
  workstation and labelled as such in the table. This is allowed only because of the equivalence
  gate, and only for seeds 43 and 44; seed 42 is always Flower.
- **Equivalence gate fails for a method.** Find the difference (it is itself a defect in one of
  the two paths); if it cannot be closed, that method is tuned in Flower on a reduced grid and
  the reduction is declared.
- **Tuning does not lift a BPR method above ItemPop.** Reported as the result for that method;
  the grid is not widened after the fact.
- **Adaptive still loses.** Then the negative result stands on valid runs. No further tuning.
- **Phase 0 does not confirm.** Stop and re-diagnose.

## 10. Hypotheses to register before the final runs

H1 (the thesis claim): Adaptive is above each of the three other methods in NDCG@10, overall and
on sparse users. H2: Personalized is above Baseline. Sanity floor: every method is above ItemPop.
Each is tested on the per-user scores averaged over the three seeds; the registration states the
test and the threshold.

## 11. Decisions and who made them

- Author: retrain (not re-word only); no near deadline; GPU for about two weeks; "continue" on
  2026-12-15 after the three questions of Section 12 were put with a proposal each.
- My calls, open to correction: everything in Section 6, including equal initial user vectors;
  equal-budget tuning including PFedRec;
  tuning seed 7 and final seeds 42 / 43 / 44; FedAvg without proximal term; contrastive term off;
  one code path plus the equivalence gate; row-wise aggregation as a tuned option; the order of
  the final runs; the contingency of Section 9; the three settlements of Section 12; laptop code
  work in parallel with the Phase 0 check.

## 12. Questions from the independent design check and how they were settled

The author was asked all three on 2026-12-15 with the proposal below and answered "continue".
None was changed, so each proposal is adopted as my call.

1. **Baseline user table under the second aggregation rule.** Settled: the row-wise rule is an
   option for item-side tables only; the baseline's user table is always plainly averaged
   (Phase 2), and the baseline is presented as the non-personalised lower bound. Consequence for
   the thesis: H2 compares a private user vector with a model that has almost no user-specific
   part, not with a learned averaged one.
2. **The GPU window.** Not answered, so planned conservatively: counting from 2026-12-15, ending
   2026-12-29, with the launch rule of Section 9, which needs no further decision if the window
   turns out longer.
3. **Where lean-runner jobs run and what may be reported from them.** Settled: tuning
   (validation item only) and the cross-check run with the lean runner on the laptop and are
   reported as lean-runner tuning runs in an appendix; every test number of the main table comes
   from Flower on the workstation; contingency seeds, if needed, are run with the lean runner on
   the workstation. This is a narrow exception to the `CLAUDE.md` rule that laptop numbers are
   never cited (validation-item tuning numbers only, labelled); `CLAUDE.md` gets that sentence
   when the campaign branch is committed.

## 13. Left to the builder

File and function names; how the modules are refactored into plain functions; the tolerance of
the equivalence gate; the in-loop cadence; the storage layout of per-round states; test design
beyond the acceptance checks named above; the exact grid values (fixed in the registration, after
the pilot).

## 14. Acceptance

- Phase 0 result recorded.
- The regression test of Phase 1.1 fails on today's code and passes after the fix, in all three
  modules.
- Old profile: an existing cited configuration still resolves to the same split hash and
  candidate lists as today.
- Equivalence gate passes for the four methods.
- Registration documents for tuning and for the final runs exist before the respective runs.
- Twelve final runs with per-user CSVs; audited results package.
