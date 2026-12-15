"""Protocol v2 server loop: sampling, aggregation choice, last-round scoring, outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fedrec_foundation.rng import server_rng
from fedrec_foundation.v2.ranking import PER_USER_COLUMNS, VALID_ONLY_COLUMNS, read_per_user_csv
from fedrec_foundation.v2.server import RunConfig, run_protocol_v2
from fedrec_foundation.v2.testing import synthetic_bundle
from fedrec_foundation.v2.transport import InProcessTransport
from tests.v2_toy_method import ToyMethod

N, ROUNDS, K, WIDTH = 40, 4, 10, 10
LAST = f"global_state_round_{ROUNDS:03d}.pt"


def _run(out_dir: Path, seed: int = 5, known_ranks: bool = False, transport_cls=InProcessTransport, **overrides):
    bundle = synthetic_bundle(num_users=N, num_items=60)
    method = ToyMethod(
        N, 60, bundle=bundle if known_ranks else None,
        nan_user=overrides.pop("nan_user", None), short_user=overrides.pop("short_user", None),
    )
    values = dict(method="toy", run_seed=seed, num_rounds=ROUNDS, fraction_train=0.25, eval_every=2,
                  weight_policy="uniform", targets="both", save_states="all", hparams={})
    values.update(overrides)
    config = RunConfig(**values)
    results = run_protocol_v2(method, transport_cls(method, bundle, run_seed=seed), bundle, config, out_dir)
    return bundle, method, results


def test_clients_are_sampled_as_the_legacy_servers_did(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "a")
    sampler = server_rng(5)
    expected = [sampler.sample(range(N), K) for _ in range(ROUNDS)]
    assert results["selected_clients_per_round"] == expected
    with open(tmp_path / "a" / "results.json") as handle:
        on_disk = json.load(handle)
    assert on_disk["selected_clients_per_round"] == expected
    assert on_disk["status"] == "ok" and on_disk["config"]["run_seed"] == 5
    assert on_disk["bundle_contract"] == "synthetic"


def test_same_seed_gives_identical_tables_and_states_another_seed_does_not(tmp_path: Path) -> None:
    _run(tmp_path / "a"); _run(tmp_path / "b"); _, _, other = _run(tmp_path / "c", seed=6)
    assert (tmp_path / "a" / "per_user.csv").read_bytes() == (tmp_path / "b" / "per_user.csv").read_bytes()
    a, b = torch.load(tmp_path / "a" / LAST, weights_only=True), torch.load(tmp_path / "b" / LAST, weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert other["selected_clients_per_round"][0] != server_rng(5).sample(range(N), K)


def test_clients_receive_the_round_index_and_the_server_state_of_the_previous_round(tmp_path: Path) -> None:
    _, method, results = _run(tmp_path / "a")
    assert results["train_loss_per_round"] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert len(method.fitted) == ROUNDS * K
    for index, (user, round_num, server_rounds) in enumerate(method.fitted):
        expected_round = index // K + 1
        assert round_num == expected_round and server_rounds == expected_round - 1
        assert user in results["selected_clients_per_round"][expected_round - 1]


def test_scoring_sees_the_aggregated_state_of_its_round_and_the_final_table_the_last_one(tmp_path: Path) -> None:
    _, method, results = _run(tmp_path / "a")
    # Scoring calls in order: round 2 (K users x 2 targets), round 4, then all users x 2 targets.
    round2, round4, final = method.scored[:2 * K], method.scored[2 * K:4 * K], method.scored[4 * K:]
    assert len(final) == 2 * N
    assert {entry[4] for entry in round2} == {2.0} and {entry[4] for entry in round4} == {4.0}
    assert {entry[4] for entry in final} == {float(ROUNDS)}
    saved = {r: float(torch.load(tmp_path / "a" / f"global_state_round_{r:03d}.pt", weights_only=True)["scalar"][0])
             for r in (2, 4)}
    assert saved[2] != saved[4]
    assert {entry[3] for entry in round2} == {saved[2]}
    assert {entry[3] for entry in round4} == {saved[4]} == {entry[3] for entry in final}
    assert [row["round"] for row in results["in_loop"]] == [2, 4]
    assert all(row["n"] == K for row in results["in_loop"])


def test_ranks_come_from_the_right_list_and_the_right_target_position(tmp_path: Path) -> None:
    """The toy scores the test item highest and the validation item lowest."""
    _, _, results = _run(tmp_path / "a", known_ranks=True)
    frame, contract = read_per_user_csv(tmp_path / "a" / "per_user.csv")
    assert contract == "synthetic" and tuple(frame.columns) == PER_USER_COLUMNS
    assert frame["user_idx"].tolist() == list(range(N))
    assert frame["test_rank"].tolist() == [1] * N
    assert frame["valid_rank"].tolist() == [WIDTH] * N
    assert results["summary"]["overall"] == {"n": N, "valid_hr10": 1.0, "valid_ndcg10": pytest.approx(1 / np.log2(11)),
                                             "test_hr10": 1.0, "test_ndcg10": 1.0}
    assert results["in_loop"][-1]["test_ndcg10"] == 1.0
    assert results["in_loop"][-1]["valid_ndcg10"] == pytest.approx(1 / np.log2(11))


def test_validation_only_mode_never_scores_a_test_list(tmp_path: Path) -> None:
    bundle, method, results = _run(tmp_path / "a", known_ranks=True, targets="valid")
    for user, _, candidates, _, _ in method.scored:
        assert candidates == bundle.lists.valid_candidates[user].tolist()
    assert len(method.scored) == 2 * K + N
    frame, _ = read_per_user_csv(tmp_path / "a" / "per_user.csv")
    assert tuple(frame.columns) == VALID_ONLY_COLUMNS
    assert set(results["summary"]["overall"]) == {"n", "valid_hr10", "valid_ndcg10"}
    assert all(set(row) == {"round", "n", "valid_hr10", "valid_ndcg10"} for row in results["in_loop"])
    assert "test" not in json.dumps(results["summary"]) and results["config"]["targets"] == "valid"


@pytest.mark.parametrize("policy", ["uniform", "num_positives"])
def test_the_configured_weight_policy_is_applied(tmp_path: Path, policy: str) -> None:
    _, _, results = _run(tmp_path / "a", num_rounds=1, eval_every=1, weight_policy=policy, save_states="last")
    users = np.array(results["selected_clients_per_round"][0], dtype=np.float64)
    weights = np.ones_like(users) if policy == "uniform" else users + 1.0   # the toy's num_examples
    expected = 5.0 + float((weights * users).sum() / weights.sum())         # each client adds its index
    scalar = torch.load(tmp_path / "a" / "global_state_round_001.pt", weights_only=True)["scalar"]
    assert float(scalar[0]) == pytest.approx(expected, abs=1e-5)


def test_users_never_sampled_are_scored_with_their_initial_private_state(tmp_path: Path) -> None:
    _, method, results = _run(tmp_path / "a")
    never = results["never_sampled_users"]
    sampled = {u for round_users in results["selected_clients_per_round"] for u in round_users}
    assert never == sorted(set(range(N)) - sampled) and len(never) > 0
    final_scores = {entry[0]: entry[1] for entry in method.scored[-2 * N:]}
    for user in never:
        assert final_scores[user] == [float(user), 5.0]
    trained = next(iter(sampled))
    assert final_scores[trained][0] > float(trained)


def test_state_files_follow_the_setting(tmp_path: Path) -> None:
    _run(tmp_path / "all")
    _run(tmp_path / "last", save_states="last")
    _run(tmp_path / "none", save_states="none")
    count = lambda d: len(list((tmp_path / d).glob("global_state_round_*.pt")))
    assert (count("all"), count("last"), count("none")) == (ROUNDS, 1, 0)
    assert (tmp_path / "last" / "private_states.pt").exists()
    assert (tmp_path / "last" / f"server_state_round_{ROUNDS:03d}.npz").exists()
    assert not (tmp_path / "none" / "private_states.pt").exists()


def test_rowwise_applies_to_item_side_tables_only(tmp_path: Path) -> None:
    _run(tmp_path / "mean", save_states="last")
    _run(tmp_path / "rowwise", save_states="last", item_aggregation="rowwise")
    m = torch.load(tmp_path / "mean" / LAST, weights_only=True)
    r = torch.load(tmp_path / "rowwise" / LAST, weights_only=True)
    assert not torch.equal(m["table"], r["table"])           # item-side: the rule matters
    assert float(r["table"].max()) >= 1.0                    # a changed row keeps a full step
    assert float(r["table"].max()) > float(m["table"].max()) # plain averaging dilutes it
    assert torch.equal(m["user_table"], r["user_table"])     # own rows: plainly averaged under both
    assert torch.equal(m["scalar"], r["scalar"])
    assert float(m["user_table"].max()) < 1.0                # 1/10 of a step per participation


def test_a_non_finite_score_marks_the_run_invalid(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "a", nan_user=3)
    assert results["status"] == "invalid_nonfinite"
    assert 3 in results["nonfinite_users"]
    assert not (tmp_path / "a" / "per_user.csv").exists()
    assert (tmp_path / "a" / LAST).exists()
    text = (tmp_path / "a" / "results.json").read_text()
    assert json.loads(text)["status"] == "invalid_nonfinite"
    assert "NaN" not in text                                 # standard JSON even when a mean is undefined


def test_a_malformed_score_vector_is_an_error_not_a_non_finite_user(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _run(tmp_path / "a", short_user=3)


class _DiskFull(InProcessTransport):
    def save_private_states(self, path) -> None:
        raise OSError(28, "No space left on device")


def test_a_failed_private_state_dump_is_recorded_and_does_not_lose_the_run(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "a", transport_cls=_DiskFull, save_states="last")
    assert results["status"] == "ok"
    assert any("private" in warning for warning in results["warnings"])
    assert (tmp_path / "a" / "per_user.csv").exists() and (tmp_path / "a" / "results.json").exists()


def test_results_record_where_and_with_what_code_they_were_produced(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "a", device="cpu")
    environment = results["environment"]
    for key in ("git_commit", "git_dirty", "source_sha256", "torch_threads", "torch_version",
                "numpy_version", "python_version", "hostname"):
        assert key in environment, key
    assert isinstance(environment["git_dirty"], bool) and len(environment["source_sha256"]) == 64
    assert environment["torch_threads"] == torch.get_num_threads()
    assert results["config"]["device"] == "cpu"
    with open(tmp_path / "a" / "per_user.csv.meta.json") as handle:
        meta = json.load(handle)
    assert meta["method"] == "toy" and meta["run_seed"] == 5 and meta["source_sha256"] == environment["source_sha256"]


def test_a_callback_sees_every_round(tmp_path: Path) -> None:
    bundle = synthetic_bundle(num_users=N, num_items=60)
    method = ToyMethod(N, 60)
    config = RunConfig(method="toy", run_seed=5, num_rounds=ROUNDS, fraction_train=0.25, eval_every=2,
                       weight_policy="uniform")
    seen = []
    run_protocol_v2(method, InProcessTransport(method, bundle, run_seed=5), bundle, config, tmp_path / "a",
                    on_round=seen.append)
    assert [info["round"] for info in seen] == [1, 2, 3, 4]
    assert all(info["num_rounds"] == ROUNDS for info in seen)
    assert [info["train_loss"] for info in seen] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert [info["in_loop"] is not None for info in seen] == [False, True, False, True]
    assert seen[1]["in_loop"]["round"] == 2


def test_results_carry_a_hash_of_the_final_state(tmp_path: Path) -> None:
    _, _, a = _run(tmp_path / "a")
    _, _, b = _run(tmp_path / "b")
    _, _, c = _run(tmp_path / "c", seed=6)
    assert len(a["final_global_sha256"]) == 64 and len(a["final_server_state_sha256"]) == 64
    assert a["final_global_sha256"] == b["final_global_sha256"] != c["final_global_sha256"]
    assert a["final_server_state_sha256"] == b["final_server_state_sha256"]


class _StatesElsewhere(InProcessTransport):
    def save_private_states(self, path):
        return "private states stay on the clients' disk"

    def describe(self):
        return {"kind": "elsewhere", "private_state_dir": "/somewhere"}


def test_a_transport_can_describe_itself_and_decline_the_private_dump(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "a", transport_cls=_StatesElsewhere, save_states="last")
    assert results["transport"] == {"kind": "elsewhere", "private_state_dir": "/somewhere"}
    assert "private states stay on the clients' disk" in results["warnings"]
    _, _, plain = _run(tmp_path / "b")
    assert plain["transport"] == {"kind": "in_process"}


def test_extra_sources_and_environment_are_recorded(tmp_path: Path) -> None:
    bundle = synthetic_bundle(num_users=N, num_items=60)
    method = ToyMethod(N, 60)
    config = RunConfig(method="toy", run_seed=5, num_rounds=1, fraction_train=0.25, eval_every=1, weight_policy="uniform")
    extra = tmp_path / "extra"; extra.mkdir(); (extra / "module.py").write_text("x = 1\n")
    plain = run_protocol_v2(method, InProcessTransport(method, bundle, run_seed=5), bundle, config, tmp_path / "a")
    more = run_protocol_v2(method, InProcessTransport(method, bundle, run_seed=5), bundle, config, tmp_path / "b",
                           extra_source_dirs=[extra], environment_extra={"flwr_version": "9.9"})
    assert more["environment"]["flwr_version"] == "9.9"
    assert more["environment"]["source_sha256"] != plain["environment"]["source_sha256"]


def test_an_existing_results_file_is_never_overwritten(tmp_path: Path) -> None:
    _run(tmp_path / "a")
    with pytest.raises(FileExistsError):
        _run(tmp_path / "a")


def test_the_safe_defaults_are_validation_only_and_no_state_files() -> None:
    config = RunConfig(method="toy", run_seed=1)
    assert (config.targets, config.save_states) == ("valid", "none")


@pytest.mark.parametrize("bad", [
    {"eval_every": 0}, {"eval_every": 6}, {"fraction_train": 0.0}, {"num_rounds": 0},
    {"weight_policy": "x"}, {"item_aggregation": "x"}, {"save_states": "x"}, {"targets": "test"},
])
def test_config_is_validated(bad) -> None:
    values = dict(method="toy", run_seed=1, hparams={})
    values.update(bad)
    with pytest.raises(ValueError):
        RunConfig(**values)


class _Diverging(ToyMethod):
    """A toy method whose training reports non-finite values, or returns them, from a given round on."""

    def __init__(self, *args, raise_at=None, nan_at=None, error=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.raise_at, self.nan_at, self.error = raise_at, nan_at, error

    def client_fit(self, global_state, private_state, server_state, user, train_items,
                   run_seed, round_num, is_first_participation):
        from fedrec_foundation.v2.method import NonFiniteTraining
        if self.error is not None and round_num == 2:
            raise self.error
        if self.raise_at is not None and round_num >= self.raise_at:
            raise NonFiniteTraining(f"user {user}, round {round_num}: loss is not finite")
        result = super().client_fit(global_state, private_state, server_state, user, train_items,
                                    run_seed, round_num, is_first_participation)
        if self.nan_at is not None and round_num >= self.nan_at:
            result.global_update["table"][0, 0] = float("nan")
        return result


def _run_method(method, out_dir: Path, bundle):
    transport = InProcessTransport(method, bundle, 5)
    config = RunConfig(method="toy", run_seed=5, num_rounds=ROUNDS, fraction_train=0.25, eval_every=2)
    return run_protocol_v2(method, transport, bundle, config, out_dir)


def test_a_training_that_reports_non_finite_values_ends_the_run_as_invalid(tmp_path: Path) -> None:
    bundle = synthetic_bundle()
    method = _Diverging(bundle.split.num_users, bundle.split.num_items, raise_at=3)
    results = _run_method(method, tmp_path / "run", bundle)
    assert results["status"] == "invalid_nonfinite" and results["failed_round"] == 3
    assert "loss is not finite" in results["failure"]
    assert results["summary"] is None and not (tmp_path / "run" / "per_user.csv").exists()
    assert len(results["train_loss_per_round"]) == 2 and len(results["selected_clients_per_round"]) == 3
    # scored once, in the loop at round 2 (the sampled clients); nothing after the failure, no final scoring
    assert len(method.scored) == max(1, int(bundle.split.num_users * 0.25))
    on_disk = json.loads((tmp_path / "run" / "results.json").read_text())
    assert on_disk["status"] == "invalid_nonfinite" and on_disk["failed_round"] == 3


def test_a_non_finite_global_state_stops_the_run_before_the_next_round(tmp_path: Path) -> None:
    bundle = synthetic_bundle()
    method = _Diverging(bundle.split.num_users, bundle.split.num_items, nan_at=2)
    results = _run_method(method, tmp_path / "run", bundle)
    assert results["status"] == "invalid_nonfinite" and results["failed_round"] == 2
    assert "global state" in results["failure"]
    assert max(round_num for _, round_num, _ in method.fitted) == 2          # round 3 was never trained
    assert results["summary"] is None and not (tmp_path / "run" / "per_user.csv").exists()


def test_a_run_that_stays_finite_has_no_failure_fields_set(tmp_path: Path) -> None:
    _, _, results = _run(tmp_path / "run")
    assert results["status"] == "ok" and results["failed_round"] is None and results["failure"] is None


def test_any_other_error_in_training_is_not_turned_into_an_invalid_run(tmp_path: Path) -> None:
    bundle = synthetic_bundle()
    method = _Diverging(bundle.split.num_users, bundle.split.num_items, error=ValueError("a defect, not a divergence"))
    with pytest.raises(ValueError, match="a defect"):
        _run_method(method, tmp_path / "run", bundle)
    assert not (tmp_path / "run" / "results.json").exists()


def test_the_results_file_appears_whole_or_not_at_all(tmp_path: Path, monkeypatch) -> None:
    import os

    replaced = []
    original = os.replace

    def recording(source, target):
        replaced.append((Path(source).name, Path(target).name, Path(target).exists()))
        return original(source, target)

    monkeypatch.setattr(os, "replace", recording)
    _run(tmp_path / "run")
    assert ("results.json.tmp", "results.json", False) in replaced
    assert not (tmp_path / "run" / "results.json.tmp").exists()
    json.loads((tmp_path / "run" / "results.json").read_text())
