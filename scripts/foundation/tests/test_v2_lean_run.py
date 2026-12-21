"""The lean runner command: one process, protocol v2, any of the four methods."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from fedrec_foundation.v2.lean_run import METHODS, build_method, main
from fedrec_foundation.v2.ranking import PER_USER_COLUMNS, VALID_ONLY_COLUMNS
from fedrec_foundation.v2.testing import publish_synthetic_bundle, synthetic_bundle

METHOD_NAMES = sorted(METHODS)
SMALL = {
    "baseline": ["--set", "embedding_dim=8"],
    "personalized": ["--set", "embedding_dim=8"],
    "pfedrec": ["--set", "latent_dim=8"],
    "adaptive": ["--set", "embedding_dim=8", "--set", "mlp_hidden_dims=8,4"],
}


def _args(method: str, bundle_dir: Path, out: Path, *extra: str) -> List[str]:
    return ["--method", method, "--seed", "7", "--out", str(out), "--rounds", "2",
            "--fraction-train", "0.5", "--eval-every", "1",
            "--bundle", str(bundle_dir), "--unpinned"] + SMALL[method] + list(extra)


def _results(out: Path) -> Dict:
    with open(out / "results.json") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("bundle")
    publish_synthetic_bundle(path, num_users=16, num_items=40)
    return path


def test_the_four_methods_are_registered_and_importable() -> None:
    assert METHOD_NAMES == ["adaptive", "baseline", "personalized", "pfedrec"]
    for name in METHOD_NAMES:   # a method that cannot be imported must fail here, not vanish from the tests
        assert build_method(name, synthetic_bundle(num_users=6, num_items=30), {}, "cpu").name == name


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_a_short_run_is_validation_only_and_keeps_no_state_by_default(method: str, bundle_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "run"
    assert main(_args(method, bundle_dir, out)) == 0
    results = _results(out)
    assert results["status"] == "ok" and results["method"] == method
    config = results["config"]
    assert (config["run_seed"], config["num_rounds"], config["targets"], config["save_states"]) == (7, 2, "valid", "none")
    assert config["device"] == "cpu" and results["environment"]["torch_threads"] == 1
    assert len(results["bundle_contract"]) == 64 and len(results["selected_clients_per_round"]) == 2
    table = pd.read_csv(out / "per_user.csv")
    assert tuple(table.columns) == VALID_ONLY_COLUMNS and table["user_idx"].tolist() == list(range(16))
    assert sorted(p.name for p in out.iterdir()) == ["per_user.csv", "per_user.csv.meta.json", "results.json"]


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_the_same_command_twice_gives_the_same_table(method: str, bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args(method, bundle_dir, tmp_path / "a")) == 0
    assert main(_args(method, bundle_dir, tmp_path / "b")) == 0
    assert (tmp_path / "a" / "per_user.csv").read_bytes() == (tmp_path / "b" / "per_user.csv").read_bytes()
    assert _results(tmp_path / "a")["train_loss_per_round"] == _results(tmp_path / "b")["train_loss_per_round"]


@pytest.mark.parametrize("method,expected", [
    ("pfedrec", "uniform"), ("personalized", "num_positives"), ("baseline", "num_positives"), ("adaptive", "num_positives"),
])
def test_the_weight_policy_defaults_to_the_methods_own(method: str, expected: str, bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args(method, bundle_dir, tmp_path / "a")) == 0
    assert _results(tmp_path / "a")["config"]["weight_policy"] == expected
    other = "num_positives" if expected == "uniform" else "uniform"
    assert main(_args(method, bundle_dir, tmp_path / "b", "--weight-policy", other)) == 0
    assert _results(tmp_path / "b")["config"]["weight_policy"] == other


def test_test_lists_are_scored_only_on_request(bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args("personalized", bundle_dir, tmp_path / "a", "--targets", "both")) == 0
    assert tuple(pd.read_csv(tmp_path / "a" / "per_user.csv").columns) == PER_USER_COLUMNS
    assert "test_ndcg10" in _results(tmp_path / "a")["summary"]["overall"]


def test_hyper_parameter_overrides_are_recorded_and_take_effect(bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args("personalized", bundle_dir, tmp_path / "a")) == 0
    assert main(_args("personalized", bundle_dir, tmp_path / "b", "--set", "lr=0.05", "--set", "local_epochs=2")) == 0
    default, changed = _results(tmp_path / "a"), _results(tmp_path / "b")
    assert (default["config"]["hparams"]["lr"], default["config"]["hparams"]["local_epochs"]) == (0.005, 1)
    assert (changed["config"]["hparams"]["lr"], changed["config"]["hparams"]["local_epochs"]) == (0.05, 2)
    assert changed["config"]["hparams"]["embedding_dim"] == 8
    assert changed["train_loss_per_round"] != default["train_loss_per_round"]


def test_the_aggregation_rule_is_recorded_and_applied(bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args("personalized", bundle_dir, tmp_path / "a")) == 0
    assert main(_args("personalized", bundle_dir, tmp_path / "b", "--item-aggregation", "rowwise")) == 0
    mean, rowwise = _results(tmp_path / "a"), _results(tmp_path / "b")
    assert (mean["config"]["item_aggregation"], rowwise["config"]["item_aggregation"]) == ("mean", "rowwise")
    assert mean["train_loss_per_round"][0] == rowwise["train_loss_per_round"][0]   # same start
    assert mean["train_loss_per_round"][1] != rowwise["train_loss_per_round"][1]   # other state after round 1


def test_state_files_are_written_on_request(bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args("personalized", bundle_dir, tmp_path / "a", "--save-states", "last")) == 0
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert "global_state_round_002.pt" in names and "private_states.pt" in names


def test_a_run_with_non_finite_scores_exits_with_code_three(bundle_dir: Path, tmp_path: Path) -> None:
    assert main(_args("personalized", bundle_dir, tmp_path / "a", "--set", "lr=1e30")) == 3
    results = _results(tmp_path / "a")
    assert results["status"] == "invalid_nonfinite" and len(results["nonfinite_users"]) > 0
    assert not (tmp_path / "a" / "per_user.csv").exists()


def test_a_bundle_other_than_the_pinned_one_is_refused_without_the_flag(bundle_dir: Path, tmp_path: Path) -> None:
    args = [a for a in _args("personalized", bundle_dir, tmp_path / "a") if a != "--unpinned"]
    with pytest.raises(RuntimeError, match="pinned"):
        main(args)


def test_an_unknown_hyper_parameter_is_refused(bundle_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        main(_args("personalized", bundle_dir, tmp_path / "x", "--set", "learning_rate=0.1"))


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        build_method("fedavg", synthetic_bundle(num_users=6, num_items=30), {}, "cpu")
