"""Server side of the protocol v2 Flower app, driven through a fake grid that runs the real client logic."""
from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest
import torch

if __import__("sys").version_info >= (3, 11):
    import tomllib
else:  # Python 3.9 / 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from fedrec_foundation.v2.bundle import load_bundle_v2
from fedrec_foundation.v2.lean_run import build_method, effective_hparams
from fedrec_foundation.v2.server import RunConfig, run_protocol_v2
from fedrec_foundation.v2.testing import publish_synthetic_bundle
from fedrec_foundation.v2.transport import InProcessTransport
from federated_v2.client_logic import ClientRuntime, handle_fit, handle_score
from federated_v2.transport import FlowerTransport, discover
from federated_v2.wire import discover_reply, is_discovery

SEED, N = 7, 16
SMALL = {
    "baseline": {"embedding_dim": 8},
    "personalized": {"embedding_dim": 8},
    "pfedrec": {"latent_dim": 8},
    "adaptive": {"embedding_dim": 8, "mlp_hidden_dims": [8, 4]},
}


class FakeGrid:
    """Delivers messages to the real client handlers in this process, replies in shuffled order."""

    def __init__(self, num_users: int, fail_user: Optional[int] = None, drop_user: Optional[int] = None,
                 duplicate_user: Optional[int] = None, hide_user: Optional[int] = None,
                 impostor_user: Optional[int] = None) -> None:
        self.node_of_user = {u: 1000 + 7 * u for u in range(num_users) if u != hide_user}
        self.user_of_node = {node: user for user, node in self.node_of_user.items()}
        self.runtime = ClientRuntime()
        self.fail_user, self.drop_user, self.duplicate_user = fail_user, drop_user, duplicate_user
        self.impostor_user = impostor_user
        self.timeouts: List[Optional[float]] = []
        self.shuffle = random.Random(3)

    def get_node_ids(self) -> List[int]:
        return list(self.node_of_user.values())

    def create_message(self, content, message_type: str, dst_node_id: int, group_id: str):
        return SimpleNamespace(content=content, message_type=message_type, dst_node_id=dst_node_id, group_id=group_id)

    def send_and_receive(self, messages, *, timeout=None):
        self.timeouts.append(timeout)
        replies = []
        for message in messages:
            user = self.user_of_node[message.dst_node_id]
            discovery = is_discovery(message.content)
            if not discovery and user == self.drop_user:
                continue
            error = (not discovery) and user == self.fail_user
            if error:
                content = None
            elif discovery:
                content = discover_reply(user)
            else:
                handler = handle_fit if message.message_type == "train" else handle_score
                try:
                    content = handler(message.content, user, self.runtime)
                except Exception:   # as in Flower: a client that raises answers with an error reply
                    content, error = None, True
            source = message.dst_node_id
            if not discovery and user == self.impostor_user:
                source = self.node_of_user[(user + 1) % len(self.node_of_user)]   # answers from another node
            reply = SimpleNamespace(content=content, metadata=SimpleNamespace(src_node_id=source),
                                    has_error=lambda error=error: error)
            replies.append(reply)
            if not discovery and user == self.duplicate_user:
                replies.append(reply)
        self.shuffle.shuffle(replies)
        return replies


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bundle_dir = tmp_path / "bundle"
    publish_synthetic_bundle(bundle_dir, num_users=N, num_items=40)
    monkeypatch.setenv("FEDREC_FOUNDATION_V2_DATA_DIR", str(bundle_dir))
    monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / "private"))
    return load_bundle_v2(bundle_dir, expected_contract=None)


def _config(method, name: str, **overrides) -> RunConfig:
    values = dict(method=name, run_seed=SEED, num_rounds=3, fraction_train=0.5, eval_every=1,
                  weight_policy=method.default_weight_policy, targets="both", save_states="last",
                  hparams=effective_hparams(method))
    values.update(overrides)
    return RunConfig(**values)


def _flower_run(world, name: str, out: Path, grid: FakeGrid, **overrides) -> Dict:
    method = build_method(name, world, SMALL[name], "cpu")
    transport = _transport(grid, name, run_id=out.name)
    return run_protocol_v2(method, transport, world, _config(method, name, **overrides), out)


def _transport(grid: FakeGrid, name: str, run_id: str = "run", timeout: float = 123.0) -> FlowerTransport:
    return FlowerTransport(grid, discover(grid, N), run_id=run_id, run_seed=SEED, method=name,
                           hparams_json=json.dumps(SMALL[name], sort_keys=True), threads=1, unpinned=True,
                           timeout=timeout)


@pytest.mark.parametrize("name", sorted(SMALL))
def test_a_run_over_the_flower_transport_equals_the_in_process_run(world, tmp_path: Path, name: str) -> None:
    method = build_method(name, world, SMALL[name], "cpu")
    lean = run_protocol_v2(method, InProcessTransport(method, world, run_seed=SEED), world,
                           _config(method, name), tmp_path / "lean")
    flower = _flower_run(world, name, tmp_path / "flower", FakeGrid(N))
    assert (tmp_path / "lean" / "per_user.csv").read_bytes() == (tmp_path / "flower" / "per_user.csv").read_bytes()
    for key in ("selected_clients_per_round", "train_loss_per_round", "in_loop", "summary", "never_sampled_users",
                "final_global_sha256", "final_server_state_sha256"):
        assert lean[key] == flower[key], key
    repeats = sum(1 for u in range(N) if sum(u in r for r in flower["selected_clients_per_round"]) > 1)
    assert repeats >= 3                                   # later participations really happen in this test
    assert flower["transport"]["kind"] == "flower" and "private_state_dir" in flower["transport"]
    assert any("private states" in w for w in flower["warnings"]) and lean["warnings"] == []
    a = torch.load(tmp_path / "lean" / "global_state_round_003.pt", weights_only=True)
    b = torch.load(tmp_path / "flower" / "global_state_round_003.pt", weights_only=True)
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert flower["status"] == "ok"


@pytest.mark.parametrize("defect,word", [("fail_user", "error"), ("drop_user", "missing"), ("duplicate_user", "duplicate")])
def test_a_bad_or_missing_reply_aborts_the_run_and_names_the_user(world, tmp_path: Path, defect: str, word: str) -> None:
    grid = FakeGrid(N, **{defect: 4})
    with pytest.raises(RuntimeError, match=rf"{word}.*\b4\b"):
        _flower_run(world, "personalized", tmp_path / "run", grid, fraction_train=1.0)
    assert not (tmp_path / "run" / "results.json").exists()


def test_a_reply_from_the_wrong_node_aborts(world, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="answered as user"):
        _flower_run(world, "personalized", tmp_path / "run", FakeGrid(N, impostor_user=4), fraction_train=1.0)


def test_a_lost_private_state_aborts_instead_of_a_silent_cold_start(world, tmp_path: Path, monkeypatch) -> None:
    """The state directory disappears between two rounds (a clean-up, a full disk, another checkout)."""
    import shutil

    from federated_v2.client_logic import private_state_dir

    method = build_method("personalized", world, SMALL["personalized"], "cpu")
    grid = FakeGrid(N)
    transport = _transport(grid, "personalized", run_id="lost")
    state = method.initial_global(SEED)
    results = transport.fit([5, 1, 9], state, {}, SEED, 1)
    assert [r.user for r in results] == [1, 5, 9]          # ascending, whatever the reply order
    assert transport.participated == {1, 5, 9}
    shutil.rmtree(private_state_dir("lost"))
    with pytest.raises(RuntimeError, match="error.*\\b5\\b"):
        transport.fit([5], state, {}, SEED, 2)
    with pytest.raises(RuntimeError, match="error.*\\b9\\b"):
        transport.score([9], state, {}, "valid")
    assert set(transport.score([3], state, {}, "valid")) == {3}   # a user that never trained is fine


def test_every_exchange_has_a_timeout_and_fit_refuses_another_seed(world) -> None:
    grid = FakeGrid(N)
    method = build_method("personalized", world, SMALL["personalized"], "cpu")
    transport = _transport(grid, "personalized", timeout=77.0)
    state = method.initial_global(SEED)
    transport.fit([2], state, {}, SEED, 1)
    transport.score([2], state, {}, "valid")
    assert grid.timeouts[-2:] == [77.0, 77.0]
    with pytest.raises(ValueError, match="seed"):
        transport.fit([2], state, {}, SEED + 1, 2)


RUN_CONFIG = {
    "method": "personalized", "run-seed": SEED, "num-server-rounds": 3, "fraction-train": 0.5, "eval-every": 1,
    "weight-policy": "", "item-aggregation": "rowwise", "targets": "valid", "save-states": "none",
    "hparams": "embedding_dim=8 lr=0.05 local_epochs=2", "torch-threads": 1, "run-label": "test",
    "unpinned": True, "message-timeout": 60,
    "wandb-enabled": False, "wandb-project": "federated-cf-protocol-v2", "wandb-entity": "", "wandb-run-name": "",
}


def test_the_server_function_runs_the_configured_method_and_equals_the_lean_run(world, tmp_path: Path, monkeypatch) -> None:
    from federated_v2.server_app import run_server

    monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / "results"))
    results = run_server(FakeGrid(N), dict(RUN_CONFIG))
    assert results["status"] == "ok"
    config = results["config"]
    assert (config["transport"], config["run_label"], config["item_aggregation"], config["weight_policy"]) == (
        "flower", "test", "rowwise", "num_positives")
    assert (config["hparams"]["lr"], config["hparams"]["local_epochs"], config["hparams"]["embedding_dim"]) == (0.05, 2, 8)
    assert "flwr_version" in results["environment"]
    run_dir = tmp_path / "results" / "personalized" / config["run_id"]
    assert (run_dir / "results.json").exists()

    overrides = {"embedding_dim": 8, "lr": 0.05, "local_epochs": 2}
    method = build_method("personalized", world, overrides, "cpu")
    lean = run_protocol_v2(method, InProcessTransport(method, world, run_seed=SEED), world,
                           _config(method, "personalized", item_aggregation="rowwise", targets="valid", save_states="none"),
                           tmp_path / "lean")
    assert (run_dir / "per_user.csv").read_bytes() == (tmp_path / "lean" / "per_user.csv").read_bytes()
    assert lean["train_loss_per_round"] == results["train_loss_per_round"]


@pytest.mark.parametrize("key,value", [("unpinned", "false"), ("run-seed", 42.9), ("eval-every", 2.7),
                                       ("torch-threads", "1"), ("num-server-rounds", True)])
def test_run_config_values_of_the_wrong_type_are_refused(world, tmp_path: Path, monkeypatch, key: str, value) -> None:
    from federated_v2.server_app import run_server

    monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / "results"))
    with pytest.raises(TypeError, match=key):
        run_server(FakeGrid(N), dict(RUN_CONFIG, **{key: value}))


def test_the_console_never_prints_a_test_score(world, tmp_path: Path, monkeypatch, capsys) -> None:
    from federated_v2.server_app import run_server

    monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / "private"))
    results = run_server(FakeGrid(N), dict(RUN_CONFIG, targets="both"))
    assert "test_ndcg10" in results["summary"]["overall"]                # scored and written to the results file
    printed = capsys.readouterr().out
    assert "valid NDCG@10" in printed and "test NDCG" not in printed and "test HR" not in printed
    assert "test lists scored: not shown" in printed


def test_the_round_logger_survives_a_round_without_finite_scores(capsys) -> None:
    from federated_v2.server_app import _log_round

    _log_round({"round": 3, "num_rounds": 9, "train_loss": 0.5,
                "in_loop": {"round": 3, "n": 4, "valid_hr10": None, "valid_ndcg10": None}})
    assert "round 3/9" in capsys.readouterr().out


def test_discovery_needs_every_user_exactly_once(world) -> None:
    assert discover(FakeGrid(N), N) == {u: 1000 + 7 * u for u in range(N)}
    with pytest.raises(RuntimeError, match=r"\b9\b"):
        discover(FakeGrid(N, hide_user=9), N)


def test_every_run_config_key_the_server_reads_is_declared() -> None:
    module_dir = Path(__file__).resolve().parents[1]
    with open(module_dir / "pyproject.toml", "rb") as handle:
        project = tomllib.load(handle)
    config = project["tool"]["flwr"]["app"]["config"]
    source = (module_dir / "federated_v2" / "server_app.py").read_text()
    import re

    read = set(re.findall(r'_(?:text|integer|number|flag)\(cfg, "([a-z0-9-]+)"\)', source))
    assert len(read) >= 13 and read <= set(config), sorted(read - set(config))
    assert set(RUN_CONFIG) == set(config)                  # the functional test above uses every declared key
    assert (config["targets"], config["save-states"], config["torch-threads"], config["unpinned"]) == ("valid", "none", 1, False)
    assert project["tool"]["flwr"]["app"]["components"] == {
        "serverapp": "federated_v2.server_app:app", "clientapp": "federated_v2.client_app:app"}
    simulation = project["tool"]["flwr"]["federations"]["local-simulation"]["options"]
    assert simulation["num-supernodes"] == 6040
    assert simulation["backend"]["client-resources"] == {"num-cpus": 1, "num-gpus": 0.0}
    assert simulation["backend"]["init-args"]["num-cpus"] == 8   # the driver is the bottleneck: no pool over every core


class _FakeWandb:
    class AlertLevel:
        INFO, WARN = "INFO", "WARN"

    def __init__(self) -> None:
        self.calls, self.summary = [], {}

    def init(self, **kwargs):
        self.calls.append(("init", kwargs))
        return self

    def log(self, payload, step=None):
        self.calls.append(("log", dict(payload), step))

    def alert(self, title, text, level=None):
        self.calls.append(("alert", title, text, level))

    def finish(self, exit_code=0):
        self.calls.append(("finish", exit_code))


def test_the_server_logs_every_round_to_wandb_without_changing_the_result(world, tmp_path: Path, monkeypatch) -> None:
    import federated_v2.wandb_logging as wandb_logging
    from federated_v2.server_app import run_server

    fake = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    tables = {}
    for enabled in (False, True):
        monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / f"results_{enabled}"))
        monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / f"private_{enabled}"))
        results = run_server(FakeGrid(N), dict(RUN_CONFIG, **{"wandb-enabled": enabled}))
        run_dir = tmp_path / f"results_{enabled}" / "personalized" / results["config"]["run_id"]
        tables[enabled] = ((run_dir / "per_user.csv").read_bytes(), results["final_global_sha256"])
    assert tables[False] == tables[True]                       # logging takes no part in the result
    kinds = [call[0] for call in fake.calls]
    assert kinds == ["init", "log", "log", "log", "alert", "finish"]     # three rounds
    opened = fake.calls[0][1]
    assert opened["project"] == "federated-cf-protocol-v2" and opened["entity"] is None
    assert opened["name"].startswith("personalized-seed") and str(SEED) in opened["name"]
    assert opened["config"]["method"] == "personalized" and opened["config"]["hparams"]["lr"] == 0.05
    assert opened["config"]["transport"] == "flower" and "bundle_contract" in opened["config"]
    assert [call[2] for call in fake.calls[1:4]] == [1, 2, 3]
    assert fake.calls[4][1].startswith("[OK]") and fake.summary["status"] == "ok"


def test_a_crashed_run_tells_wandb_before_the_error_goes_on(world, tmp_path: Path, monkeypatch) -> None:
    import federated_v2.server_app as server_app
    import federated_v2.wandb_logging as wandb_logging

    fake = _FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / "private"))

    def broken(*args, **kwargs):
        raise RuntimeError("user 5 answered with an error")

    monkeypatch.setattr(server_app, "run_protocol_v2", broken)
    with pytest.raises(RuntimeError, match="user 5"):
        server_app.run_server(FakeGrid(N), dict(RUN_CONFIG, **{"wandb-enabled": True, "wandb-run-name": "my-run"}))
    assert fake.calls[0][1]["name"] == "my-run"
    assert fake.calls[-2][0] == "alert" and fake.calls[-2][1].startswith("[CHECK]") and "user 5" in fake.calls[-2][2]
    assert fake.calls[-1] == ("finish", 1)


def test_the_wandb_switch_is_read_strictly(world, tmp_path: Path, monkeypatch) -> None:
    from federated_v2.server_app import run_server

    monkeypatch.setenv("FEDREC_V2_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("FEDREC_V2_PRIVATE_DIR", str(tmp_path / "private"))
    with pytest.raises(TypeError, match="wandb-enabled"):
        run_server(FakeGrid(N), dict(RUN_CONFIG, **{"wandb-enabled": "true"}))
