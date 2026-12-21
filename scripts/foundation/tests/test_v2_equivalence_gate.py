"""The equivalence gate of protocol v2 (``scripts/thesis/v2_equivalence_gate.py``): option ``--flower-config``.

README ``results/federated_v2/final_runs/README.md`` section 14.1, P7 and section 14.3 (the fourth gate runs the
Flower run with the keys of the final runs). The keys go into the Flower run's ``--run-config`` only, never into
the lean run; a key that would score the test lists, or that the gate sets itself, is refused before anything
runs. The slow test runs a real one-method gate on the pinned bundle (validation lists only) and reads the keys
back from ``results.json``; it is skipped with ``FEDREC_SKIP_SLOW=1``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from thesis import v2_equivalence_gate as gate  # noqa: E402

FINAL_KEYS = ('save-states="all" wandb-enabled=true wandb-project="federated-cf-protocol-v2" '
              'wandb-entity="vinh-federated-learning"')


@pytest.fixture
def recorded(monkeypatch) -> List[List[str]]:
    """Replace the two subprocess runs by a recorder that leaves the files a finished run leaves."""
    commands: List[List[str]] = []

    def fake_run(command: List[str], cwd: Path, env: Dict[str, str], log: Path) -> None:
        commands.append(list(command))
        if "--run-config" in command:
            run_dir = Path(env["FEDREC_V2_RESULTS_DIR"]) / command[command.index("--run-config") + 1].split('"')[1] \
                / "20261216-000000-abcdef"
        else:
            run_dir = Path(command[command.index("--out") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "results.json").write_text(json.dumps({"status": "ok"}))

    def fake_compare(lean_dir: Path, flower_dir: Path, min_repeats: int) -> Dict[str, Any]:
        return {"identical": True, "per_user_csv_identical": True, "different_result_keys": [],
                "users_trained_more_than_once": 12}

    monkeypatch.setattr(gate, "_run", fake_run)
    monkeypatch.setattr(gate, "compare", fake_compare)
    monkeypatch.setattr(gate.shutil, "which", lambda name: "/usr/bin/flwr")
    return commands


def _flower(commands: List[List[str]]) -> List[str]:
    return next(c for c in commands if "--run-config" in c)


def _lean(commands: List[List[str]]) -> List[str]:
    return next(c for c in commands if "fedrec_foundation.v2.lean_run" in c)


def test_flower_config_keys_reach_the_flower_run_config_and_never_the_lean_run(tmp_path, recorded) -> None:
    out = tmp_path / "gate"
    code = gate.main(["--out", str(out), "--methods", "personalized", "--flower-config", FINAL_KEYS,
                      "--flower-config", 'run-label="gate-final-keys"'])
    assert code == 0
    run_config = _flower(recorded)[_flower(recorded).index("--run-config") + 1]
    assert run_config.endswith(" " + FINAL_KEYS + ' run-label="gate-final-keys"')
    assert run_config.startswith('method="personalized" run-seed=38 ')
    lean = " ".join(_lean(recorded))
    for word in ("save-states", "wandb", "run-label", "save_states"):
        assert word not in lean
    settings = json.loads((out / "GATE.json").read_text())["settings"]
    assert settings["flower_config"] == [FINAL_KEYS, 'run-label="gate-final-keys"']


def test_without_flower_config_the_flower_run_config_is_unchanged(tmp_path, recorded) -> None:
    assert gate.main(["--out", str(tmp_path / "gate"), "--methods", "baseline"]) == 0
    run_config = _flower(recorded)[_flower(recorded).index("--run-config") + 1]
    assert run_config == ('method="baseline" run-seed=38 num-server-rounds=3 fraction-train=0.02 eval-every=1 '
                          'item-aggregation="mean" hparams=""')
    assert json.loads((tmp_path / "gate" / "GATE.json").read_text())["settings"]["flower_config"] == []


def test_validation_lists_only_is_accepted(tmp_path, recorded) -> None:
    assert gate.main(["--out", str(tmp_path / "gate"), "--methods", "baseline", "--flower-config", 'targets="valid"']) == 0
    assert 'targets="valid"' in _flower(recorded)[-1]


@pytest.mark.parametrize("value, word", [
    ('targets="both"', "targets"),
    ('save-states="all" targets="both"', "targets"),
    ('method="baseline"', "gate sets"),
    ('hparams="lr=1"', "gate sets"),
    ("run-seed=7", "gate sets"),
    ('item-aggregation="rowwise"', "gate sets"),
    ("no-such-key=1", "not a run-config key"),
    ("save-states=all", "quoted"),
    ('save-states="all" save-states="last"', "twice"),
    ("save-states", "space-separated key=value pairs"),
    ('save-states="all"x', "space-separated key=value pairs"),
    ('save-states="all"run-label="x"', "space-separated key=value pairs"),
    ("", "space-separated key=value pairs"),
])
def test_a_forbidden_or_malformed_key_is_refused_before_anything_runs(tmp_path, recorded, capsys, value, word) -> None:
    out = tmp_path / "gate"
    with pytest.raises(SystemExit) as stop:
        gate.main(["--out", str(out), "--methods", "baseline", "--flower-config", value])
    assert stop.value.code == 2
    assert word in capsys.readouterr().err
    assert recorded == [] and not out.exists()


def test_the_same_key_in_two_options_is_refused(tmp_path, recorded, capsys) -> None:
    with pytest.raises(SystemExit):
        gate.main(["--out", str(tmp_path / "g"), "--flower-config", 'save-states="all"',
                   "--flower-config", 'save-states="none"'])
    assert "twice" in capsys.readouterr().err and recorded == []


def test_the_accepted_keys_are_those_of_the_app() -> None:
    keys = gate.app_config_keys()
    assert {"targets", "save-states", "wandb-enabled", "wandb-project", "wandb-entity", "run-label",
            "message-timeout", "torch-threads", "unpinned"} <= keys
    assert set(gate.GATE_OWNED_KEYS) <= keys


def test_parse_flower_config_keeps_the_order_and_the_quotes() -> None:
    pairs = gate.parse_flower_config([FINAL_KEYS, "message-timeout=1800"])
    assert pairs == [("save-states", '"all"'), ("wandb-enabled", "true"), ("wandb-project", '"federated-cf-protocol-v2"'),
                     ("wandb-entity", '"vinh-federated-learning"'), ("message-timeout", "1800")]


@pytest.mark.skipif(os.environ.get("FEDREC_SKIP_SLOW") == "1",
                    reason="a real Flower simulation with 6040 nodes (about two minutes); skipped with FEDREC_SKIP_SLOW=1")
def test_slow_a_real_gate_passes_the_keys_to_the_flower_run_only(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    out = tmp_path / "gate"
    code = gate.main(["--out", str(out), "--methods", "personalized",
                      "--flower-config", 'save-states="all" run-label="p7-gate" wandb-enabled=false'])
    report = json.loads((out / "GATE.json").read_text())
    assert code == 0 and report["passed"] is True, report
    flower = json.loads(next((out / "flower" / "personalized").glob("*/results.json")).read_text())
    lean = json.loads((out / "lean" / "personalized" / "results.json").read_text())
    assert flower["config"]["save_states"] == "all" and flower["config"]["run_label"] == "p7-gate"
    assert lean["config"]["save_states"] == "none" and lean["config"]["run_label"] == ""
    assert flower["config"]["targets"] == lean["config"]["targets"] == "valid"
    assert not any("test" in key for key in flower["summary"]["overall"])
    assert sorted(p.name for p in next((out / "flower" / "personalized").iterdir()).glob("global_state_round_*.pt")) == [
        "global_state_round_001.pt", "global_state_round_002.pt", "global_state_round_003.pt"]
