"""W&B logging of the protocol v2 Flower app: live metrics and the end-of-run alert, never part of a result."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pytest

import federated_v2.wandb_logging as wandb_logging
from federated_v2.wandb_logging import WandbLog, alert_for


class FakeWandb:
    """Records what would be sent; ``fail`` names the calls that raise (W&B offline)."""

    class AlertLevel:
        INFO, WARN = "INFO", "WARN"

    def __init__(self, fail: Tuple[str, ...] = ()) -> None:
        self.calls: List[Tuple[Any, ...]] = []
        self.summary: Dict[str, Any] = {}
        self.fail = set(fail)

    def init(self, **kwargs):
        self.calls.append(("init", kwargs))
        return self

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail:
            raise RuntimeError(f"wandb {name} failed")

    def log(self, payload, step=None):
        self._maybe_fail("log")
        self.calls.append(("log", dict(payload), step))

    def alert(self, title, text, level=None):
        self._maybe_fail("alert")
        self.calls.append(("alert", title, text, level))

    def finish(self, exit_code=0):
        self._maybe_fail("finish")
        self.calls.append(("finish", exit_code))


def _results(status: str = "ok", with_test: bool = False) -> Dict[str, Any]:
    overall = {"n": 6040, "valid_ndcg10": 0.31, "valid_hr10": 0.55}
    sparse = {"n": 809, "valid_ndcg10": 0.33, "valid_hr10": 0.6}
    if with_test:
        overall.update(test_ndcg10=0.29, test_hr10=0.52)
        sparse.update(test_ndcg10=0.3, test_hr10=0.56)
    return {
        "status": status, "method": "personalized",
        "config": {"run_seed": 42, "run_id": "20261216-000000-abcdef", "num_rounds": 100, "targets": "both" if with_test else "valid"},
        "summary": {"overall": overall, "sparse": sparse} if status == "ok" else None,
        "never_sampled_users": [3, 9], "nonfinite_users": [] if status == "ok" else [5], "warnings": [],
        "failed_round": None if status == "ok" else 7, "failure": None if status == "ok" else "non-finite",
        "wall_clock_seconds": 900.0,
    }


def test_nothing_is_imported_or_sent_when_logging_is_off(monkeypatch) -> None:
    def forbidden():
        raise AssertionError("wandb must not be imported when logging is off")

    monkeypatch.setattr(wandb_logging, "_import_wandb", forbidden)
    log = WandbLog.start(False, "project", "", "name", {"a": 1})
    assert not log.active
    log.round({"round": 1, "num_rounds": 2, "train_loss": 0.5, "in_loop": None})
    log.finished(_results(), "/results")
    log.failed(RuntimeError("x"))


def test_a_run_is_opened_with_its_project_name_and_configuration(monkeypatch) -> None:
    fake = FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "federated-cf-protocol-v2", "", "personalized-seed42", {"method": "personalized", "lr": 0.02})
    assert log.active
    assert fake.calls == [("init", {"project": "federated-cf-protocol-v2", "entity": None, "name": "personalized-seed42",
                                    "config": {"method": "personalized", "lr": 0.02}})]
    WandbLog.start(True, "p", "a-team", "", {})
    assert fake.calls[-1][1]["entity"] == "a-team" and fake.calls[-1][1]["name"] is None


def test_rounds_are_logged_with_their_index_and_without_missing_scores(monkeypatch) -> None:
    fake = FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "p", "", "n", {})
    log.round({"round": 4, "num_rounds": 100, "train_loss": 0.61, "in_loop": None})
    log.round({"round": 5, "num_rounds": 100, "train_loss": 0.6,
               "in_loop": {"round": 5, "n": 604, "valid_ndcg10": 0.21, "valid_hr10": None}})
    assert fake.calls[1:] == [
        ("log", {"train/loss": 0.61}, 4),
        ("log", {"train/loss": 0.6, "inloop/n": 604, "inloop/valid_ndcg10": 0.21}, 5),
    ]
    # a run that scores the test lists has test scores in its in-loop rows: they are never sent
    log.round({"round": 10, "num_rounds": 100, "train_loss": 0.5,
               "in_loop": {"round": 10, "n": 604, "valid_ndcg10": 0.25, "valid_hr10": 0.4,
                           "test_ndcg10": 0.24, "test_hr10": 0.39}})
    assert fake.calls[-1] == ("log", {"train/loss": 0.5, "inloop/n": 604, "inloop/valid_ndcg10": 0.25,
                                      "inloop/valid_hr10": 0.4}, 10)


def test_a_finished_run_writes_its_summary_sends_an_ok_alert_and_closes(monkeypatch) -> None:
    fake = FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "p", "", "n", {})
    log.finished(_results(with_test=True), "/results/personalized/run")
    assert fake.summary["status"] == "ok" and fake.summary["last/valid_ndcg10"] == 0.31
    assert fake.summary["last/sparse/valid_ndcg10"] == 0.33 and fake.summary["never_sampled_users"] == 2
    assert fake.summary["test_lists_scored"] is True
    assert not any("test_ndcg" in key or "test_hr" in key for key in fake.summary)      # no test score leaves the machine
    kind, title, text, level = fake.calls[-2]
    assert kind == "alert" and title.startswith("[OK]") and "personalized" in title and "42" in title
    assert level == "INFO" and "/results/personalized/run" in text and "0.3100" in text
    assert "0.29" not in text and "0.52" not in text and "0.56" not in text
    assert fake.calls[-1] == ("finish", 0)


def test_an_invalid_run_sends_a_check_alert(monkeypatch) -> None:
    fake = FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "p", "", "n", {})
    log.finished(_results(status="invalid_nonfinite"), "/results/run")
    kind, title, text, level = fake.calls[-2]
    assert title.startswith("[CHECK]") and "invalid_nonfinite" in title and level == "WARN"
    assert "round 7" in text and fake.calls[-1] == ("finish", 1)


def test_a_crashed_run_sends_a_check_alert_and_closes_with_an_error(monkeypatch) -> None:
    fake = FakeWandb()
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "p", "", "personalized-seed42", {})
    log.failed(RuntimeError("client 17 answered with an error"))
    kind, title, text, level = fake.calls[-2]
    assert title.startswith("[CHECK]") and "personalized-seed42" in title and level == "WARN"
    assert "client 17 answered with an error" in text and fake.calls[-1] == ("finish", 1)


@pytest.mark.parametrize("broken", ["log", "alert", "finish"])
def test_a_failing_wandb_call_never_reaches_the_run(monkeypatch, broken: str, capsys) -> None:
    fake = FakeWandb(fail=(broken,))
    monkeypatch.setattr(wandb_logging, "_import_wandb", lambda: fake)
    log = WandbLog.start(True, "p", "", "n", {})
    log.round({"round": 1, "num_rounds": 2, "train_loss": 0.5, "in_loop": None})
    log.finished(_results(), "/results/run")
    assert "wandb" in capsys.readouterr().out.lower()


def test_the_alert_never_names_a_test_score() -> None:
    """Registered rule of the final runs: no automatic channel shows a test number of a single run."""
    title, text, level = alert_for(_results(with_test=False), "/r")
    assert "test" not in text.lower() and "0.3100" in text and level == "INFO"
    title, text, level = alert_for(_results(with_test=True), "/r")
    assert "0.3100" in text and "sparse" in text and "test lists scored: not shown" in text
    assert not any(value in text for value in ("0.2900", "0.5200", "0.3000", "0.5600"))
