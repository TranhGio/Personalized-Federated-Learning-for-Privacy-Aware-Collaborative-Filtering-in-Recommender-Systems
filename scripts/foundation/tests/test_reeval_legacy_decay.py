"""A run is re-scored with the weight-decay behaviour it was trained with.

Runs made before 2026-12-15 were trained with optimizer-level weight decay and
their ``results.json`` has no ``legacy_dense_weight_decay`` key. The calibration
replay of ``scripts/thesis/reeval.py`` must reproduce that behaviour for them and
follow the recorded flag for later runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(_REPO_ROOT / "scripts"),
    str(_REPO_ROOT / "scripts" / "foundation"),
    str(_REPO_ROOT / "federated-personalized-cf"),
    str(_REPO_ROOT / "federated-pfedrec"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from thesis.reeval import (  # noqa: E402
    PersonalizedAdapter,
    ReevalConfig,
    UserEvalData,
    dump_json,
    resolve_config,
)

NUM_ITEMS, DIM = 40, 8
USER = 2
POSITIVES = [3, 7, 11, 19, 23, 31]
TEST_ITEM = 5


def _run_dir(tmp_path: Path, module: str, federated_config: Dict[str, Any]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    results = {
        "federated_config": federated_config,
        "final_metrics": {"final_eval_round_index": 101},
        "training_rounds": 100,
        "_manifest": {
            "run_id": "r", "module": module, "run_seed": 42, "split_hash": "abc",
            "num_train_negatives": 1, "num_eval_negatives": 99,
        },
    }
    (run_dir / "results.json").write_text(json.dumps(results))
    return run_dir


_BPR_CONFIG = {"model_type": "bpr", "embedding_dim": 64, "dropout": 0.1, "learning_rate": 0.005}


def test_run_without_the_flag_is_treated_as_legacy(tmp_path: Path) -> None:
    cfg = resolve_config(_run_dir(tmp_path, "personalized", dict(_BPR_CONFIG)), module="personalized")
    assert cfg.legacy_dense_weight_decay is True
    assert cfg.weight_decay == 1e-5


def test_run_with_the_flag_follows_it(tmp_path: Path) -> None:
    fed = dict(_BPR_CONFIG, legacy_dense_weight_decay=False, weight_decay=0.001)
    cfg = resolve_config(_run_dir(tmp_path, "personalized", fed), module="personalized")
    assert cfg.legacy_dense_weight_decay is False
    assert cfg.weight_decay == 0.001


def test_pfedrec_config_does_not_use_the_flag(tmp_path: Path) -> None:
    fed = {"latent_dim": 32, "lr": 0.1, "lr_eta": 80}
    cfg = resolve_config(_run_dir(tmp_path, "pfedrec", fed), module="pfedrec")
    assert cfg.legacy_dense_weight_decay is False


def _item_rows_changed_by_calibration(tmp_path: Path, legacy: bool) -> int:
    from federated_personalized_cf.models.bpr_mf import BPRMF

    cfg = ReevalConfig(
        run_dir=tmp_path, run_id="r", run_seed=42, eval_round_num=101,
        model_type="bpr", embedding_dim=DIM, dropout=0.0, lr=0.05, weight_decay=5.0,
        num_train_negatives=1, num_eval_negatives=99, reuse_cache=False, split_hash="abc",
        batch_size=4, legacy_dense_weight_decay=legacy,
    )
    user = UserEvalData(
        pid=USER,
        train_items=np.asarray(POSITIVES, dtype=np.int64),
        train_ratings=np.full(len(POSITIVES), 4.0, dtype=np.float32),
        test_item=TEST_ITEM,
        test_rating=4.0,
        exclude_items=np.asarray(sorted(POSITIVES + [TEST_ITEM]), dtype=np.int64),
        user_group="sparse",
    )
    torch.manual_seed(0)
    model = BPRMF(num_users=5, num_items=NUM_ITEMS, embedding_dim=DIM, dropout=0.0)
    before = model.item_embeddings.weight.detach().clone()
    PersonalizedAdapter(cfg, cache_base_dir=tmp_path).calibrate(model, user, cfg, "cpu")
    changed = (model.item_embeddings.weight.detach() != before).any(dim=1)
    return int(changed.sum())


def test_calibration_replay_uses_the_recorded_behaviour(tmp_path: Path) -> None:
    assert _item_rows_changed_by_calibration(tmp_path, legacy=True) == NUM_ITEMS
    assert _item_rows_changed_by_calibration(tmp_path, legacy=False) <= 2 * len(POSITIVES)


def test_missing_flag_is_announced_and_a_present_flag_is_not(tmp_path: Path, capsys) -> None:
    resolve_config(_run_dir(tmp_path, "personalized", dict(_BPR_CONFIG)), module="personalized")
    assert "legacy_dense_weight_decay" in capsys.readouterr().out
    (tmp_path / "run" / "results.json").unlink()
    (tmp_path / "run").rmdir()
    fed = dict(_BPR_CONFIG, legacy_dense_weight_decay=False, weight_decay=0.0)
    resolve_config(_run_dir(tmp_path, "personalized", fed), module="personalized")
    assert "legacy_dense_weight_decay" not in capsys.readouterr().out


def _config(tmp_path: Path, **extra) -> ReevalConfig:
    return ReevalConfig(
        run_dir=tmp_path, run_id="r", run_seed=42, eval_round_num=101,
        model_type="bpr", embedding_dim=DIM, dropout=0.0, lr=0.05, weight_decay=1e-5,
        num_train_negatives=1, num_eval_negatives=99, reuse_cache=False, split_hash="abc", **extra,
    )


def test_a_config_built_without_the_flag_is_legacy(tmp_path: Path) -> None:
    assert _config(tmp_path).legacy_dense_weight_decay is True


def test_output_records_the_resolved_weight_decay_and_flag(tmp_path: Path) -> None:
    globals_path = tmp_path / "global_state_best.pt"
    globals_path.write_bytes(b"x")
    out = dump_json(
        _config(tmp_path, legacy_dense_weight_decay=False), module="personalized", variant="cached",
        globals_kind="best", globals_path=globals_path, metrics={}, device="cpu",
        limit_users=None, cache_dir=None, out_dir=tmp_path / "out",
    )
    with open(out) as handle:
        payload = json.load(handle)
    assert payload["weight_decay"] == 1e-5
    assert payload["legacy_dense_weight_decay"] is False
