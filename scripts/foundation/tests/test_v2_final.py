"""The tool of the registered final runs of protocol v2 (``scripts/thesis/v2_final.py``).

README ``results/federated_v2/final_runs/README.md`` section 14.1: P1 (``plan``), P4 (``crosscheck``),
P5 (``analyse``). Synthetic inputs only: a synthetic tuning selection in a throwaway git repository, tiny
real lean runs on a synthetic bundle, and synthetic per-user tables of fifteen items on a synthetic bundle
with the three user groups. The only real-data computation is ItemPop (no trained model) for K14.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from fedrec_foundation.hashing import sha256_file  # noqa: E402
from fedrec_foundation.mapping import CanonicalMapping, save_mapping  # noqa: E402
from fedrec_foundation.v2.bundle import load_bundle_v2, publish_bundle_v2  # noqa: E402
from fedrec_foundation.v2.candidates import build_eval_lists  # noqa: E402
from fedrec_foundation.v2.itempop import itempop_ranks  # noqa: E402
from fedrec_foundation.v2.lean_run import parse_overrides  # noqa: E402
from fedrec_foundation.v2.ranking import hit_at_k, ndcg_at_k, per_user_frame, summarise, write_per_user_csv  # noqa: E402
from fedrec_foundation.v2.split import build_split_v2  # noqa: E402
from fedrec_foundation.v2.testing import publish_synthetic_bundle  # noqa: E402
from thesis import gate_stats, v2_final  # noqa: E402

CONFIGURATIONS = ("baseline", "personalized", "pfedrec", "adaptive_sum", "adaptive_module")
METHOD = {"baseline": "baseline", "personalized": "personalized", "pfedrec": "pfedrec",
          "adaptive_sum": "adaptive", "adaptive_module": "adaptive"}
SEEDS = (42, 43, 44)
README_REL = "results/federated_v2/final_runs/README.md"
SELECTED_REL = "results/federated_v2/tuning_seed7/runs/SELECTED.json"
RUNS_REL = "results/federated_v2/final_runs/runs"
REGISTRATION_REF = "refs/remotes/origin/registration/v2-final-runs"

# The command lines of README section 3, copied literally (placeholders <m>, <S>, <A>, <H>, <c>, $R).
FLOWER_TEMPLATE = (
    'method="<m>" run-seed=<S> num-server-rounds=100 fraction-train=0.1 eval-every=5 weight-policy="" '
    'item-aggregation="<A>" targets="both" save-states="all" hparams="<H>" torch-threads=1 '
    'run-label="final_runs/<c>/seed<S>" unpinned=false message-timeout=1800 wandb-enabled=true '
    'wandb-project="federated-cf-protocol-v2" wandb-entity="vinh-federated-learning"'
)
LEAN_TEMPLATE = (
    "python -m fedrec_foundation.v2.lean_run --method <m> --seed <S> --rounds 100 --fraction-train 0.1 --eval-every 5 "
    "--item-aggregation <A> --targets both --save-states none --threads 1 --out <repo>/$R/lean"
)

# A synthetic tuning selection (README section 2.3: fixed values of the configuration first, then the axes).
SETTINGS: Dict[str, Dict[str, Any]] = {
    "baseline": {"local_epochs": 4, "lr": 0.02},
    "personalized": {"local_epochs": 16, "lr": 0.08},
    "pfedrec": {"local_epochs": 1, "lr": 0.4, "lr_eta": 20},
    "adaptive_sum": {"fusion_init": "sum", "local_epochs": 4, "lr": 0.005},
    "adaptive_module": {"fusion_init": "module", "local_epochs": 1, "lr": 0.00125},
}
AGGREGATION = {"baseline": "rowwise", "personalized": "mean", "pfedrec": "mean", "adaptive_sum": "mean",
               "adaptive_module": "rowwise"}
POINT = {"baseline": "k4_lr0.02_rowwise", "personalized": "k16_lr0.08_mean", "pfedrec": "k1_lr0.4_eta20",
         "adaptive_sum": "k4_lr0.005_mean", "adaptive_module": "k1_lr0.00125_rowwise"}
WALL = {"baseline": 1234.5, "personalized": 600.0, "pfedrec": 2000.25, "adaptive_sum": 20000.0, "adaptive_module": 100.0}
EDGE = {"baseline": "interior", "personalized": "high", "pfedrec": "interior", "adaptive_sum": "low",
        "adaptive_module": "low"}
ABOVE = {"baseline": True, "personalized": True, "pfedrec": True, "adaptive_sum": True, "adaptive_module": False}


def _fmt(value: Any) -> str:
    """The formatting of ``v2_tuning._format`` (how the tuning table writes a hyper-parameter)."""
    if isinstance(value, (list, tuple)):
        return ",".join(str(int(v)) for v in value)
    return str(value)


def _effective(configuration: str, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The hyper-parameters a run records (``effective_hparams``): defaults plus the selected settings."""
    s = dict(SETTINGS[configuration] if settings is None else settings)
    if configuration == "pfedrec":
        return {"latent_dim": 32, "local_epochs": s["local_epochs"], "lr": s["lr"], "lr_eta": float(s["lr_eta"]),
                "batch_size": 256, "num_negatives": 4}
    if configuration.startswith("adaptive"):
        return {"embedding_dim": 64, "mlp_hidden_dims": [512, 256, 128], "dropout": 0.1,
                "local_epochs": s["local_epochs"], "lr": s["lr"], "batch_size": 256, "num_negatives": 1,
                "prototype_momentum": 0.9, "fusion_init": s["fusion_init"]}
    return {"embedding_dim": 64, "dropout": 0.1, "local_epochs": s["local_epochs"], "lr": s["lr"],
            "batch_size": 256, "num_negatives": 1}


def _axes(configuration: str) -> Dict[str, Dict[str, Any]]:
    return {key: {"value": value, "lowest": key == "lr" and EDGE[configuration] == "low",
                  "highest": (key == "lr" and EDGE[configuration] == "high") or (key == "local_epochs" and value == 16)}
            for key, value in SETTINGS[configuration].items() if key != "fusion_init"}


def _selection() -> Dict[str, Any]:
    selected = {}
    for c in CONFIGURATIONS:
        selected[c] = {
            "point": POINT[c], "settings": SETTINGS[c], "item_aggregation": AGGREGATION[c],
            "valid_ndcg10": 0.3, "valid_ndcg10_se": 0.004, "valid_hr10": 0.5,
            "by_group": {"sparse": 0.35, "medium": 0.31, "dense": 0.27},
            "above_itempop": ABOVE[c], "difference_to_itempop": {"mean": 0.05, "se": 0.004, "n": 6040},
            "edge": EDGE[c], "axes": _axes(c), "valid_points": 24, "invalid_points": 0,
            "runner_up": "decoy", "difference_to_runner_up": {"mean": 0.001, "se": 0.001, "n": 6040},
        }
    payload = {"grid": "synthetic", "grid_file": "GRID.json", "grid_sha256": "0" * 64, "seed": 7, "rule": "synthetic",
               "grid_already_extended": True, "provenance": {"hostname": ["synthetic"]},
               "itempop": {"overall": {"n": 6040, "valid_hr10": 0.461093, "valid_ndcg10": 0.24960448}},
               "selected": selected, "selection_on_edge": {"low": True, "high": True}, "extension_sides": ["low"]}
    return json.loads(json.dumps(payload))          # a copy: a test that edits it must not edit SETTINGS


def _tuning_table() -> pd.DataFrame:
    rows = []
    for c in CONFIGURATIONS:
        decoy = dict(SETTINGS[c])
        decoy["lr"] = decoy["lr"] * 2
        for point, wall, settings in (("decoy", 99.0, decoy), (POINT[c], WALL[c], SETTINGS[c])):
            row: Dict[str, Any] = {"configuration": c, "method": METHOD[c], "point": point, "extension": "",
                                   "item_aggregation": AGGREGATION[c]}
            row.update({f"hp_{k}": _fmt(v) for k, v in _effective(c, settings).items()})
            row.update({"status": "ok", "wall_clock_seconds": wall, "valid_ndcg10": 0.3})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# a throwaway git repository with the registration and the tuning selection
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
         "-c", "core.hooksPath=/dev/null", *args],
        cwd=str(repo), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _write_tuning(repo: Path, selection: Optional[Dict[str, Any]] = None) -> Tuple[Path, Path]:
    tuning = repo / "results/federated_v2/tuning_seed7/runs"
    tuning.mkdir(parents=True, exist_ok=True)
    (tuning / "SELECTED.json").write_text(json.dumps(selection or _selection(), indent=2) + "\n")
    _tuning_table().to_csv(tuning / "TUNING_TABLE.csv", index=False)
    return tuning / "SELECTED.json", tuning / "TUNING_TABLE.csv"


def _readme(rule_note: str = "", changelog: str = "") -> str:
    """A registration README with the section headings the tool reads (rules = sections 5 to 9)."""
    return ("# Registration (synthetic)\n\n## 4. Items\nfifteen items\n\n## 5. Scoring\nNDCG@10 from the rank\n\n"
            f"## 6. Statistics\nthree conditions{rule_note}\n\n## 7. Rules\nverdicts\n\n## 8. Checks\nK0-K17\n\n"
            "## 9. Predictions\nF1-F10\n\n## 10. Diagnostics\nlearning curves\n\n## 15. Changelog\n" + changelog)


def _rules(text: str) -> str:
    """Sections 5 to 9: from the line starting '## 5.' up to, not including, the line starting '## 10.'."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("## 5."))
    end = next(i for i, line in enumerate(lines) if line.startswith("## 10."))
    return "".join(lines[start:end])


def _registered_repo(root: Path) -> Dict[str, Any]:
    """README committed (REG) and pushed to the registration branch, then the tuning table (S_ADD)."""
    repo = root / "repo"
    (repo / README_REL).parent.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / README_REL).write_text(_readme())
    reg = _commit_all(repo, "registration")
    _git(repo, "update-ref", REGISTRATION_REF, reg)
    selected, table = _write_tuning(repo)
    s_add = _commit_all(repo, "tuning table")
    return {"repo": repo, "reg": reg, "s_add": s_add, "selected": selected, "table": table}


def _plan_args(info: Dict[str, Any], out: Path, registration: Optional[str] = None) -> List[str]:
    return ["plan", "--selected", str(info["selected"]), "--table", str(info["table"]),
            "--registration", registration or info["reg"], "--out", str(out)]


def _built_plan(tmp_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    info = _registered_repo(tmp_path)
    out = tmp_path / "PLAN.json"
    assert v2_final.main(_plan_args(info, out)) == 0
    return info, json.loads(out.read_text())


# ---------------------------------------------------------------------------
# P1: plan
# ---------------------------------------------------------------------------


def test_plan_lists_the_fifteen_items_in_the_registered_order(tmp_path: Path) -> None:
    _, plan = _built_plan(tmp_path)
    order = [(s, c) for s in SEEDS for c in CONFIGURATIONS]           # README section 4: seed 42 first, GRID order
    assert [(r["index"], r["configuration"], r["method"], r["seed"]) for r in plan["runs"]] == \
        [(i + 1, c, METHOD[c], s) for i, (s, c) in enumerate(order)]
    assert [r["results_dir"] for r in plan["runs"]] == [f"{RUNS_REL}/{c}/seed{s}" for s, c in order]


def test_plan_hparams_parse_back_to_the_selected_settings(tmp_path: Path) -> None:
    _, plan = _built_plan(tmp_path)
    for run in plan["runs"]:
        c = run["configuration"]
        assert parse_overrides(run["hparams"].split()) == run["settings"] == SETTINGS[c]
        assert list(run["settings"]) == list(SETTINGS[c])              # the key order of SELECTED.json is kept
    by_name = {r["configuration"]: r for r in plan["runs"]}
    assert by_name["adaptive_sum"]["hparams"] == "fusion_init=sum local_epochs=4 lr=0.005"
    assert by_name["pfedrec"]["hparams"] == "local_epochs=1 lr=0.4 lr_eta=20"


def test_plan_copies_the_aggregation_the_flags_and_the_tuning_wall_clock(tmp_path: Path) -> None:
    info, plan = _built_plan(tmp_path)
    for run in plan["runs"]:
        c = run["configuration"]
        assert run["item_aggregation"] == AGGREGATION[c]
        assert run["flags"] == {"edge": EDGE[c], "axes": _axes(c), "above_itempop": ABOVE[c]}
        assert run["tuning_wall_clock_seconds"] == WALL[c]               # the selected row, not the decoy
        flower_seconds = WALL[c] * 883 / 505                            # README section 12
        assert run["expected_minutes"] == pytest.approx(flower_seconds / 60, abs=0.05)
        assert run["timeout_seconds"] == max(86400, math.ceil(3 * flower_seconds))
        assert run["tuning_hparams"] == {k: _fmt(v) for k, v in _effective(c).items()}
        assert run["difference_to_itempop"] == {"mean": 0.05, "se": 0.004, "n": 6040}
    assert {r["timeout_seconds"] for r in plan["runs"] if r["configuration"] == "adaptive_sum"} == \
        {math.ceil(3 * 20000.0 * 883 / 505)}                            # above the 24-hour floor
    selection = json.loads(info["selected"].read_text())
    assert plan["extension_sides"] == ["low"] and plan["selection_on_edge"] == {"low": True, "high": True}
    assert plan["itempop_valid"] == selection["itempop"]
    assert plan["selected_sha256"] == hashlib.sha256(info["selected"].read_bytes()).hexdigest()
    assert plan["selected_file"] == SELECTED_REL
    assert plan["registration_commit"] == info["reg"]
    assert plan["selected_commit"] == info["s_add"] and plan["selected_added_commit"] == info["s_add"]
    assert plan["tuning_registered_commit"] == "5a91cac64f4bc2a3af7cdf4bfba4ca2801709d1f"


def test_plan_is_byte_identical_when_built_twice_and_takes_a_short_commit(tmp_path: Path) -> None:
    info = _registered_repo(tmp_path)
    first, second = tmp_path / "PLAN.json", tmp_path / "PLAN.again.json"
    assert v2_final.main(_plan_args(info, first)) == 0
    assert v2_final.main(_plan_args(info, second, registration=info["reg"][:9])) == 0
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text())["registration_commit"] == info["reg"]


def test_plan_builds_the_registered_flower_and_lean_commands(tmp_path: Path) -> None:
    _, plan = _built_plan(tmp_path)
    for run in plan["runs"]:
        c, s = run["configuration"], str(run["seed"])
        h = " ".join(f"{k}={_fmt(v)}" for k, v in SETTINGS[c].items())
        flower = (FLOWER_TEMPLATE.replace("<m>", METHOD[c]).replace("<S>", s).replace("<A>", AGGREGATION[c])
                  .replace("<H>", h).replace("<c>", c))
        lean = (LEAN_TEMPLATE.replace("<m>", METHOD[c]).replace("<S>", s).replace("<A>", AGGREGATION[c])
                .replace("$R", f"{RUNS_REL}/{c}/seed{s}") + "".join(f" --set {k}={_fmt(v)}" for k, v in SETTINGS[c].items()))
        assert run["flower_run_config"] == flower
        assert run["lean_command"] == lean
        assert 'wandb-entity="vinh-federated-learning"' in run["flower_run_config"]


def _refused(code: int, capsys, *words: str) -> str:
    err = capsys.readouterr().err
    assert code == 3, err
    for word in words:
        assert word in err, err
    return err


def test_plan_refuses_a_selection_without_a_registered_configuration(tmp_path: Path, capsys) -> None:
    info = _registered_repo(tmp_path)
    selection = _selection()
    del selection["selected"]["pfedrec"]
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "a selection without pfedrec")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "pfedrec")
    assert not out.exists()


def test_plan_refuses_an_unknown_configuration(tmp_path: Path, capsys) -> None:
    info = _registered_repo(tmp_path)
    selection = _selection()
    selection["selected"]["adaptive_extra"] = selection["selected"]["adaptive_sum"]
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "a selection with one more configuration")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "adaptive_extra")
    assert not out.exists()


def test_plan_refuses_a_selection_not_committed_in_head(tmp_path: Path, capsys) -> None:
    info = _registered_repo(tmp_path)
    out = tmp_path / "PLAN.json"
    text = info["selected"].read_text()
    info["selected"].write_text(text.replace('"seed": 7', '"seed": 8'))       # edited after the commit
    _refused(v2_final.main(_plan_args(info, out)), capsys, "SELECTED.json")
    info["selected"].write_text(text)
    copy = info["selected"].with_name("SELECTED_copy.json")                   # a file git does not track
    shutil.copy(info["selected"], copy)
    args = _plan_args(info, out)
    args[args.index("--selected") + 1] = str(copy)
    _refused(v2_final.main(args), capsys, "SELECTED_copy.json")
    assert not out.exists()


def test_plan_refuses_a_registration_written_after_the_tuning_table(tmp_path: Path, capsys) -> None:
    """K0 (a): ``git merge-base --is-ancestor S_ADD REG`` must be false."""
    repo = tmp_path / "repo"
    (repo / README_REL).parent.mkdir(parents=True)
    _git(repo, "init", "-q")
    selected, table = _write_tuning(repo)
    _commit_all(repo, "tuning table first")
    (repo / README_REL).write_text(_readme())                        # written after the table
    reg = _commit_all(repo, "registration")
    _git(repo, "update-ref", REGISTRATION_REF, reg)
    info = {"repo": repo, "reg": reg, "selected": selected, "table": table}
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "K0")
    assert not out.exists()


def test_plan_refuses_a_registration_that_is_not_on_the_registration_branch(tmp_path: Path, capsys) -> None:
    """K0 (b): REG must be on origin/registration/v2-final-runs."""
    info = _registered_repo(tmp_path)
    out = tmp_path / "PLAN.json"
    tree = _git(info["repo"], "rev-parse", "HEAD^{tree}")
    orphan = _git(info["repo"], "-c", "user.name=t", "commit-tree", tree, "-m", "unrelated history")
    _git(info["repo"], "update-ref", REGISTRATION_REF, orphan)
    _refused(v2_final.main(_plan_args(info, out)), capsys, "K0", "registration/v2-final-runs")
    _git(info["repo"], "update-ref", "-d", REGISTRATION_REF)
    _refused(v2_final.main(_plan_args(info, out)), capsys, "K0")
    assert not out.exists()


def test_plan_records_the_hash_of_the_rule_sections_and_accepts_edits_outside_them(tmp_path: Path) -> None:
    """K0 (a): sections 5-9 at REG = at HEAD; a changelog line after REG is not a rule change."""
    info = _registered_repo(tmp_path)
    (info["repo"] / README_REL).write_text(_readme(changelog="| 2026-12-16 | 1.1 | commit recorded |\n"))
    _commit_all(info["repo"], "a changelog line after REG")
    out = tmp_path / "PLAN.json"
    assert v2_final.main(_plan_args(info, out)) == 0
    plan = json.loads(out.read_text())
    assert plan["readme_rules_sha256"] == hashlib.sha256(_rules(_readme()).encode("utf-8")).hexdigest()
    assert v2_final.readme_rules(_readme()) == _rules(_readme())


def test_plan_refuses_rule_sections_changed_after_the_registration(tmp_path: Path, capsys) -> None:
    """K0 (a) / README 7.12: a change of sections 5-9 after REG is refused."""
    info = _registered_repo(tmp_path)
    (info["repo"] / README_REL).write_text(_readme(rule_note=", edited after REG"))
    _commit_all(info["repo"], "a rule edited after REG")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "K0", "sections 5-9")
    assert not out.exists()


def test_plan_refuses_a_registration_that_is_not_an_ancestor_of_head(tmp_path: Path, capsys) -> None:
    info = _registered_repo(tmp_path)
    tree = _git(info["repo"], "rev-parse", "HEAD^{tree}")
    side = _git(info["repo"], "commit-tree", tree, "-m", "the same README on another history")
    _git(info["repo"], "update-ref", REGISTRATION_REF, side)
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out, registration=side)), capsys, "K0", "HEAD")
    assert not out.exists()


def test_plan_refuses_settings_that_are_not_the_registered_ones(tmp_path: Path, capsys) -> None:
    """README section 2.3: adaptive_sum is fusion_init=sum, and every configuration has its registered keys."""
    info = _registered_repo(tmp_path)
    selection = _selection()
    selection["selected"]["adaptive_sum"]["settings"]["fusion_init"] = "module"
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "a wrong variant")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "adaptive_sum", "fusion_init")
    selection = _selection()
    selection["selected"]["baseline"]["settings"]["dropout"] = 0.2
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "an unregistered axis")
    _refused(v2_final.main(_plan_args(info, out)), capsys, "baseline")
    assert not out.exists()


def test_plan_refuses_the_module_variant_as_adaptive_sum_even_when_the_table_agrees(tmp_path: Path, capsys) -> None:
    """README 2.3 binds adaptive_sum to fusion_init=sum, whatever the tuning files say."""
    info = _registered_repo(tmp_path)
    selection = _selection()
    selection["selected"]["adaptive_sum"]["settings"]["fusion_init"] = "module"
    selected, table = _write_tuning(info["repo"], selection)
    frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    frame.loc[frame["configuration"] == "adaptive_sum", "hp_fusion_init"] = "module"
    frame.to_csv(table, index=False)
    _commit_all(info["repo"], "both tuning files name the module variant")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "adaptive_sum", "fusion_init", "README 2.3")
    assert not out.exists()


def test_plan_refuses_a_selected_point_that_is_not_in_the_tuning_table(tmp_path: Path, capsys) -> None:
    info = _registered_repo(tmp_path)
    selection = _selection()
    selection["selected"]["personalized"]["point"] = "k99_lr9_mean"
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "a point that was never run")
    out = tmp_path / "PLAN.json"
    _refused(v2_final.main(_plan_args(info, out)), capsys, "personalized", "k99_lr9_mean")
    selection = _selection()
    selection["selected"]["personalized"]["item_aggregation"] = "rowwise"       # the table row says mean
    _write_tuning(info["repo"], selection)
    _commit_all(info["repo"], "another aggregation than the table")
    _refused(v2_final.main(_plan_args(info, out)), capsys, "personalized")
    assert not out.exists()


# ---------------------------------------------------------------------------
# P4: crosscheck (tiny real lean runs on a synthetic bundle)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lean_run(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("crosscheck")
    publish_synthetic_bundle(root / "bundle", num_users=16, num_items=40)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT / "scripts" / "foundation")]
                                        + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    done = subprocess.run(
        [sys.executable, "-m", "fedrec_foundation.v2.lean_run", "--method", "personalized", "--seed", "3",
         "--rounds", "4", "--fraction-train", "0.5", "--eval-every", "2", "--targets", "both",
         "--bundle", str(root / "bundle"), "--unpinned", "--out", str(root / "lean")],
        cwd=str(_REPO_ROOT / "scripts" / "foundation"), env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return root / "lean"


def _pair(tmp_path: Path, source: Path) -> Tuple[Path, Path]:
    lean = tmp_path / "item" / "lean"
    flower = tmp_path / "item" / "flower" / "personalized" / "20261216-000000-abcdef"
    shutil.copytree(source, lean)
    shutil.copytree(source, flower)
    return lean, flower


def _crosscheck(flower: Path, lean: Path, out: Path) -> int:
    return v2_final.main(["crosscheck", "--flower", str(flower), "--lean", str(lean), "--out", str(out)])


def test_crosscheck_of_identical_runs_is_identical_and_records_both_table_hashes(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    out = tmp_path / "item" / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 0
    report = json.loads(out.read_text())
    assert report["identical"] is True and report["per_user_csv_identical"] is True
    digest = hashlib.sha256((lean / "per_user.csv").read_bytes()).hexdigest()
    assert report["per_user_csv_sha256"] == {"flower": digest, "lean": digest}
    assert report["users_trained_more_than_once"] >= 5
    assert report["flower_dir"] == str(flower) and report["lean_dir"] == str(lean)


def test_crosscheck_detects_one_changed_byte_of_the_per_user_table(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    table = flower / "per_user.csv"
    data = bytearray(table.read_bytes())
    position = len(data) - 2                                   # the last digit of the last line
    data[position] = ord("7") if data[position] != ord("7") else ord("3")
    table.write_bytes(bytes(data))
    out = tmp_path / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 1
    report = json.loads(out.read_text())
    assert report["identical"] is False and report["per_user_csv_identical"] is False
    assert report["per_user_csv_sha256"]["flower"] != report["per_user_csv_sha256"]["lean"]


def test_crosscheck_detects_other_hyper_parameters(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    payload = json.loads((flower / "results.json").read_text())
    payload["config"]["hparams"]["lr"] = 0.5
    (flower / "results.json").write_text(json.dumps(payload, indent=2))
    out = tmp_path / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 1
    report = json.loads(out.read_text())
    assert report["identical"] is False and report["hparams_equal"] is False


def _walk(value: Any, keys: List[str], numbers: List[float]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(str(key))
            _walk(item, keys, numbers)
    elif isinstance(value, list):
        for item in value:
            _walk(item, keys, numbers)
    elif isinstance(value, float):
        numbers.append(value)


def test_crosscheck_holds_no_test_key_and_no_test_value(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    out = tmp_path / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 0
    keys: List[str] = []
    numbers: List[float] = []
    _walk(json.loads(out.read_text()), keys, numbers)
    assert not [key for key in keys if "test" in key]
    results = json.loads((lean / "results.json").read_text())
    test_values = {v for part in results["summary"].values() for k, v in part.items() if k.startswith("test_")}
    test_values |= {v for row in results["in_loop"] for k, v in row.items() if k.startswith("test_")}
    valid_values = {v for part in results["summary"].values() for k, v in part.items() if k.startswith("valid_")}
    distinctive = {v for v in test_values - valid_values if v not in (0.0, 1.0)}
    assert distinctive, "the toy run must have test numbers for this test to mean anything"
    assert not set(numbers) & distinctive
    text = out.read_text()
    assert not [v for v in distinctive if repr(v) in text or f"{v:.4f}" in text]


def test_crosscheck_of_differing_runs_holds_no_test_key_and_no_test_value(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    frame = pd.read_csv(flower / "per_user.csv")
    frame.loc[0, "valid_rank"] = int(frame.loc[0, "valid_rank"]) % 9 + 1
    frame.loc[0, "test_rank"] = int(frame.loc[0, "test_rank"]) % 9 + 1
    frame.to_csv(flower / "per_user.csv", index=False)
    planted = 0.123456789
    _edit_json(flower / "results.json", lambda p: p["summary"]["overall"].update({"test_ndcg10": planted}))
    out = tmp_path / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 1
    report = json.loads(out.read_text())
    assert report["identical"] is False and report["per_user_csv_identical"] is False
    assert "summary" in report["different_result_keys"] and report["users_with_another_rank"] == 1
    keys: List[str] = []
    numbers: List[float] = []
    _walk(report, keys, numbers)
    assert not [key for key in keys if "test" in key]
    test_values = {planted}
    for run in (lean, flower):
        results = json.loads((run / "results.json").read_text())
        test_values |= {v for part in results["summary"].values() for k, v in part.items() if k.startswith("test_")}
    test_values = {v for v in test_values if v is not None and v not in (0.0, 1.0)}   # empty groups hold None
    assert not set(numbers) & test_values
    text = out.read_text()
    assert not [v for v in test_values if repr(v) in text or f"{v:.4f}" in text]


def test_crosscheck_without_a_results_file_is_not_identical(tmp_path: Path, lean_run: Path) -> None:
    lean, flower = _pair(tmp_path, lean_run)
    (flower / "results.json").unlink()
    out = tmp_path / "CROSSCHECK.json"
    assert _crosscheck(flower, lean, out) == 1
    report = json.loads(out.read_text())
    assert report["identical"] is False and report["missing_results"] == [str(flower)]


# ---------------------------------------------------------------------------
# P5: the statistics on arrays (README sections 6 and 7)
# ---------------------------------------------------------------------------

N_ARRAY = 60
GROUPS_ARRAY = np.array(["sparse"] * 20 + ["medium"] * 20 + ["dense"] * 20)
BASE = np.random.default_rng(5).uniform(0.0, 0.9, size=N_ARRAY)
ITEMPOP_ARRAY = {m: np.random.default_rng(6 + i).uniform(0.0, 0.9, size=N_ARRAY)
                 for i, m in enumerate(("ndcg10", "hr10", "mrr"))}
H1_ORDER = [("baseline", "all"), ("baseline", "sparse"), ("personalized", "all"), ("personalized", "sparse"),
            ("pfedrec", "all"), ("pfedrec", "sparse")]


def _shifted(shifts: Sequence[float], base: np.ndarray = BASE) -> Dict[str, np.ndarray]:
    """(3, n) arrays: at seed k every user's score is ``base + shifts[k]`` (the same for the three metrics)."""
    return {m: np.stack([base + s for s in shifts]) for m in ("ndcg10", "hr10", "mrr")}


def _scores(adaptive_shifts: Sequence[float] = (0.0, 0.0, 0.0)) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
    scores: Dict[str, Optional[Dict[str, np.ndarray]]] = {c: _shifted((0.0, 0.0, 0.0)) for c in CONFIGURATIONS}
    scores["adaptive_sum"] = _shifted(adaptive_shifts)
    return scores


def _rows(scores, family: str, binding: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = v2_final.build_comparisons(scores, ITEMPOP_ARRAY, GROUPS_ARRAY)
    return [r for r in rows if r["family"] == family and (binding is None or r["binding"] == binding)]


def _h1(scores) -> List[Dict[str, Any]]:
    rows = _rows(scores, "H1", "yes")
    assert [(r["b"], r["group"]) for r in rows] == H1_ORDER
    return rows


def test_a_constant_gain_at_every_seed_is_supported() -> None:
    scores = _scores((0.05, 0.05, 0.05))                                # A = X + 0.05 for every user and seed
    rows = v2_final.build_comparisons(scores, ITEMPOP_ARRAY, GROUPS_ARRAY)
    h1 = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    assert [r["verdict"] for r in h1] == ["supported"] * 6
    assert all(r["failed_conditions"] == "" and r["mean_diff_ndcg"] == pytest.approx(0.05) for r in h1)
    assert v2_final.h1_overall(rows, adaptive_diverged=False) == "supported"


def test_a_constant_loss_at_every_seed_is_refuted() -> None:
    rows = v2_final.build_comparisons(_scores((-0.05, -0.05, -0.05)), ITEMPOP_ARRAY, GROUPS_ARRAY)
    h1 = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    assert [r["verdict"] for r in h1] == ["refuted"] * 6
    assert v2_final.h1_overall(rows, adaptive_diverged=False) == "refuted"


def test_no_difference_is_inconclusive_with_every_condition_failed() -> None:
    rows = v2_final.build_comparisons(_scores((0.0, 0.0, 0.0)), ITEMPOP_ARRAY, GROUPS_ARRAY)
    h1 = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    assert [r["verdict"] for r in h1] == ["inconclusive"] * 6
    assert {r["failed_conditions"] for r in h1} == {"(i)+(ii)+(iii)"}
    assert all(r["p_greater"] is None and r["holm_greater"] == 1.0 and r["holm_less"] == 1.0 for r in h1)
    assert v2_final.h1_overall(rows, adaptive_diverged=False) == "undecided"


def test_one_seed_of_the_other_sign_fails_condition_iii_only() -> None:
    h1 = _h1(_scores((0.2, 0.2, -0.0001)))
    for row in h1:
        assert row["ci95_bind_low"] > 0 and row["holm_greater"] < 0.05     # (i) and (ii) hold
        assert row["verdict"] == "inconclusive" and row["failed_conditions"] == "(iii)"


def test_a_large_but_scattered_gain_fails_condition_ii_only() -> None:
    h1 = _h1(_scores((0.30, 0.01, 0.02)))
    for row in h1:
        assert row["ci95_bind_low"] < 0 < row["ci95_bind_high"]
        assert row["verdict"] == "inconclusive" and row["failed_conditions"] == "(ii)"


def test_the_failed_conditions_follow_the_sign_of_the_mean_difference() -> None:
    assert v2_final.decide(0.2, 1.0, 0.01, 0.05, [0.03, 0.04, -0.001], 0.03) == ("inconclusive", "(i)+(iii)")
    assert v2_final.decide(1.0, 0.01, -0.05, -0.01, [-0.03, -0.04, -0.02], -0.03) == ("negative", "")
    assert v2_final.decide(1.0, 0.3, -0.05, 0.01, [-0.03, -0.04, -0.02], -0.03) == ("inconclusive", "(i)+(ii)")
    assert v2_final.decide(0.01, 1.0, 0.001, 0.02, [0.01, 0.01, 0.01], 0.01) == ("positive", "")
    # d-bar = 0: a condition is listed only if it fails in both directions
    assert v2_final.decide(0.01, 1.0, -0.01, 0.01, [0.01, 0.01, -0.02], 0.0) == ("inconclusive", "(ii)+(iii)")
    # the level is 0.05: an adjusted p of 0.07 fails (i)
    assert v2_final.decide(0.07, 1.0, 0.01, 0.05, [0.03, 0.03, 0.03], 0.03) == ("inconclusive", "(i)")


def test_the_verdicts_use_the_holm_adjusted_p_of_their_family(monkeypatch) -> None:
    """A raw p of 0.02 passes (i) in a family of one (H2) and of two (placement: 0.04), not of three (0.06) or six (0.12)."""
    original = gate_stats.wilcoxon_block

    def fixed(d):
        out = original(d)
        out.update({"p_one_sided": 0.02, "p_two_sided": 0.02})
        return out

    monkeypatch.setattr(gate_stats, "wilcoxon_block", fixed)
    scores = _scores((0.2, 0.2, 0.2))
    scores["personalized"] = _shifted((0.05, 0.05, 0.05))
    scores["pfedrec"] = _shifted((0.1, 0.1, 0.1))
    rows = v2_final.build_comparisons(scores, ITEMPOP_ARRAY, GROUPS_ARRAY)
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    h1 = [r for r in by_family["H1"] if r["binding"] == "yes"]
    assert [r["holm_greater"] for r in h1] == pytest.approx([0.12] * 6)
    assert {(r["verdict"], r["failed_conditions"]) for r in h1} == {("inconclusive", "(i)")}
    assert [(r["verdict"], r["holm_greater"]) for r in by_family["H2"]] == [("supported", 0.02)]
    assert {(r["verdict"], r["failed_conditions"]) for r in by_family["H2_group"]} == {("inconclusive", "(i)")}
    assert [r["holm_greater"] for r in by_family["H2_group"]] == pytest.approx([0.06] * 3)
    assert [r["verdict"] for r in by_family["placement"]] == ["pfedrec_higher"] * 2
    assert {r["verdict"] for r in by_family["H1"] if r["binding"] == "no"} == {""}   # descriptive: no verdict


def test_the_binding_interval_is_the_registered_formula() -> None:
    rng = np.random.default_rng(11)
    a = {m: rng.uniform(0, 1, size=(3, N_ARRAY)) for m in ("ndcg10", "hr10", "mrr")}
    x = {m: rng.uniform(0, 1, size=(3, N_ARRAY)) for m in ("ndcg10", "hr10", "mrr")}
    got = v2_final.paired_quantities(a, x)
    s_a = (a["ndcg10"][0] + a["ndcg10"][1] + a["ndcg10"][2]) / 3
    s_x = (x["ndcg10"][0] + x["ndcg10"][1] + x["ndcg10"][2]) / 3
    d = s_a - s_x
    se_user = d.std(ddof=1) / math.sqrt(N_ARRAY)
    per_seed = [(a["ndcg10"][k] - x["ndcg10"][k]).mean() for k in range(3)]
    s_d = float(np.std(per_seed, ddof=1))
    half = 1.96 * math.sqrt(se_user ** 2 + s_d ** 2 / 3)
    assert got["mean_diff_ndcg"] == pytest.approx(d.mean(), abs=1e-15)
    assert got["se_user"] == pytest.approx(se_user, rel=1e-12) and got["s_d"] == pytest.approx(s_d, rel=1e-12)
    assert got["ci95_bind_low"] == pytest.approx(d.mean() - half, abs=1e-14)
    assert got["ci95_bind_high"] == pytest.approx(d.mean() + half, abs=1e-14)
    assert [got["d_seed42"], got["d_seed43"], got["d_seed44"]] == pytest.approx(per_seed, abs=1e-15)
    t = np.mean(per_seed) / (s_d / math.sqrt(3))
    assert got["t_over_seeds"] == pytest.approx(t, rel=1e-12)
    from scipy.stats import t as student
    assert got["p_t_over_seeds"] == pytest.approx(2 * student.sf(abs(t), df=2), rel=1e-9)
    assert got["mean_diff_mrr"] == pytest.approx(((a["mrr"].sum(0) - x["mrr"].sum(0)) / 3).mean(), abs=1e-14)
    block, reverse = gate_stats.wilcoxon_block(d), gate_stats.wilcoxon_block(-d)
    assert got["p_greater"] == block["p_one_sided"] and got["p_less"] == reverse["p_one_sided"]
    assert got["p_two_sided"] == block["p_two_sided"] and got["p_pratt_greater"] == block["p_pratt_one_sided"]
    assert got["rank_biserial_r"] == block["rank_biserial_r"] and got["n"] == N_ARRAY


def test_the_holm_families_have_their_registered_sizes() -> None:
    rows = v2_final.build_comparisons(_scores((0.01, 0.02, 0.015)), ITEMPOP_ARRAY, GROUPS_ARRAY)
    sizes: Dict[Tuple[str, str], set] = {}
    for row in rows:
        sizes.setdefault((row["family"], row["binding"]), set()).add(row["holm_family_size"])
    assert sizes == {("H1", "yes"): {6}, ("H1", "no"): {None}, ("H2", "yes"): {1}, ("H2_group", "reported"): {3},
                     ("placement", "yes"): {2}, ("placement_group", "no"): {None}, ("floor_all", "yes"): {5},
                     ("floor_sparse", "yes"): {5}, ("floor_group", "no"): {None}, ("descriptive", "no"): {None}}
    counts = {family: sum(1 for r in rows if r["family"] == family) for family in {r["family"] for r in rows}}
    assert counts == {"H1": 12, "H2": 1, "H2_group": 3, "placement": 2, "placement_group": 6, "floor_all": 5,
                      "floor_sparse": 5, "floor_group": 10, "descriptive": 4}
    h1 = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    assert [r["holm_greater"] for r in h1] == gate_stats.holm_adjust([r["p_greater"] for r in h1])
    assert [r["holm_less"] for r in h1] == gate_stats.holm_adjust([r["p_less"] for r in h1])
    floor = [r for r in rows if r["family"] == "floor_sparse"]
    assert [r["holm_two_sided"] for r in floor] == gate_stats.holm_adjust([r["p_two_sided"] for r in floor])
    assert [r["a"] for r in floor] == list(CONFIGURATIONS) and {r["b"] for r in floor} == {"itempop"}
    assert {r["group"] for r in floor} == {"sparse"}


def test_an_all_zero_difference_and_an_invalid_comparison_count_as_p_one_in_their_family() -> None:
    scores = _scores((0.05, 0.04, 0.06))
    scores["pfedrec"] = None                                            # fewer than three valid seeds
    rows = v2_final.build_comparisons(scores, ITEMPOP_ARRAY, GROUPS_ARRAY)
    h1 = [r for r in rows if r["family"] == "H1" and r["binding"] == "yes"]
    assert [r["verdict"] for r in h1[4:]] == ["invalid", "invalid"]
    assert all(r["p_greater"] is None and r["mean_diff_ndcg"] is None for r in h1[4:])
    raw = [r["p_greater"] for r in h1[:4]] + [1.0, 1.0]
    assert [r["holm_greater"] for r in h1] == gate_stats.holm_adjust(raw)
    assert {r["holm_family_size"] for r in h1} == {6}
    h2 = [r for r in rows if r["family"] == "H2"]                       # personalized == baseline: every d is 0
    assert h2[0]["p_greater"] is None and h2[0]["holm_greater"] == 1.0 and h2[0]["holm_less"] == 1.0
    assert h2[0]["holm_family_size"] == 1 and h2[0]["verdict"] == "inconclusive"
    placement = [r for r in rows if r["family"] == "placement"]
    assert [r["verdict"] for r in placement] == ["invalid", "invalid"]
    assert [r["holm_two_sided"] for r in placement] == [1.0, 1.0]
    floor = [r for r in rows if r["family"] == "floor_all"]
    assert [r["verdict"] for r in floor][2] == "invalid" and {r["holm_family_size"] for r in floor} == {5}
    assert v2_final.h1_overall(rows, adaptive_diverged=False) == "undecided"   # never "supported" with an invalid one
    assert v2_final.h1_overall(rows, adaptive_diverged=True) == "not_supported_adaptive_diverged"


def test_a_small_directional_difference_is_marked_within_the_wording_margin() -> None:
    h1 = _h1(_scores((0.005, 0.005, 0.005)))
    assert {r["verdict"] for r in h1} == {"supported"} and {r["within_margin"] for r in h1} == {True}
    h1 = _h1(_scores((0.05, 0.05, 0.05)))
    assert {r["within_margin"] for r in h1} == {False}


def test_an_inconclusive_difference_inside_the_wording_margin_is_marked() -> None:
    """README 7.8: an inconclusive comparison whose whole binding interval lies in (-0.01, 0.01)."""
    h1 = _h1(_scores((0.003, -0.002, 0.001)))
    for row in h1:
        assert row["verdict"] == "inconclusive" and -0.01 < row["ci95_bind_low"] < row["ci95_bind_high"] < 0.01
        assert row["within_margin"] is True
    wide = _h1(_scores((0.30, 0.01, 0.02)))
    assert {(r["verdict"], r["within_margin"]) for r in wide} == {("inconclusive", False)}


def _h1_rows(verdicts: Sequence[str]) -> List[Dict[str, Any]]:
    rows = [{"family": "H1", "binding": "yes", "verdict": v} for v in verdicts]
    return rows + [{"family": "H1", "binding": "no", "verdict": ""}, {"family": "H2", "binding": "yes", "verdict": "refuted"}]


def test_h1_overall_with_mixed_comparisons() -> None:
    """README 7.2: one refuted of six -> refuted; anything short of six supported -> undecided."""
    assert v2_final.h1_overall(_h1_rows(["supported"] * 5 + ["refuted"]), adaptive_diverged=False) == "refuted"
    assert v2_final.h1_overall(_h1_rows(["refuted"] + ["inconclusive"] * 5), adaptive_diverged=False) == "refuted"
    assert v2_final.h1_overall(_h1_rows(["supported"] * 5 + ["inconclusive"]), adaptive_diverged=False) == "undecided"
    assert v2_final.h1_overall(_h1_rows(["supported"] * 5 + ["invalid"]), adaptive_diverged=False) == "undecided"
    assert v2_final.h1_overall(_h1_rows(["supported"] * 6), adaptive_diverged=False) == "supported"
    assert v2_final.h1_overall(_h1_rows(["supported"] * 6), adaptive_diverged=True) == "not_supported_adaptive_diverged"


def test_a_nan_p_never_passes_condition_i_and_counts_as_one_in_holm() -> None:
    nan = float("nan")
    assert v2_final.decide(nan, 1.0, 0.01, 0.05, [0.03, 0.03, 0.03], 0.03) == ("inconclusive", "(i)")
    assert v2_final.decide(1.0, nan, -0.05, -0.01, [-0.03, -0.03, -0.03], -0.03) == ("inconclusive", "(i)")
    assert v2_final._holm([nan, 0.01, None, float("inf")]) == gate_stats.holm_adjust([1.0, 0.01, 1.0, 1.0])


def test_equal_per_seed_values_in_another_order_give_exactly_zero_differences() -> None:
    """s(m, u) must not depend on the order of the seeds: no float noise left for the Wilcoxon zero rule."""
    values = np.random.default_rng(21).uniform(0.0, 1.0, size=(3, N_ARRAY))
    permuted = values[[2, 0, 1]]
    naive = (values[0] + values[1] + values[2]) / 3 - (permuted[0] + permuted[1] + permuted[2]) / 3
    assert np.count_nonzero(naive) > 0, "the float noise this test is about must exist"
    got = v2_final.paired_quantities({m: values for m in ("ndcg10", "hr10", "mrr")},
                                     {m: permuted for m in ("ndcg10", "hr10", "mrr")})
    assert got["mean_diff_ndcg"] == 0.0 and got["n_nonzero"] == 0 and got["p_greater"] is None
    assert got["mean_diff_hr"] == 0.0 and got["mean_diff_mrr"] == 0.0


def _predicted(f1: float = 0.05, floor: Optional[Dict[str, float]] = None, f5: float = 0.0,
               sd: Optional[Dict[str, float]] = None, valid_minus_test: Optional[Dict[str, float]] = None,
               sparse_minus_dense: Optional[Dict[str, float]] = None, against_personalized: float = 0.0,
               f9: str = "supported", h1: str = "undecided", missing: Sequence[str] = ()) -> Dict[str, Any]:
    """``predictions`` on crafted rows: every quantity of F1-F9 set directly."""
    floor = dict({"baseline": 0.0, "personalized": 0.01, "pfedrec": 0.01, "adaptive_sum": 0.01}, **(floor or {}))
    sd = dict({c: 0.005 for c in CONFIGURATIONS}, **(sd or {}))
    gap = dict({c: 0.01 for c in CONFIGURATIONS}, **(valid_minus_test or {}))
    tilt = dict({c: 0.01 for c in CONFIGURATIONS}, **(sparse_minus_dense or {}))

    def value(c: str, x: float) -> Optional[float]:
        return None if c in missing else x

    rows = [{"family": "H2", "a": "personalized", "b": "baseline", "group": "all", "mean_diff_ndcg": f1, "verdict": ""},
            {"family": "descriptive", "a": "adaptive_sum", "b": "adaptive_module", "group": "all", "mean_diff_ndcg": f5,
             "verdict": ""},
            {"family": "H1", "a": "adaptive_sum", "b": "personalized", "group": "all",
             "mean_diff_ndcg": against_personalized, "verdict": "inconclusive"},
            {"family": "H1", "a": "adaptive_sum", "b": "baseline", "group": "all", "mean_diff_ndcg": 0.1, "verdict": f9}]
    rows += [{"family": "floor_all", "a": c, "b": "itempop", "group": "all", "mean_diff_ndcg": value(c, floor.get(c, 0.0)),
              "verdict": ""} for c in CONFIGURATIONS]
    main: List[Dict[str, Any]] = []
    for c in CONFIGURATIONS:
        for target, group, mean in (("test", "all", 0.3), ("valid", "all", 0.3 + gap[c]),
                                    ("test", "sparse", 0.3 + tilt[c]), ("test", "dense", 0.3)):
            main.append({"configuration": c, "target": target, "group": group, "metric": "ndcg10",
                         "mean_over_seeds": value(c, mean), "sd_over_seeds": value(c, sd[c])})
    scores = {c: (None if c in missing else _shifted((0.0, 0.0, 0.0))) for c in CONFIGURATIONS}
    return v2_final.predictions(main, rows, h1, scores, GROUPS_ARRAY)


@pytest.mark.parametrize("value, verdict", [(0.0211, "true"), (0.021, "indistinguishable"), (0.0209, "indistinguishable"),
                                            (0.0191, "indistinguishable"), (0.0189, "false")])
def test_f1_threshold_with_its_margin(value: float, verdict: str) -> None:
    assert _predicted(f1=value)["F1"]["verdict"] == verdict


@pytest.mark.parametrize("value, verdict", [(0.0289, "true"), (-0.0289, "true"), (0.029, "true"), (0.0291, "indistinguishable"),
                                            (0.031, "indistinguishable"), (0.0311, "false"), (-0.0311, "false")])
def test_f3_threshold_with_its_margin(value: float, verdict: str) -> None:
    assert _predicted(floor={"baseline": value})["F3"]["verdict"] == verdict


@pytest.mark.parametrize("value, verdict", [(-0.0019, "true"), (-0.002, "indistinguishable"), (-0.0021, "indistinguishable"),
                                            (-0.0039, "indistinguishable"), (-0.0041, "false")])
def test_f5_threshold_with_its_margin(value: float, verdict: str) -> None:
    assert _predicted(f5=value)["F5"]["verdict"] == verdict


@pytest.mark.parametrize("sd, missing, verdict", [
    ({c: 0.0089 for c in CONFIGURATIONS}, (), "true"),
    ({"pfedrec": 0.0091}, (), "indistinguishable"),
    ({"pfedrec": 0.0109}, (), "indistinguishable"),
    ({"pfedrec": 0.0111}, (), "false"),
    ({c: 0.0089 for c in CONFIGURATIONS}, ("adaptive_module",), "indistinguishable"),
    ({"pfedrec": 0.0111}, ("adaptive_module",), "false"),           # README 9, F6: its stated exception
])
def test_f6_threshold_and_its_exception_for_a_missing_configuration(sd, missing, verdict) -> None:
    assert _predicted(sd=sd, missing=missing)["F6"]["verdict"] == verdict


@pytest.mark.parametrize("value, verdict", [(0.0011, "true"), (0.0009, "indistinguishable"), (-0.0009, "indistinguishable"),
                                            (-0.0011, "false")])
def test_f2_f4_f7_per_configuration_margin(value: float, verdict: str) -> None:
    """One configuration at ``value``, the others clearly satisfied (+0.01)."""
    assert _predicted(floor={"pfedrec": value})["F2"]["verdict"] == verdict
    assert _predicted(valid_minus_test={"pfedrec": value})["F4"]["verdict"] == verdict
    assert _predicted(sparse_minus_dense={"pfedrec": value})["F7"]["verdict"] == verdict


def test_f2_f4_f7_with_a_missing_configuration_are_indistinguishable_even_with_one_reversed() -> None:
    """README 9 general rule: a configuration without three valid seeds -> 'Không phân biệt' (no exception stated)."""
    crafted = _predicted(floor={"personalized": -0.05}, valid_minus_test={"personalized": -0.05},
                         sparse_minus_dense={"personalized": -0.05}, missing=("pfedrec",))
    assert [crafted[f]["verdict"] for f in ("F2", "F4", "F7")] == ["indistinguishable"] * 3
    assert crafted["F2"]["states"]["personalized"] == "reversed" and crafted["F2"]["states"]["pfedrec"] == "missing"
    reversed_only = _predicted(floor={"personalized": -0.05})
    assert reversed_only["F2"]["verdict"] == "false"


@pytest.mark.parametrize("value, scenario", [(0.005, "A"), (-0.005, "A"), (0.0051, "C"), (-0.0051, "B")])
def test_f8_scenarios_and_f9(value: float, scenario: str) -> None:
    crafted = _predicted(against_personalized=value)
    assert crafted["F8"]["scenario"] == scenario and crafted["F8"]["verdict"] == "true"
    assert _predicted(h1="supported")["F8"]["verdict"] == "false"
    assert [_predicted(f9=v)["F9"]["verdict"] for v in ("supported", "refuted", "inconclusive", "invalid")] == \
        ["true", "false", "indistinguishable", "indistinguishable"]


def test_the_floor_and_placement_use_two_sided_holm_and_their_own_words() -> None:
    scores = _scores((0.0, 0.0, 0.0))
    scores["pfedrec"] = _shifted((0.1, 0.1, 0.1))
    rows = v2_final.build_comparisons(scores, ITEMPOP_ARRAY, GROUPS_ARRAY)
    placement = [r for r in rows if r["family"] == "placement"]
    assert [(r["a"], r["b"]) for r in placement] == [("pfedrec", "personalized"), ("pfedrec", "baseline")]
    assert [r["verdict"] for r in placement] == ["pfedrec_higher"] * 2 and {r["sided"] for r in placement} == {"two"}
    assert [r["holm_two_sided"] for r in placement] == gate_stats.holm_adjust([r["p_two_sided"] for r in placement])
    floor = {r["a"]: r for r in rows if r["family"] == "floor_all"}
    big = {m: np.zeros(N_ARRAY) for m in ("ndcg10", "hr10", "mrr")}
    rows_low = v2_final.build_comparisons(scores, big, GROUPS_ARRAY)
    assert {r["verdict"] for r in rows_low if r["family"] == "floor_all"} == {"above_itempop"}
    high = {m: np.ones(N_ARRAY) * 2 for m in ("ndcg10", "hr10", "mrr")}
    rows_high = v2_final.build_comparisons(scores, high, GROUPS_ARRAY)
    assert {r["verdict"] for r in rows_high if r["family"] == "floor_sparse"} == {"below_itempop"}
    assert set(floor) == set(CONFIGURATIONS)


def test_f10_uses_the_registered_standard_error() -> None:
    rng = np.random.default_rng(3)
    scores = _scores()
    scores["adaptive_sum"] = {m: rng.uniform(0, 1, size=(3, N_ARRAY)) for m in ("ndcg10", "hr10", "mrr")}
    got = v2_final.f10_quantities(scores, GROUPS_ARRAY)
    a, x = scores["adaptive_sum"]["ndcg10"], scores["personalized"]["ndcg10"]
    d = (a[0] + a[1] + a[2]) / 3 - (x[0] + x[1] + x[2]) / 3
    sparse, dense = GROUPS_ARRAY == "sparse", GROUPS_ARRAY == "dense"
    delta = d[sparse].mean() - d[dense].mean()
    per_seed = [(a[k] - x[k])[sparse].mean() - (a[k] - x[k])[dense].mean() for k in range(3)]
    s_delta = float(np.std(per_seed, ddof=1))
    se = math.sqrt(d[sparse].var(ddof=1) / sparse.sum() + d[dense].var(ddof=1) / dense.sum() + s_delta ** 2 / 3)
    assert got["delta"] == pytest.approx(delta, abs=1e-14)
    assert got["s_delta"] == pytest.approx(s_delta, rel=1e-12) and got["se_delta"] == pytest.approx(se, rel=1e-12)
    expected = "true" if delta > 2 * se else "false" if delta < -2 * se else "indistinguishable"
    assert got["verdict"] == expected
    scores["personalized"] = None
    assert v2_final.f10_quantities(scores, GROUPS_ARRAY)["verdict"] == "indistinguishable"


def test_the_statistics_are_the_functions_of_gate_stats(monkeypatch) -> None:
    """README section 6: imported from gate_stats.py, not copied (checked by replacing them)."""
    assert v2_final.gate_stats is gate_stats
    original_w, original_b, original_h = gate_stats.wilcoxon_block, gate_stats.paired_bootstrap_ci, gate_stats.holm_adjust
    calls: Dict[str, Any] = {"wilcoxon": 0, "bootstrap": 0, "holm": []}

    def wilcoxon(d):
        calls["wilcoxon"] += 1
        out = original_w(d)
        out["p_two_sided"] = 0.0123
        return out

    def bootstrap(d_ndcg, d_hr, *args, **kwargs):
        calls["bootstrap"] += 1
        out = original_b(d_ndcg, d_hr, resamples=50)
        out["ci95_ndcg"] = [-7.0, 7.0]
        return out

    def holm(pvalues):
        calls["holm"].append(len(pvalues))
        return original_h(pvalues)

    monkeypatch.setattr(gate_stats, "wilcoxon_block", wilcoxon)
    monkeypatch.setattr(gate_stats, "paired_bootstrap_ci", bootstrap)
    monkeypatch.setattr(gate_stats, "holm_adjust", holm)
    rows = v2_final.build_comparisons(_scores((0.05, 0.05, 0.05)), ITEMPOP_ARRAY, GROUPS_ARRAY)
    assert {r["p_two_sided"] for r in rows} == {0.0123}
    assert {(r["ci95_boot_ndcg_low"], r["ci95_boot_ndcg_high"]) for r in rows} == {(-7.0, 7.0)}
    assert calls["wilcoxon"] == 2 * len(rows) and calls["bootstrap"] == 2 * len(rows)
    assert sorted(calls["holm"]) == sorted([6, 6, 1, 1, 3, 3, 2, 5, 5])


# ---------------------------------------------------------------------------
# K14: ItemPop on the pinned bundle (no trained model; the declared numbers)
# ---------------------------------------------------------------------------


def test_itempop_reproduces_the_declared_numbers_on_the_pinned_bundle() -> None:
    _, _, check = v2_final.itempop_reference(None, unpinned=False, expected=v2_final.ITEMPOP_REGISTERED)
    assert check == "pass"


def test_itempop_that_does_not_reproduce_the_declared_numbers_is_refused() -> None:
    with pytest.raises(v2_final.Refused, match="K14"):
        v2_final.itempop_reference(None, unpinned=False, expected=(("test_ndcg10", 0.2398, 4),))


def test_unpinned_is_refused_on_the_pinned_bundle() -> None:
    """--unpinned skips K14 and the population check: it is for test bundles only."""
    with pytest.raises(v2_final.Refused, match="unpinned"):
        v2_final.itempop_reference(None, unpinned=True, expected=None)


# ---------------------------------------------------------------------------
# P5: analyse on fifteen synthetic items in a throwaway repository
# ---------------------------------------------------------------------------

N_USERS = 36
GROUP_OF = ["sparse"] * 12 + ["medium"] * 12 + ["dense"] * 12
CANDIDATES = 20
OFFSET = {"baseline": 5, "personalized": 3, "pfedrec": 1, "adaptive_sum": -2, "adaptive_module": 0}
MAIN_COLUMNS = ["configuration", "method", "target", "group", "metric", "n_users", "valid_seeds", "value_seed42",
                "value_seed43", "value_seed44", "mean_over_seeds", "sd_over_seeds", "label"]
COMPARISON_COLUMNS = [
    "family", "comparison", "a", "b", "group", "n", "binding", "sided", "mean_diff_ndcg", "se_user", "s_d",
    "ci95_bind_low", "ci95_bind_high", "ci95_boot_ndcg_low", "ci95_boot_ndcg_high", "mean_diff_hr",
    "ci95_boot_hr_low", "ci95_boot_hr_high", "mean_diff_mrr", "ci95_boot_mrr_low", "ci95_boot_mrr_high",
    "n_nonzero", "w_plus", "w_minus", "rank_biserial_r", "p_greater", "p_less", "p_two_sided", "p_pratt_greater",
    "holm_family_size", "holm_greater", "holm_less", "holm_two_sided", "d_seed42", "d_seed43", "d_seed44",
    "t_over_seeds", "p_t_over_seeds", "failed_conditions", "within_margin", "verdict"]
CURVE_COLUMNS = ["configuration", "seed", "round", "train_loss", "n", "valid_ndcg10", "valid_hr10",
                 "itempop_valid_ndcg10", "itempop_valid_hr10"]


@pytest.fixture(scope="module")
def grouped_bundle(tmp_path_factory) -> Path:
    """36 users: 12 sparse (10 interactions), 12 medium (40), 12 dense (105); 20 candidates per list."""
    root = tmp_path_factory.mktemp("grouped_bundle")
    counts = [10] * 12 + [40] * 12 + [105] * 12
    num_items = 160
    rows = [(u + 1, (7 * u + 3 * j) % num_items + 1, 3 + (u + j) % 3, j) for u, n in enumerate(counts) for j in range(n)]
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({"movie_id": list(range(1, num_items + 1)),
                           "title": [f"m{i}" for i in range(1, num_items + 1)],
                           "genres": ["Drama|Comedy" if i % 2 else "Action" for i in range(1, num_items + 1)]})
    mapping = CanonicalMapping(user2idx={u + 1: u for u in range(N_USERS)}, item2idx={i + 1: i for i in range(num_items)},
                               num_users=N_USERS, num_items=num_items)
    source = root / "mapping.json"
    save_mapping(mapping, str(source))
    split = build_split_v2(ratings, mapping, movies, mapping_sha256=sha256_file(source), raw_data_hash="synthetic")
    assert list(split.user_group) == GROUP_OF
    publish_bundle_v2(root / "bundle", source, split, build_eval_lists(split, num_negatives=CANDIDATES - 1))
    return root / "bundle"


def _ranks(configuration: str, seed: int, target: str) -> np.ndarray:
    base = np.random.default_rng(7 if target == "valid" else 8).integers(3, 15, size=N_USERS)
    noise = np.random.default_rng([CONFIGURATIONS.index(configuration), seed, int(target == "test")]).integers(
        -1, 2, size=N_USERS)
    return np.clip(base + OFFSET[configuration] + noise, 1, CANDIDATES).astype(np.int64)


def _client_selection(seed: int) -> List[List[int]]:
    rng = random.Random(seed)
    return [rng.sample(range(N_USERS), 3) for _ in range(100)]


def _write_run(run_dir: Path, configuration: str, seed: int, transport: str, contract: str, run_id: str = "",
               failed_round: Optional[int] = None) -> None:
    """A results.json (+ per-user table) as the server writes it, with chosen ranks."""
    method = METHOD[configuration]
    flower = transport == "flower"
    ok = failed_round is None
    run_dir.mkdir(parents=True, exist_ok=True)
    selection = _client_selection(seed)
    rounds = 100 if ok else failed_round
    valid, test = _ranks(configuration, seed, "valid"), _ranks(configuration, seed, "test")
    frame = per_user_frame(np.arange(N_USERS), GROUP_OF, valid, test, N_USERS)
    in_loop = []
    for r in range(5, 101, 5):
        if not ok and r >= failed_round:
            break
        users = sorted(selection[r - 1])
        row: Dict[str, Any] = {"round": r, "n": len(users)}
        for target, ranks in (("valid", valid), ("test", test)):
            row[f"{target}_hr10"] = float(np.mean([hit_at_k(int(ranks[u])) for u in users]))
            row[f"{target}_ndcg10"] = float(np.mean([ndcg_at_k(int(ranks[u])) for u in users]))
        in_loop.append(row)
    sampled = {u for users in selection[:rounds] for u in users}
    payload = {
        "schema_version": 2, "status": "ok" if ok else "invalid_nonfinite", "failed_round": failed_round,
        "failure": None if ok else "training reported non-finite values", "method": method,
        "config": {"method": method, "run_seed": seed, "num_rounds": 100, "fraction_train": 0.1, "eval_every": 5,
                   "weight_policy": "uniform" if method == "pfedrec" else "num_positives",
                   "item_aggregation": AGGREGATION[configuration], "targets": "both",
                   "save_states": "all" if flower else "none", "device": "cpu", "transport": transport,
                   "run_id": run_id, "run_label": f"final_runs/{configuration}/seed{seed}" if flower else "",
                   "hparams": _effective(configuration)},
        "bundle_contract": contract,
        "environment": {"git_commit": "0" * 40, "git_dirty": False, "source_sha256": "1" * 64, "torch_threads": 1,
                        "torch_version": "x", "numpy_version": "x", "python_version": "3.x", "hostname": "synthetic"},
        "transport": {"kind": "flower", "client_threads": 1, "message_timeout": 1800.0} if flower else {"kind": "in_process"},
        "final_global_sha256": hashlib.sha256(f"{configuration}/{seed}".encode()).hexdigest(),
        "final_server_state_sha256": hashlib.sha256(b"server").hexdigest(),
        "num_users": N_USERS, "clients_per_round": 3,
        "selected_clients_per_round": selection[:rounds],
        "train_loss_per_round": [1.0 / r for r in range(1, (rounds if ok else failed_round - 1) + 1)],
        "in_loop": in_loop,
        "never_sampled_users": sorted(set(range(N_USERS)) - sampled), "nonfinite_users": [], "warnings": [],
        "summary": summarise(frame) if ok else None, "wall_clock_seconds": 12.5,
    }
    (run_dir / "results.json").write_text(json.dumps(payload, indent=2))
    if ok:
        write_per_user_csv(run_dir / "per_user.csv", frame, contract, extra={"method": method, "run_seed": seed})


def _attempt(path: str, status: Optional[str], run_dir: str) -> Dict[str, Any]:
    return {"path": path, "start": "2026-12-16T00:00:00", "end": "2026-12-16T01:00:00", "exit_code": 0,
            "timed_out": False, "process_group_killed": False, "results_status": status, "run_dir": run_dir,
            "private_dir": "/nvme/private", "free_gb_before": 50.0, "free_gb_after": 49.0}


def _write_item(runs: Path, index: int, configuration: str, seed: int, contract: str, reg_run: str, kind: str) -> None:
    item = runs / configuration / f"seed{seed}"
    rel = f"{RUNS_REL}/{configuration}/seed{seed}"
    method = METHOD[configuration]
    attempts: List[Dict[str, Any]] = []
    if kind == "a":
        run_id = f"20261216-0000{index:02d}-abcdef"
        _write_run(item / "flower" / method / run_id, configuration, seed, "flower", contract, run_id=run_id)
        _write_run(item / "lean", configuration, seed, "in_process", contract)
        attempts = [_attempt("flower", "ok", f"{rel}/flower/{method}/{run_id}"), _attempt("lean", "ok", f"{rel}/lean")]
        assert _crosscheck(item / "flower" / method / run_id, item / "lean", item / "CROSSCHECK.json") == 0
    elif kind == "b":
        (item / "flower" / method / "20261216-aborted").mkdir(parents=True)
        _write_run(item / "lean", configuration, seed, "in_process", contract, failed_round=12)
        attempts = [_attempt("flower", None, f"{rel}/flower/{method}/20261216-aborted"),
                    _attempt("lean", "invalid_nonfinite", f"{rel}/lean")]
    elif kind == "b_flower":                       # (b) where Flower wrote an invalid_nonfinite results file
        run_id = f"20261216-0000{index:02d}-diverged"
        _write_run(item / "flower" / method / run_id, configuration, seed, "flower", contract, run_id=run_id,
                   failed_round=12)
        _write_run(item / "lean", configuration, seed, "in_process", contract, failed_round=12)
        attempts = [_attempt("flower", "invalid_nonfinite", f"{rel}/flower/{method}/{run_id}"),
                    _attempt("lean", "invalid_nonfinite", f"{rel}/lean")]
    elif kind == "lean":
        for n in range(3):
            (item / "flower" / method / f"20261216-aborted{n}").mkdir(parents=True)
            attempts.append(_attempt("flower", None, f"{rel}/flower/{method}/20261216-aborted{n}"))
        _write_run(item / "lean", configuration, seed, "in_process", contract)
        attempts.append(_attempt("lean", "ok", f"{rel}/lean"))
    run = {"configuration": configuration, "seed": seed, "index": index, "reg_run": reg_run, "attempts": attempts,
           "classification": {"a": "a", "b": "b", "b_flower": "b", "lean": "c"}[kind], "lean_substituted": kind == "lean",
           "crosscheck_identical": True if kind == "a" else None,
           "private_state": {"action": "archive", "archive_path": "/hdd", "manifest_sha256": "0" * 64,
                             "files": 36, "bytes": 1000},
           "host": "synthetic"}
    (item / "RUN.json").write_text(json.dumps(run, indent=2))


def _final_runs(tmp_path: Path, bundle: Path, kinds: Optional[Dict[Tuple[str, int], str]] = None) -> Dict[str, Any]:
    info = _registered_repo(tmp_path)
    repo = info["repo"]
    final = repo / "results/federated_v2/final_runs"
    assert v2_final.main(_plan_args(info, final / "PLAN.json")) == 0
    for module in (v2_final, gate_stats):          # the tool as committed at REG_RUN = the tool that runs (K16)
        target = repo / "scripts" / "thesis" / Path(module.__file__).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(module.__file__, target)
    reg_run = _commit_all(repo, "the plan and the analysis tool (REG_RUN of every item)")
    contract = load_bundle_v2(bundle, expected_contract=None).index["contract_sha256"]
    runs = final / "runs"
    for i, (seed, c) in enumerate([(s, c) for s in SEEDS for c in CONFIGURATIONS]):
        _write_item(runs, i + 1, c, seed, contract, reg_run, (kinds or {}).get((c, seed), "a"))
    _commit_all(repo, "fifteen items classified, per-user tables in one commit")
    return {"repo": repo, "plan": final / "PLAN.json", "runs": runs, "out": final / "analysis", "bundle": bundle,
            "reg_run": reg_run}


def _set_reg_run_of_item_one(paths: Dict[str, Any], commit: str) -> None:
    _edit_json(paths["runs"] / "baseline" / "seed42" / "RUN.json", lambda run: run.update({"reg_run": commit}))
    _commit_all(paths["repo"], "item 1 started at another commit")


def _analyse(paths: Dict[str, Any]) -> int:
    return v2_final.main(["analyse", "--plan", str(paths["plan"]), "--runs", str(paths["runs"]),
                          "--out", str(paths["out"]), "--bundle", str(paths["bundle"]), "--unpinned"])


def _edit_json(path: Path, change) -> None:
    payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload, indent=2))


def _item_runs(paths: Dict[str, Any], configuration: str, seed: int) -> List[Path]:
    """The Flower run directory and the lean run directory of an item of kind (a)."""
    item = paths["runs"] / configuration / f"seed{seed}"
    return [p.parent for p in (item / "flower" / METHOD[configuration]).glob("*/results.json")] + [item / "lean"]


def _test_means(configuration: str, seed: int) -> List[str]:
    ranks = _ranks(configuration, seed, "test")
    return [f"{np.mean([ndcg_at_k(int(r)) for r in ranks]):.4f}", f"{np.mean([hit_at_k(int(r)) for r in ranks]):.4f}"]


def test_analyse_writes_the_registered_files_with_the_registered_columns(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    paths = _final_runs(tmp_path, grouped_bundle)
    assert _analyse(paths) == 0, capsys.readouterr().err
    out = paths["out"]
    main = pd.read_csv(out / "MAIN_TABLE.csv")
    assert list(main.columns) == MAIN_COLUMNS and len(main) == 6 * 2 * 4 * 3
    assert list(main["configuration"].unique()) == list(CONFIGURATIONS) + ["itempop"]
    assert set(main["target"]) == {"test", "valid"} and set(main["group"]) == {"all", "sparse", "medium", "dense"}
    assert set(main["metric"]) == {"ndcg10", "hr10", "mrr"}
    comparisons = pd.read_csv(out / "COMPARISONS.csv")
    assert list(comparisons.columns) == COMPARISON_COLUMNS and len(comparisons) == 48
    curves = pd.read_csv(out / "LEARNING_CURVES.csv")
    assert list(curves.columns) == CURVE_COLUMNS and len(curves) == 15 * 100
    assert not [c for c in curves.columns if "test" in c]
    with gzip.open(out / "PER_USER_MEAN.csv.gz", "rt") as handle:
        per_user = pd.read_csv(handle)
    assert len(per_user) == N_USERS and list(per_user.columns[:2]) == ["user_idx", "user_group"]
    for column in ("itempop_test_rank", "itempop_test_ndcg10", "itempop_test_hr10", "itempop_test_mrr",
                   "itempop_valid_rank", "itempop_valid_ndcg10", "itempop_valid_hr10", "itempop_valid_mrr"):
        assert column in per_user.columns
    for c in CONFIGURATIONS:
        for target in ("test", "valid"):
            for metric in ("ndcg10", "hr10", "mrr"):
                assert f"{c}_{target}_{metric}" in per_user.columns
    expected = np.mean([[ndcg_at_k(int(r)) for r in _ranks("pfedrec", s, "test")] for s in SEEDS], axis=0)
    assert per_user["pfedrec_test_ndcg10"].to_numpy() == pytest.approx(expected, abs=1e-12)
    analysis = json.loads((out / "ANALYSIS.json").read_text())
    for key in ("tool_sha256", "tool_commit", "gate_stats_sha256", "created_at", "scipy_version", "numpy_version",
                "inputs_sha256", "itempop", "items", "verdicts", "predictions", "trust_checks"):
        assert key in analysis
    assert [(i["index"], i["classification"]) for i in analysis["items"]] == [(n, "a") for n in range(1, 16)]
    assert set(analysis["predictions"]) == {f"F{n}" for n in range(1, 11)}
    assert analysis["verdicts"]["H1"]["overall"] in ("supported", "refuted", "undecided")
    assert analysis["tool_commit"] == json.loads((paths["runs"] / "baseline/seed42/RUN.json").read_text())["reg_run"]
    assert len(analysis["gate_stats_sha256_running"]) == 64
    assert analysis["tool_sha256"] == analysis["tool_sha256_running"]                     # K16
    assert analysis["gate_stats_sha256"] == analysis["gate_stats_sha256_running"]
    plan = json.loads(paths["plan"].read_text())
    assert analysis["readme_rules_sha256"] == plan["readme_rules_sha256"]                # K0 at REG_RUN
    assert analysis["trust_checks"]["K0"].startswith("pass") and analysis["trust_checks"]["K16"].startswith("pass")
    assert len(analysis["test_files_added_in"]) == 1
    row = comparisons[(comparisons["family"] == "H1") & (comparisons["b"] == "baseline") & (comparisons["group"] == "all")]
    assert row["verdict"].iloc[0] == "supported"            # adaptive_sum ranks the test item 7 places higher


def test_analyse_main_table_mrr_is_the_mean_reciprocal_rank_and_the_sd_uses_ddof_1(tmp_path: Path, grouped_bundle: Path) -> None:
    paths = _final_runs(tmp_path, grouped_bundle)
    assert _analyse(paths) == 0
    main = pd.read_csv(paths["out"] / "MAIN_TABLE.csv").set_index(["configuration", "target", "group", "metric"])
    row = main.loc[("baseline", "test", "all", "mrr")]
    values = [float(np.mean(1.0 / _ranks("baseline", s, "test"))) for s in SEEDS]
    assert [row["value_seed42"], row["value_seed43"], row["value_seed44"]] == pytest.approx(values, abs=1e-12)
    assert row["mean_over_seeds"] == pytest.approx(np.mean(values), abs=1e-12)
    assert row["sd_over_seeds"] == pytest.approx(np.std(values, ddof=1), abs=1e-12)
    assert row["valid_seeds"] == 3 and pd.isna(row["label"])
    sparse = main.loc[("personalized", "valid", "sparse", "ndcg10")]
    ranks = _ranks("personalized", 43, "valid")[:12]
    assert sparse["n_users"] == 12 and sparse["value_seed43"] == pytest.approx(np.mean([ndcg_at_k(int(r)) for r in ranks]))
    bundle = load_bundle_v2(paths["bundle"], expected_contract=None)
    _, test_ranks = itempop_ranks(bundle.split, bundle.lists)
    itempop = main.loc[("itempop", "test", "dense", "hr10")]
    value = np.mean([hit_at_k(int(r)) for r in test_ranks[24:]])
    assert [itempop["value_seed42"], itempop["value_seed43"], itempop["value_seed44"]] == pytest.approx([value] * 3)
    assert itempop["sd_over_seeds"] == 0.0 and itempop["mean_over_seeds"] == pytest.approx(value)


def test_analyse_learning_curve_itempop_is_the_mean_over_the_round_clients(tmp_path: Path, grouped_bundle: Path) -> None:
    paths = _final_runs(tmp_path, grouped_bundle)
    assert _analyse(paths) == 0
    curves = pd.read_csv(paths["out"] / "LEARNING_CURVES.csv").set_index(["configuration", "seed", "round"])
    bundle = load_bundle_v2(paths["bundle"], expected_contract=None)
    valid_ranks, _ = itempop_ranks(bundle.split, bundle.lists)
    selection = _client_selection(43)
    for configuration in ("baseline", "adaptive_module"):     # one sample per seed: the same column for every configuration
        row = curves.loc[(configuration, 43, 35)]
        assert row["itempop_valid_ndcg10"] == pytest.approx(np.mean([ndcg_at_k(int(valid_ranks[u])) for u in selection[34]]))
        assert row["itempop_valid_hr10"] == pytest.approx(np.mean([hit_at_k(int(valid_ranks[u])) for u in selection[34]]))
        assert row["n"] == 3 and row["train_loss"] == pytest.approx(1.0 / 35)
    unscored = curves.loc[("baseline", 43, 36)]
    assert pd.isna(unscored["itempop_valid_ndcg10"]) and pd.isna(unscored["valid_ndcg10"]) and pd.isna(unscored["n"])


def test_analyse_refuses_before_all_fifteen_items_are_classified(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K17: no test number is computed or shown before the fifteen items are classified."""
    paths = _final_runs(tmp_path, grouped_bundle)
    last = paths["runs"] / "adaptive_module" / "seed44" / "RUN.json"
    content = last.read_text()
    last.unlink()
    _commit_all(paths["repo"], "item 15 not classified yet")
    err = _refused(_analyse(paths), capsys, "K17")
    assert not paths["out"].exists()
    for value in _test_means("baseline", 42):
        assert value not in err
    for classification, substituted in (("d", False), ("c", False), ("e", False)):
        last.write_text(content)
        _edit_json(last, lambda run: run.update({"classification": classification, "lean_substituted": substituted}))
        _commit_all(paths["repo"], f"item 15 is ({classification})")
        _refused(_analyse(paths), capsys, "K17")
        assert not paths["out"].exists()


def test_analyse_refuses_test_files_that_are_not_committed(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    paths = _final_runs(tmp_path, grouped_bundle)
    table = paths["runs"] / "personalized" / "seed43" / "lean" / "per_user.csv"
    table.write_text(table.read_text() + "")                    # unchanged bytes: still committed
    assert _analyse(paths) == 0
    shutil.rmtree(paths["out"])
    table.write_bytes(table.read_bytes() + b"\n")               # changed after the commit
    _refused(_analyse(paths), capsys, "K17", "per_user.csv")
    assert not paths["out"].exists()
    _git(paths["repo"], "checkout", "--", str(table))
    stray = paths["runs"] / "pfedrec" / "seed42" / "flower" / "pfedrec" / "stray"   # a results file git does not track
    stray.mkdir()
    shutil.copy(paths["runs"] / "pfedrec" / "seed42" / "lean" / "results.json", stray / "results.json")
    _refused(_analyse(paths), capsys, "K17", "stray")
    assert not paths["out"].exists()


def test_analyse_refuses_test_files_added_in_more_than_one_commit(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K17: the files holding test numbers are added in ONE commit, after the classification."""
    paths = _final_runs(tmp_path, grouped_bundle)
    table = paths["runs"] / "pfedrec" / "seed43" / "lean" / "per_user.csv"
    _git(paths["repo"], "rm", "-q", "--cached", str(table))
    _git(paths["repo"], "commit", "-q", "-m", "one table taken out")
    _git(paths["repo"], "add", str(table))
    _git(paths["repo"], "commit", "-q", "-m", "and added again in another commit")
    _refused(_analyse(paths), capsys, "K17", "2 commits")
    assert not paths["out"].exists()


def test_analyse_refuses_a_run_file_with_a_test_key(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K17: RUN.json (and CROSSCHECK.json) are committed per item and must hold no test number."""
    paths = _final_runs(tmp_path, grouped_bundle)
    _edit_json(paths["runs"] / "personalized" / "seed44" / "RUN.json", lambda run: run.update({"test_ndcg10": 0.31}))
    _commit_all(paths["repo"], "a test number in RUN.json")
    _refused(_analyse(paths), capsys, "K17", "test_ndcg10")
    assert not paths["out"].exists()


def test_analyse_refuses_a_tracked_log(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K17 / README 11: the logs hold the lean runner's test numbers and are never committed."""
    paths = _final_runs(tmp_path, grouped_bundle)
    (paths["runs"] / "baseline" / "seed42" / "lean.log").write_text("[lean_run] test NDCG@10 0.1234\n")
    _commit_all(paths["repo"], "a log committed by mistake")
    _refused(_analyse(paths), capsys, "K17", "lean.log")
    assert not paths["out"].exists()


def test_analyse_refuses_rule_sections_that_differ_at_reg_run(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K0 / README 7.12: sections 5-9 at item 1's REG_RUN must hash to PLAN.json's readme_rules_sha256."""
    paths = _final_runs(tmp_path, grouped_bundle)
    (paths["repo"] / README_REL).write_text(_readme(rule_note=", edited after the plan"))
    _set_reg_run_of_item_one(paths, _commit_all(paths["repo"], "a rule edited"))
    _refused(_analyse(paths), capsys, "K0", "sections 5-9")
    assert not paths["out"].exists()


def test_analyse_refuses_rule_sections_edited_after_the_runs_without_touching_a_bound_path(
        tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """README 7.12: a rule edited in a later commit (REG_RUN unchanged) must not go unnoticed — the verdict
    under the registered rules is reported first, so the analysis refuses at a HEAD whose rules differ."""
    paths = _final_runs(tmp_path, grouped_bundle)
    (paths["repo"] / README_REL).write_text(_readme(rule_note=", edited after every run"))
    _commit_all(paths["repo"], "a rule edited after the runs; item 1's REG_RUN stays what it was")
    _refused(_analyse(paths), capsys, "K0", "at HEAD")
    assert not paths["out"].exists()


def test_analyse_refuses_a_tool_other_than_the_one_committed_at_reg_run(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K16: the running v2_final.py and gate_stats.py are the blobs at item 1's REG_RUN."""
    paths = _final_runs(tmp_path, grouped_bundle)
    tool = paths["repo"] / "scripts" / "thesis" / "v2_final.py"
    original = tool.read_text()
    tool.write_text(original + "\n# changed after item 1\n")
    _set_reg_run_of_item_one(paths, _commit_all(paths["repo"], "another tool at REG_RUN"))
    _refused(_analyse(paths), capsys, "K16", "v2_final.py")
    assert not paths["out"].exists()
    tool.write_text(original)
    (paths["repo"] / "scripts" / "thesis" / "gate_stats.py").unlink()
    _set_reg_run_of_item_one(paths, _commit_all(paths["repo"], "no gate_stats.py at REG_RUN"))
    _refused(_analyse(paths), capsys, "K16", "gate_stats.py")
    assert not paths["out"].exists()


def test_analyse_refuses_a_classification_the_runs_do_not_support(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K6: the run directory of the successful attempt, (b) with a lean run 'ok', more than three attempts."""
    paths = _final_runs(tmp_path, grouped_bundle)
    run_json = paths["runs"] / "personalized" / "seed43" / "RUN.json"
    original = run_json.read_text()

    def other_dir(run):
        run["attempts"][0]["run_dir"] = run["attempts"][0]["run_dir"].rsplit("/", 1)[0] + "/20261216-999999-other"

    cases = [("successful Flower attempt", other_dir),
             ("(b)", lambda run: run.update({"classification": "b"})),
             ("4 flower attempts", lambda run: run["attempts"].extend([_attempt("flower", None, "aborted")] * 3))]
    for words, change in cases:
        run_json.write_text(original)
        _edit_json(run_json, change)
        _commit_all(paths["repo"], f"RUN.json: {words}")
        _refused(_analyse(paths), capsys, "K6", words)
        assert not paths["out"].exists()


def test_analyse_accepts_a_divergence_that_flower_recorded_as_invalid(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """README 3 (b): lean invalid_nonfinite and Flower with an invalid_nonfinite results file; its config is checked too."""
    paths = _final_runs(tmp_path, grouped_bundle, kinds={("personalized", 42): "b_flower"})
    assert _analyse(paths) == 0, capsys.readouterr().err
    analysis = json.loads((paths["out"] / "ANALYSIS.json").read_text())
    assert analysis["items"][1]["classification"] == "b" and analysis["items"][1]["failed_round"] == 12
    assert analysis["verdicts"]["H2"]["verdict"] == "invalid"
    shutil.rmtree(paths["out"])
    flower = next((paths["runs"] / "personalized" / "seed42" / "flower" / "personalized").glob("*/results.json"))
    _edit_json(flower, lambda p: p["config"].update({"run_seed": 43}))
    _commit_all(paths["repo"], "the diverged Flower run had another seed")
    _refused(_analyse(paths), capsys, "K5", "run_seed")
    assert not paths["out"].exists()


def test_analyse_refuses_a_table_of_another_bundle(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K8."""
    paths = _final_runs(tmp_path, grouped_bundle)
    for run_dir in _item_runs(paths, "pfedrec", 43):
        _edit_json(run_dir / "results.json", lambda p: p.update({"bundle_contract": "f" * 64}))
        _edit_json(run_dir / "per_user.csv.meta.json", lambda p: p.update({"bundle_contract": "f" * 64}))
    _commit_all(paths["repo"], "another bundle")
    _refused(_analyse(paths), capsys, "K8")
    assert not paths["out"].exists()


def test_analyse_refuses_a_results_file_of_another_bundle_next_to_a_right_table(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K8 on results.json itself (the per-user sidecars still name the right bundle)."""
    paths = _final_runs(tmp_path, grouped_bundle)
    for run_dir in _item_runs(paths, "personalized", 44):
        _edit_json(run_dir / "results.json", lambda p: p.update({"bundle_contract": "f" * 64}))
    _commit_all(paths["repo"], "results of another bundle")
    _refused(_analyse(paths), capsys, "K8", "results.json")
    assert not paths["out"].exists()


def test_analyse_refuses_a_lean_table_scored_on_another_bundle(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K8 and K7 hold for both paths of an item (a): only the lean sidecar names another bundle here."""
    paths = _final_runs(tmp_path, grouped_bundle)
    _, lean = _item_runs(paths, "adaptive_module", 43)
    _edit_json(lean / "per_user.csv.meta.json", lambda p: p.update({"bundle_contract": "f" * 64}))
    _commit_all(paths["repo"], "a lean table of another bundle")
    _refused(_analyse(paths), capsys, "K8", "lean/per_user.csv.meta.json")
    assert not paths["out"].exists()


def test_analyse_refuses_a_summary_that_is_not_the_mean_of_the_per_user_table(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K7: summary of results.json = recomputed from per_user.csv (both paths edited, so compare still agrees)."""
    paths = _final_runs(tmp_path, grouped_bundle)
    for run_dir in _item_runs(paths, "baseline", 43):
        _edit_json(run_dir / "results.json",
                   lambda p: p["summary"]["dense"].update({"valid_hr10": p["summary"]["dense"]["valid_hr10"] + 0.5}))
    _commit_all(paths["repo"], "a summary that is not the table's")
    _refused(_analyse(paths), capsys, "K7", "summary")
    assert not paths["out"].exists()


def test_analyse_refuses_a_run_with_another_configuration_than_the_plan(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K5: hyper-parameters, aggregation and seed of every run against PLAN.json (and the tuning row)."""
    paths = _final_runs(tmp_path, grouped_bundle)
    changes = [("lr", lambda p: p["config"]["hparams"].update({"lr": 0.03})),
               ("item_aggregation", lambda p: p["config"].update({"item_aggregation": "mean"})),
               ("run_seed", lambda p: p["config"].update({"run_seed": 7})),
               ("targets", lambda p: p["config"].update({"targets": "valid"}))]
    for word, change in changes:
        for run_dir in _item_runs(paths, "baseline", 44):
            _edit_json(run_dir / "results.json", change)
        _commit_all(paths["repo"], f"another {word}")
        _refused(_analyse(paths), capsys, "K5", word)
        assert not paths["out"].exists()
        _git(paths["repo"], "revert", "--no-edit", "HEAD")


def test_analyse_refuses_missing_or_duplicated_users(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K7: 'from the bundle' users, each exactly once, in order, with the bundle's groups."""
    paths = _final_runs(tmp_path, grouped_bundle)
    runs = _item_runs(paths, "adaptive_sum", 42)
    original = (runs[0] / "per_user.csv").read_text().splitlines()
    variants = {
        "missing": original[:4] + original[5:],
        "duplicated": original[:4] + [original[3]] + original[5:],
        "group": original[:2] + [original[2].replace(",sparse,", ",dense,")] + original[3:],
    }
    for name, lines in variants.items():
        for run_dir in runs:
            (run_dir / "per_user.csv").write_text("\n".join(lines) + "\n")
        _commit_all(paths["repo"], f"{name} user")
        _refused(_analyse(paths), capsys, "K7")
        assert not paths["out"].exists()


def test_analyse_a_diverged_seed_makes_its_configuration_invalid(tmp_path: Path, grouped_bundle: Path) -> None:
    """README 7.7 and 7.2: a diverged adaptive_sum seed -> no s(m, u), H1 'not supported, Adaptive diverged'."""
    paths = _final_runs(tmp_path, grouped_bundle, kinds={("adaptive_sum", 43): "b"})
    assert _analyse(paths) == 0
    analysis = json.loads((paths["out"] / "ANALYSIS.json").read_text())
    assert analysis["verdicts"]["H1"]["overall"] == "not_supported_adaptive_diverged"
    assert analysis["items"][8]["classification"] == "b" and analysis["items"][8]["failed_round"] == 12
    comparisons = pd.read_csv(paths["out"] / "COMPARISONS.csv")
    h1 = comparisons[(comparisons["family"] == "H1") & (comparisons["binding"] == "yes")]
    assert set(h1["verdict"]) == {"invalid"} and set(h1["holm_family_size"]) == {6}
    assert set(h1["holm_greater"]) == {1.0} and h1["mean_diff_ndcg"].isna().all()
    floor = comparisons[comparisons["family"] == "floor_all"].set_index("a")
    assert floor.loc["adaptive_sum", "verdict"] == "invalid" and floor.loc["baseline", "verdict"] != "invalid"
    assert analysis["predictions"]["F8"]["verdict"] == "true"
    assert analysis["predictions"]["F9"]["verdict"] == "indistinguishable"
    main = pd.read_csv(paths["out"] / "MAIN_TABLE.csv").set_index(["configuration", "target", "group", "metric"])
    row = main.loc[("adaptive_sum", "test", "all", "ndcg10")]
    assert row["valid_seeds"] == 2 and pd.isna(row["value_seed43"]) and pd.isna(row["mean_over_seeds"])
    assert not pd.isna(row["value_seed42"]) and pd.isna(row["sd_over_seeds"])
    assert "phân kỳ ở seed 43 (vòng 12)" in row["label"] and "trên < 3 seed" in row["label"]
    curves = pd.read_csv(paths["out"] / "LEARNING_CURVES.csv")
    assert len(curves) == 14 * 100


def test_analyse_a_diverged_rival_is_invalid_and_never_a_win(tmp_path: Path, grouped_bundle: Path) -> None:
    paths = _final_runs(tmp_path, grouped_bundle, kinds={("baseline", 44): "b"})
    assert _analyse(paths) == 0
    analysis = json.loads((paths["out"] / "ANALYSIS.json").read_text())
    comparisons = pd.read_csv(paths["out"] / "COMPARISONS.csv")
    h1 = comparisons[(comparisons["family"] == "H1") & (comparisons["binding"] == "yes")]
    by_rival = {(r["b"], r["group"]): r for _, r in h1.iterrows()}
    assert by_rival[("baseline", "all")]["verdict"] == "invalid" and by_rival[("baseline", "sparse")]["verdict"] == "invalid"
    raw = [1.0 if pd.isna(r["p_greater"]) else r["p_greater"] for _, r in h1.iterrows()]
    assert list(h1["holm_greater"]) == pytest.approx(gate_stats.holm_adjust(raw))
    assert analysis["verdicts"]["H1"]["overall"] != "supported"
    assert analysis["verdicts"]["H2"]["verdict"] == "invalid"


def test_analyse_uses_a_lean_substitute_with_its_label(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    paths = _final_runs(tmp_path, grouped_bundle, kinds={("pfedrec", 44): "lean"})
    assert _analyse(paths) == 0, capsys.readouterr().err
    main = pd.read_csv(paths["out"] / "MAIN_TABLE.csv").set_index(["configuration", "target", "group", "metric"])
    row = main.loc[("pfedrec", "test", "all", "ndcg10")]
    assert row["valid_seeds"] == 3 and row["label"] == "lean (hạ tầng): seed 44"
    expected = np.mean([ndcg_at_k(int(r)) for r in _ranks("pfedrec", 44, "test")])
    assert row["value_seed44"] == pytest.approx(expected)
    analysis = json.loads((paths["out"] / "ANALYSIS.json").read_text())
    assert analysis["items"][12]["source"] == "lean" and analysis["items"][12]["lean_substituted"] is True
    # a substitution needs three aborted Flower attempts on record (README 7.7, K6)
    shutil.rmtree(paths["out"])
    run_json = paths["runs"] / "pfedrec" / "seed44" / "RUN.json"
    _edit_json(run_json, lambda run: run.update({"attempts": run["attempts"][1:]}))
    _commit_all(paths["repo"], "only two aborted Flower attempts")
    _refused(_analyse(paths), capsys, "K6")
    assert not paths["out"].exists()


def test_analyse_refuses_an_item_whose_lean_table_differs_from_the_flower_table(tmp_path: Path, grouped_bundle: Path, capsys) -> None:
    """K12 on the committed files: the per-user tables of the two paths must be byte-identical."""
    paths = _final_runs(tmp_path, grouped_bundle)
    flower, lean = _item_runs(paths, "personalized", 42)
    lines = (lean / "per_user.csv").read_text().splitlines()
    parts = lines[1].split(",")
    parts[2] = str(int(parts[2]) % CANDIDATES + 1)               # another validation rank for user 0
    parts[3] = str(hit_at_k(int(parts[2])))
    parts[4] = str(ndcg_at_k(int(parts[2])))
    lines[1] = ",".join(parts)
    (lean / "per_user.csv").write_text("\n".join(lines) + "\n")
    _commit_all(paths["repo"], "a lean table that differs")
    _refused(_analyse(paths), capsys, "K12")
    assert not paths["out"].exists()
