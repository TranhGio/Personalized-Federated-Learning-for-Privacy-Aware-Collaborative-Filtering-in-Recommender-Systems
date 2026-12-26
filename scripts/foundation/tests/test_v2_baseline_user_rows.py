"""The tool of the registered Baseline user-row diagnostic (``scripts/thesis/v2_baseline_user_rows.py``).

README ``results/federated_v2/baseline_user_rows/README.md`` v1.1, section 12, tests (a)-(i). Synthetic inputs
only: three tiny lean Baseline runs (seeds 42, 43, 44, ``--save-states all``) on a synthetic bundle with the three
user groups, laid out as the committed Flower runs and the archive of the training machine (RUN.json,
CROSSCHECK.json, MANIFEST.sha256). No real saved state is read; the training machine's preconditions are injected
through ``Preconditions`` (the command line always uses the registered ones).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from fedrec_foundation.hashing import sha256_file  # noqa: E402
from fedrec_foundation.mapping import CanonicalMapping, save_mapping  # noqa: E402
from fedrec_foundation.v2.bundle import load_bundle_v2, publish_bundle_v2  # noqa: E402
from fedrec_foundation.v2.candidates import build_eval_lists  # noqa: E402
from fedrec_foundation.v2.lean_run import build_method  # noqa: E402
from fedrec_foundation.v2.lean_run import main as lean_main  # noqa: E402
from fedrec_foundation.v2.ranking import ndcg_at_k  # noqa: E402
from fedrec_foundation.v2.split import build_split_v2  # noqa: E402
from thesis import v2_baseline_user_rows as tool  # noqa: E402
from thesis import v2_final  # noqa: E402

SEEDS = (42, 43, 44)
ROUNDS = 3
RUN_IDS = {42: "20261222-000001-aaaaa1", 43: "20261222-000002-aaaaa2", 44: "20261222-000003-aaaaa3"}
# 30 users: 10 sparse, 10 medium, 10 dense (interactions without the test item: 5-14, 34-43, 104-113)
COUNTS = [6 + k for k in range(10)] + [35 + k for k in range(10)] + [105 + k for k in range(10)]
NUM_ITEMS = 151                                                   # prime: (7u + 3j) % 151 is distinct for j < 151


# ---------------------------------------------------------------------------
# fixture: three lean Baseline runs laid out as the committed runs and the archive
# ---------------------------------------------------------------------------


def _frames() -> Tuple[pd.DataFrame, pd.DataFrame, CanonicalMapping]:
    rows = [(u + 1, (7 * u + 3 * j) % NUM_ITEMS + 1, 3 + (u + j) % 3, j) for u, c in enumerate(COUNTS) for j in range(c)]
    ratings = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating", "timestamp"])
    movies = pd.DataFrame({"movie_id": list(range(1, NUM_ITEMS + 1)), "title": [f"m{i}" for i in range(NUM_ITEMS)],
                           "genres": ["Drama|Comedy" if i % 2 else "Action" for i in range(1, NUM_ITEMS + 1)]})
    mapping = CanonicalMapping(user2idx={u + 1: u for u in range(len(COUNTS))},
                               item2idx={i + 1: i for i in range(NUM_ITEMS)},
                               num_users=len(COUNTS), num_items=NUM_ITEMS)
    return ratings, movies, mapping


def _publish_bundle(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ratings, movies, mapping = _frames()
    source = out_dir / "_source_mapping.json"
    save_mapping(mapping, str(source))
    split = build_split_v2(ratings, mapping, movies, mapping_sha256=sha256_file(source), raw_data_hash="synthetic")
    index = publish_bundle_v2(out_dir, source, split, build_eval_lists(split, num_negatives=19))
    source.unlink()
    return index


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_manifest(archive_seed: Path) -> str:
    files = sorted(p for p in archive_seed.rglob("*.pt"))
    text = "".join(f"{_sha(p)}  {p.relative_to(archive_seed).as_posix()}\n" for p in files)
    (archive_seed / "MANIFEST.sha256").write_text(text)
    return _sha(archive_seed / "MANIFEST.sha256")


def _set_manifest_sha(root: Path, seed: int, sha: str) -> None:
    path = root / "runs" / f"seed{seed}" / "RUN.json"
    run = json.loads(path.read_text())
    run["private_state"]["manifest_sha256"] = sha
    _write_json(path, run)


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> Path:
    """The bundle, the lean runs, the runs directory and the archive (never modified; copy before tampering)."""
    root = tmp_path_factory.mktemp("user_rows")
    _publish_bundle(root / "bundle")
    for seed in SEEDS:
        lean = root / "lean" / f"seed{seed}"
        code = lean_main(["--method", "baseline", "--seed", str(seed), "--out", str(lean), "--rounds", str(ROUNDS),
                          "--fraction-train", "0.3", "--eval-every", "1", "--item-aggregation", "rowwise",
                          "--targets", "both", "--save-states", "all", "--bundle", str(root / "bundle"), "--unpinned",
                          "--set", "embedding_dim=8", "--set", "lr=0.05"])
        assert code == 0
        run_id = RUN_IDS[seed]
        item = root / "runs" / f"seed{seed}"
        flower = item / "flower" / "baseline" / run_id
        flower.mkdir(parents=True)
        for name in ("results.json", "per_user.csv", "per_user.csv.meta.json"):
            shutil.copy2(lean / name, flower / name)
        archive_seed = root / "archive" / f"seed{seed}"
        (archive_seed / run_id / "global").mkdir(parents=True)
        for state in sorted(lean.glob("global_state_round_*.pt")):
            shutil.copy2(state, archive_seed / run_id / "global" / state.name)
        manifest_sha = _write_manifest(archive_seed)
        results = json.loads((lean / "results.json").read_text())
        table_sha = _sha(lean / "per_user.csv")
        _write_json(item / "CROSSCHECK.json", {
            "identical": True, "final_global_sha256": [results["final_global_sha256"]] * 2,
            "per_user_csv_sha256": {"flower": table_sha, "lean": table_sha}})
        _write_json(item / "RUN.json", {
            "configuration": "baseline", "seed": seed, "classification": "a", "lean_substituted": False,
            "crosscheck_identical": True,
            "attempts": [{"path": "lean", "results_status": "ok", "run_dir": str(lean)},
                         {"path": "flower", "results_status": "ok", "run_dir": f"runs/seed{seed}/flower/baseline/{run_id}",
                          "run_environment": results["environment"]}],
            "private_state": {"archive_path": str(archive_seed), "manifest_sha256": manifest_sha}})
    return root


def _copy(base: Path, tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    shutil.copytree(base, root)
    return root


def _registration(root: Path) -> tool.Registration:
    final, manifest, selected, outside = {}, {}, {}, set()
    for seed in SEEDS:
        results = json.loads((root / "runs" / f"seed{seed}" / "flower" / "baseline" / RUN_IDS[seed] / "results.json")
                             .read_text())
        final[seed] = results["final_global_sha256"]
        selected[seed] = hashlib.sha256(json.dumps(results["selected_clients_per_round"]).encode()).hexdigest()
        manifest[seed] = _sha(root / "archive" / f"seed{seed}" / "MANIFEST.sha256")
        outside.add(len(COUNTS) - len(results["selected_clients_per_round"][0]))
    assert len(outside) == 1
    contract = json.loads((root / "bundle" / "index_v2.json").read_text())["contract_sha256"]
    return tool.Registration(run_ids=dict(RUN_IDS), final_global_sha256=final, manifest_sha256=manifest,
                             selected_sha256=selected, bundle_contract=contract, final_round=ROUNDS,
                             users_not_in_round_1=outside.pop(), users_heavy=0,
                             group_sizes={"sparse": 10, "medium": 10, "dense": 10})


def _here() -> tool.Preconditions:
    """The preconditions of this machine, without the git checks (tests only)."""
    return tool.Preconditions(hostname=socket.gethostname(), python_version=platform.python_version(),
                              torch_version=str(torch.__version__), numpy_version=str(np.__version__),
                              torch_threads=1, code_commit=None, code_paths=(), clean_paths=(), committed_inputs=False)


def _config(root: Path, out: Any = "default", **changes: Any) -> tool.AnalyseConfig:
    kwargs: Dict[str, Any] = dict(runs_dir=root / "runs", states_root=root / "archive",
                                  out=root / "out" if out == "default" else out, bundle=root / "bundle",
                                  preconditions=_here(), registration=_registration(root), argv=["test"])
    kwargs.update(changes)
    return tool.AnalyseConfig(**kwargs)


def _retamper(root: Path, seed: int, round_num: int, change) -> None:
    """Change one archived state, then rewrite its manifest and RUN.json so that only the content differs."""
    path = root / "archive" / f"seed{seed}" / RUN_IDS[seed] / "global" / f"global_state_round_{round_num:03d}.pt"
    state = torch.load(str(path), weights_only=True)
    change(state)
    torch.save(state, str(path))
    _set_manifest_sha(root, seed, _write_manifest(root / "archive" / f"seed{seed}"))


def _no_block_computation(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("a Block A / Block B quantity was computed before every check passed")

    for name in ("block_a_seed", "block_b_seed", "block_b_statistics", "derangement", "substituted_tables",
                 "reporting", "predictions"):
        monkeypatch.setattr(tool, name, forbidden)


@pytest.fixture(scope="module")
def full_run(base: Path, tmp_path_factory) -> Tuple[Path, Dict[str, Any]]:
    out = tmp_path_factory.mktemp("full") / "out"
    payload = tool.analyse(_config(base, out=out))
    return out, payload


# ---------------------------------------------------------------------------
# (a) a small lean Baseline run: T4, T1, T2, T5, T3 pass, OWN = per_user.csv
# ---------------------------------------------------------------------------


def test_a_every_check_passes_on_a_lean_run_and_own_reproduces_the_per_user_table(base: Path, full_run) -> None:
    out, payload = full_run
    checks = payload["trust_checks"]
    assert checks["order"] == ["T4", "T1", "T2", "T5", "T3"]
    assert all(checks[name]["status"] == "pass" for name in checks["order"])
    for seed in SEEDS:
        assert checks["T3"][str(seed)] == {"valid_rank_mismatches": 0, "test_rank_mismatches": 0}
        assert checks["T2"][str(seed)]["rows_differing_user_embeddings"] == 0
        results = json.loads((base / "runs" / f"seed{seed}" / "flower" / "baseline" / RUN_IDS[seed] / "results.json")
                             .read_text())
        assert checks["T2"][str(seed)]["users_not_in_round_1"] == 30 - len(results["selected_clients_per_round"][0])
    frame = pd.read_csv(out / "PER_USER.csv.gz")
    assert tuple(frame.columns) == tool.PER_USER_COLUMNS and len(frame) == 3 * 30
    for seed in SEEDS:
        committed = pd.read_csv(base / "runs" / f"seed{seed}" / "flower" / "baseline" / RUN_IDS[seed] / "per_user.csv")
        rows = frame[frame["seed"] == seed]
        assert rows["own_valid_rank"].tolist() == committed["valid_rank"].tolist()
        assert rows["own_test_rank"].tolist() == committed["test_rank"].tolist()
        own_mean = payload["block_b"]["means"]["own_test"]["all"][f"seed{seed}"]
        assert own_mean == pytest.approx(committed["test_ndcg10"].mean(), abs=1e-12)


def test_a_the_outputs_are_deterministic_and_hold_the_registered_keys(base: Path, full_run, tmp_path: Path) -> None:
    out, payload = full_run
    raw = (out / "PER_USER.csv.gz").read_bytes()
    assert raw[4:8] == b"\x00\x00\x00\x00"                        # gzip mtime 0
    text = (out / "ANALYSIS.json").read_text()
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    for key in ("tool", "tool_commit", "tool_sha256", "created_at", "argv", "route", "preconditions", "environment",
                "inputs", "trust_checks", "derangement", "block_a", "block_b", "reporting", "predictions"):
        assert key in payload, key
    assert set(payload["block_b"]) == {"means", "comparisons", "counts", "rank_change"}
    assert set(payload["predictions"]) == {"A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3"}
    again = tmp_path / "again"
    second = tool.analyse(_config(base, out=again))
    assert (again / "PER_USER.csv.gz").read_bytes() == raw
    for key in ("block_a", "block_b", "reporting", "predictions", "derangement", "inputs"):
        assert json.dumps(v2_final._clean(second[key]), sort_keys=True) == \
            json.dumps(v2_final._clean(payload[key]), sort_keys=True), key


def test_a_block_b_ranks_are_those_of_the_substituted_states(base: Path, full_run) -> None:
    out, payload = full_run
    frame = pd.read_csv(out / "PER_USER.csv.gz")
    bundle = load_bundle_v2(base / "bundle", expected_contract=None)
    lists = bundle.lists
    for seed in SEEDS:
        state = torch.load(str(base / "lean" / f"seed{seed}" / f"global_state_round_{ROUNDS:03d}.pt"), weights_only=True)
        method = build_method("baseline", bundle, {"embedding_dim": 8, "lr": 0.05}, "cpu")
        initial = method.initial_global(seed)
        rows = frame[frame["seed"] == seed].reset_index(drop=True)
        users = state["user_embeddings.weight"]
        pbar = users.numpy().astype(np.float64).mean(axis=0).astype(np.float32)
        for u in (0, 12, 25):
            def rank(row: np.ndarray, target: str) -> int:
                cands = lists.test_candidates[u] if target == "test" else lists.valid_candidates[u]
                pos = int(lists.test_pos_index[u] if target == "test" else lists.valid_pos_index[u])
                q = state["item_embeddings.weight"][torch.as_tensor(cands, dtype=torch.long)]
                b = state["item_bias.weight"][torch.as_tensor(cands, dtype=torch.long)].squeeze(-1)
                scores = (state["global_bias"] + state["user_bias.weight"][u] + b
                          + (torch.as_tensor(row).unsqueeze(0) * q).sum(dim=1)).numpy().astype(np.float64)
                return 1 + int((scores > scores[pos]).sum()) + int((scores[:pos] == scores[pos]).sum())

            assert rows.loc[u, "s1_test_rank"] == rank(pbar, "test")
            assert rows.loc[u, "s1_valid_rank"] == rank(pbar, "valid")
            assert rows.loc[u, "s2_test_rank"] == rank(initial["user_embeddings.weight"][u].numpy(), "test")
            donor = int(rows.loc[u, "s3_donor"])
            assert rows.loc[u, "s3_test_rank"] == rank(users[donor].numpy(), "test")
            p0 = initial["user_embeddings.weight"][u].double().numpy()
            p1 = users[u].double().numpy()
            assert rows.loc[u, "r"] == pytest.approx(np.linalg.norm(p1 - p0) / np.linalg.norm(p0), rel=1e-12)


def test_a_block_a_table_quantities_follow_their_definitions(monkeypatch) -> None:
    rng = np.random.default_rng(0)
    n, dim = 12, 4
    p0 = torch.from_numpy(rng.uniform(-0.3, 0.3, (n, dim)).astype(np.float32))
    p1 = p0 + torch.from_numpy(rng.normal(0, 0.2, (n, dim)).astype(np.float32))
    common = {"item_embeddings.weight": torch.ones(5, dim), "item_bias.weight": torch.zeros(5, 1)}
    initial = {"user_embeddings.weight": p0, "user_bias.weight": torch.zeros(n, 1), "global_bias": torch.zeros(1), **common}
    final = {"user_embeddings.weight": p1, "user_bias.weight": torch.zeros(n, 1), "global_bias": torch.zeros(1), **common}
    groups = np.asarray(["sparse"] * 4 + ["medium"] * 4 + ["dense"] * 4)
    n_train = np.asarray([5, 6, 7, 8, 50, 51, 52, 53, 600, 601, 602, 603])
    record, arrays = tool.block_a_seed(initial, final, groups, n_train, np.arange(n))
    a, b = p0.double().numpy(), p1.double().numpy()
    light = n_train <= 512
    assert record["table"]["mean_abs_ratio"] == pytest.approx(np.abs(b).mean() / np.abs(a).mean(), rel=1e-12)
    assert record["table"]["mean_abs_ratio_light"] == pytest.approx(np.abs(b[light]).mean() / np.abs(a[light]).mean(),
                                                                    rel=1e-12)
    assert record["table"]["users_heavy"] == 4
    r = np.linalg.norm(b - a, axis=1) / np.linalg.norm(a, axis=1)
    assert record["groups"]["dense"]["r_median"] == pytest.approx(np.median(r[8:]), rel=1e-12)
    assert record["groups"]["all"]["r_p10"] == pytest.approx(np.percentile(r, 10), rel=1e-12)
    assert record["table"]["norm_pbar_p100"] == pytest.approx(np.linalg.norm(b.mean(axis=0)), rel=1e-12)
    assert record["table"]["user_bias_max_abs_delta"] == 0.0 and record["table"]["global_bias_abs_delta"] == 0.0
    assert np.allclose(arrays["r"], r, rtol=1e-12)


def test_a_block_a_group_statistics_and_the_s1_rank_change_by_hand(base: Path, full_run) -> None:
    """[m11] cos, the median of ||p_u^100|| / ||p_u^0||, the two shares, the two Spearman values and the S1 rank
    change (share, median |delta rank|), computed here from the states and from S1 ranks scored by hand."""
    from scipy.stats import spearmanr

    out, payload = full_run
    bundle = load_bundle_v2(base / "bundle", expected_contract=None)
    groups = np.asarray(bundle.split.user_group).astype(str)
    n_train = np.diff(bundle.split.train_indptr)
    lists = bundle.lists
    frame = pd.read_csv(out / "PER_USER.csv.gz")
    for seed in SEEDS:
        results = json.loads((base / "lean" / f"seed{seed}" / "results.json").read_text())
        k = np.zeros(groups.size, dtype=np.int64)
        for users in results["selected_clients_per_round"]:
            k[users] += 1
        state = torch.load(str(base / "lean" / f"seed{seed}" / f"global_state_round_{ROUNDS:03d}.pt"), weights_only=True)
        p0 = build_method("baseline", bundle, {"embedding_dim": 8}, "cpu").initial_global(seed)[
            "user_embeddings.weight"].double().numpy()
        p1 = state["user_embeddings.weight"].double().numpy()
        n0, n1 = np.linalg.norm(p0, axis=1), np.linalg.norm(p1, axis=1)
        r = np.linalg.norm(p1 - p0, axis=1) / n0
        cos = (p0 * p1).sum(axis=1) / (n0 * n1)
        pbar = state["user_embeddings.weight"].numpy().astype(np.float64).mean(axis=0).astype(np.float32)
        s1 = []
        for u in range(groups.size):
            cands = torch.as_tensor(lists.test_candidates[u], dtype=torch.long)
            pos = int(lists.test_pos_index[u])
            scores = (state["global_bias"] + state["user_bias.weight"][u] + state["item_bias.weight"][cands].squeeze(-1)
                      + (torch.as_tensor(pbar).unsqueeze(0) * state["item_embeddings.weight"][cands]).sum(dim=1))
            scores = scores.numpy().astype(np.float64)
            s1.append(1 + int((scores > scores[pos]).sum()) + int((scores[:pos] == scores[pos]).sum()))
        s1 = np.asarray(s1)
        own = pd.read_csv(base / "runs" / f"seed{seed}" / "flower" / "baseline" / RUN_IDS[seed] / "per_user.csv")[
            "test_rank"].to_numpy()
        assert frame[frame["seed"] == seed]["s1_test_rank"].tolist() == s1.tolist()
        record = payload["block_a"]["per_seed"][str(seed)]["groups"]
        change = payload["block_b"]["rank_change"]
        for scope in ("all",) + tool.GROUPS:
            m = np.ones(groups.size, dtype=bool) if scope == "all" else groups == scope
            got = record[scope]
            assert got["cos_median"] == pytest.approx(np.median(cos[m]), rel=1e-12)
            assert got["norm_ratio_median"] == pytest.approx(np.median(n1[m] / n0[m]), rel=1e-12)
            assert got["share_r_above_1"] == pytest.approx(np.mean(r[m] > 1.0), abs=0)
            assert got["share_r_below_0_1"] == pytest.approx(np.mean(r[m] < 0.1), abs=0)
            assert got["r_mean"] == pytest.approx(np.mean(r[m]), rel=1e-12)
            assert got["r_p90"] == pytest.approx(np.percentile(r[m], 90), rel=1e-12)
            assert got["spearman_r_n_train"] == pytest.approx(spearmanr(r[m], n_train[m]).statistic, rel=1e-12)
            assert got["spearman_r_participations"] == pytest.approx(spearmanr(r[m], k[m]).statistic, rel=1e-12)
            assert change[scope]["share_changed"][f"seed{seed}"] == pytest.approx(np.mean(s1[m] != own[m]), abs=0)
            assert change[scope]["median_abs_change"][f"seed{seed}"] == pytest.approx(
                np.median(np.abs(s1[m] - own[m])), abs=0)


# ---------------------------------------------------------------------------
# (b) T2 fails on a changed row of a user not in round 1; (c) T1 fails on another state
# ---------------------------------------------------------------------------


def test_b_a_changed_row_of_a_user_not_in_round_one_fails_t2_and_writes_nothing(
        base: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    root = _copy(base, tmp_path)
    results = json.loads((root / "runs" / "seed43" / "flower" / "baseline" / RUN_IDS[43] / "results.json").read_text())
    outsider = next(u for u in range(30) if u not in results["selected_clients_per_round"][0])

    def change(state: Dict[str, torch.Tensor]) -> None:
        state["user_embeddings.weight"][outsider, 0] += 1e-3

    _retamper(root, 43, 1, change)
    _no_block_computation(monkeypatch)
    cfg = _config(root)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(cfg)
    assert failed.value.check == "T2"
    assert not (root / "out").exists() or not any((root / "out").iterdir())
    printed = capsys.readouterr().out
    assert "T4" in printed and "T1" in printed and "T2" in printed and "FAIL" in printed
    assert "T5" not in printed and "T3" not in printed and "Block" not in printed


def test_b_the_command_line_exits_three_on_a_failed_check(base: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    root = _copy(base, tmp_path)
    results = json.loads((root / "runs" / "seed42" / "flower" / "baseline" / RUN_IDS[42] / "results.json").read_text())
    outsider = next(u for u in range(30) if u not in results["selected_clients_per_round"][0])
    _retamper(root, 42, 1, lambda s: s["user_bias.weight"].__setitem__((outsider, 0), 0.5))
    registration = _registration(root)
    real = tool.AnalyseConfig

    def injected(**kwargs: Any) -> tool.AnalyseConfig:     # the command line with the test preconditions injected
        kwargs.update(preconditions=_here(), registration=registration, bundle=root / "bundle")
        return real(**kwargs)

    monkeypatch.setattr(tool, "AnalyseConfig", injected)
    code = tool.main(["analyse", "--runs-dir", str(root / "runs"), "--states-root", str(root / "archive"),
                      "--out", str(root / "out")])
    assert code == 3
    assert "FAIL T2" in capsys.readouterr().err
    assert not (root / "out" / "ANALYSIS.json").exists() and not (root / "out" / "PER_USER.csv.gz").exists()


def test_c_a_state_with_another_hash_fails_t1(base: Path, tmp_path: Path, monkeypatch) -> None:
    root = _copy(base, tmp_path)
    _retamper(root, 44, ROUNDS, lambda s: s["item_bias.weight"].__setitem__((0, 0), s["item_bias.weight"][0, 0] + 1e-4))
    _no_block_computation(monkeypatch)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T1" and "_state_sha256" in str(failed.value)


def test_c_a_file_that_is_not_its_manifest_line_fails_t1(base: Path, tmp_path: Path) -> None:
    root = _copy(base, tmp_path)
    path = root / "archive" / "seed42" / RUN_IDS[42] / "global" / "global_state_round_001.pt"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T1" and "manifest" in str(failed.value)


def test_c_a_manifest_or_run_json_other_than_registered_fails_t1(base: Path, tmp_path: Path) -> None:
    root = _copy(base, tmp_path)
    run_path = root / "runs" / "seed43" / "RUN.json"
    run = json.loads(run_path.read_text())
    run["classification"] = "c"
    _write_json(run_path, run)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T1" and "classification" in str(failed.value)


def test_t4_fails_on_another_client_selection(base: Path, tmp_path: Path) -> None:
    root = _copy(base, tmp_path)
    registration = _registration(root)
    selected = dict(registration.selected_sha256)
    selected[43] = "0" * 64
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root, registration=replace(registration, selected_sha256=selected)))
    assert failed.value.check == "T4"


def test_t5_fails_on_a_non_finite_tensor_after_t1_and_t2_pass(base: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    root = _copy(base, tmp_path)
    _retamper(root, 42, 1, lambda s: s["item_bias.weight"].__setitem__((3, 0), float("nan")))   # no hash of its own
    _no_block_computation(monkeypatch)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T5" and "item_bias.weight" in str(failed.value)
    printed = capsys.readouterr().out
    assert "T2 (" in printed and "T5 (finite tensors): FAIL" in printed and "T3 (" not in printed


def test_t5_fails_on_a_non_finite_substituted_table_before_block_a_and_writes_nothing(
        base: Path, tmp_path: Path, monkeypatch) -> None:
    """[m4] The S1, S2, S3 tables are built and checked before Block A is computed."""
    root = _copy(base, tmp_path)
    monkeypatch.setattr(tool, "mean_row_table", lambda users: torch.full_like(users, float("inf")))

    def no_block_a(*args, **kwargs):
        raise AssertionError("Block A was computed before the substituted tables were checked")

    monkeypatch.setattr(tool, "block_a_seed", no_block_a)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T5" and "S1" in str(failed.value)
    assert not (root / "out" / "ANALYSIS.json").exists() and not (root / "out" / "PER_USER.csv.gz").exists()


def test_t3_fails_when_one_committed_rank_differs(base: Path, tmp_path: Path, monkeypatch) -> None:
    root = _copy(base, tmp_path)
    path = root / "runs" / "seed44" / "flower" / "baseline" / RUN_IDS[44] / "per_user.csv"
    table = pd.read_csv(path)
    table.loc[7, "test_rank"] = table.loc[7, "test_rank"] % 20 + 1
    table.to_csv(path, index=False)
    _no_block_computation(monkeypatch)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T3" and "1 test ranks differ" in str(failed.value)


# ---------------------------------------------------------------------------
# the route: the archive only; a re-run replaces a missing or corrupted archived file only
# ---------------------------------------------------------------------------


def test_a_missing_archived_file_is_replaced_by_the_re_run_of_its_seed(base: Path, tmp_path: Path) -> None:
    root = _copy(base, tmp_path)
    (root / "archive" / "seed43" / RUN_IDS[43] / "global" / f"global_state_round_{ROUNDS:03d}.pt").unlink()
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root))
    assert failed.value.check == "T1" and "missing" in str(failed.value)
    payload = tool.analyse(_config(root, out=tmp_path / "out", route="reexecution",
                                   states_dirs={43: root / "lean" / "seed43"}))
    assert payload["route"]["reexecuted"] == {"43": {"round_001": "archive", f"round_{ROUNDS:03d}": "reexecution"}}
    assert payload["inputs"]["43"]["replaced"] == {f"round_{ROUNDS:03d}": "missing"}
    assert payload["inputs"]["43"]["reexecution"]["per_user_csv_sha256"] is not None


def test_a_re_run_for_a_seed_whose_archive_is_intact_is_an_argument_error(base: Path, tmp_path: Path, monkeypatch,
                                                                        capsys) -> None:
    """[m2] Refused (exit 2) before any state of that seed is read, not a failed T1."""
    root = _copy(base, tmp_path)

    def no_load(*args, **kwargs):
        raise AssertionError("a state was loaded before the route was refused")

    monkeypatch.setattr(tool, "_load_state", no_load)
    with pytest.raises(tool.Refused) as refused:
        tool.analyse(_config(root, route="reexecution", states_dirs={42: root / "lean" / "seed42"}))
    assert refused.value.what == "arguments" and "only route" in str(refused.value)
    registration = _registration(root)
    real = tool.AnalyseConfig

    def injected(**kwargs: Any) -> tool.AnalyseConfig:
        kwargs.update(preconditions=_here(), registration=registration, bundle=root / "bundle")
        return real(**kwargs)

    monkeypatch.setattr(tool, "AnalyseConfig", injected)
    code = tool.main(["analyse", "--route", "reexecution", "--states-dir", f"42={root / 'lean' / 'seed42'}",
                      "--runs-dir", str(root / "runs"), "--states-root", str(root / "archive"), "--out", str(root / "out")])
    assert code == 2 and "REFUSED arguments" in capsys.readouterr().err
    assert not (root / "out").exists()


def test_the_fallback_without_a_manifest_fails_t1(base: Path, tmp_path: Path) -> None:
    """[m1] The manifest is required on the fallback too; it decides which file is missing or corrupted."""
    root = _copy(base, tmp_path)
    cfg = _config(root, route="reexecution", states_dirs={43: root / "lean" / "seed43"})
    (root / "archive" / "seed43" / "MANIFEST.sha256").unlink()
    (root / "archive" / "seed43" / RUN_IDS[43] / "global" / f"global_state_round_{ROUNDS:03d}.pt").unlink()
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(cfg)
    assert failed.value.check == "T1" and "MANIFEST.sha256 is missing" in str(failed.value)
    assert not (root / "out").exists()


def test_a_re_run_recorded_on_another_machine_fails_t1(base: Path, tmp_path: Path) -> None:
    """[R1] The re-run's host name and library versions must be the registered ones."""
    for key, value in (("hostname", "another-host"), ("torch_version", "0.0.0"), ("numpy_version", "0.0"),
                       ("python_version", "2.7.18")):
        root = _copy(base, tmp_path / key)
        (root / "archive" / "seed42" / RUN_IDS[42] / "global" / "global_state_round_001.pt").unlink()
        rerun = root / "lean" / "seed42"
        results = json.loads((rerun / "results.json").read_text())
        results["environment"][key] = value
        _write_json(rerun / "results.json", results)
        with pytest.raises(tool.CheckFailed) as failed:
            tool.analyse(_config(root, route="reexecution", states_dirs={42: rerun}))
        assert failed.value.check == "T1" and key in str(failed.value)


def test_a_re_run_that_is_not_the_recorded_run_fails_t1(base: Path, tmp_path: Path) -> None:
    root = _copy(base, tmp_path)
    (root / "archive" / "seed44" / RUN_IDS[44] / "global" / "global_state_round_001.pt").unlink()
    rerun = root / "lean" / "seed44"
    results = json.loads((rerun / "results.json").read_text())
    results["train_loss_per_round"][0] += 1.0
    _write_json(rerun / "results.json", results)
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root, route="reexecution", states_dirs={44: rerun}))
    assert failed.value.check == "T1" and "train_loss_per_round" in str(failed.value)


# ---------------------------------------------------------------------------
# (d) the S3 derangement
# ---------------------------------------------------------------------------


def test_d_the_derangement_has_no_fixed_point_stays_in_the_group_and_is_deterministic(base: Path) -> None:
    groups = np.asarray(load_bundle_v2(base / "bundle", expected_contract=None).split.user_group)
    donor = tool.derangement(groups)
    assert donor.dtype == np.int64 and sorted(donor.tolist()) == list(range(groups.size))   # a permutation
    assert not (donor == np.arange(groups.size)).any()
    assert (groups[donor] == groups).all()
    for group in tool.GROUPS:                                          # one cycle through the whole group
        members = np.flatnonzero(groups == group)
        seen, user = set(), int(members[0])
        while user not in seen:
            seen.add(user)
            user = int(donor[user])
        assert seen == set(members.tolist())
    assert tool.donor_sha256(tool.derangement(groups)) == tool.donor_sha256(donor)
    assert tool.donor_sha256(donor) == hashlib.sha256(donor.astype("<i8").tobytes()).hexdigest()


def test_d_the_derangement_is_the_registered_construction() -> None:
    groups = np.asarray(["dense", "sparse", "medium", "sparse", "dense", "medium", "sparse", "dense", "medium", "sparse"])
    rng = np.random.default_rng(42)
    expected = np.full(groups.size, -1, dtype=np.int64)
    for group in ("sparse", "medium", "dense"):
        perm = rng.permutation(np.flatnonzero(groups == group))
        for k in range(perm.size):
            expected[perm[k]] = perm[(k + 1) % perm.size]
    np.random.seed(7)                                                   # no global state is used
    assert tool.derangement(groups).tolist() == expected.tolist()
    with pytest.raises(ValueError):
        tool.derangement(np.asarray(["sparse", "medium", "medium"]))


def test_d_the_derangement_is_recorded_with_its_hash(full_run) -> None:
    _, payload = full_run
    record = payload["derangement"]
    assert record["seed"] == 42 and record["fixed_points"] == 0 and record["cross_group"] == 0
    assert len(record["donor_sha256"]) == 64 and "default_rng(42)" in record["construction"]


# ---------------------------------------------------------------------------
# (e) S1: the ranking does not depend on the user (no two S1 scores closer than 1e-4)
# ---------------------------------------------------------------------------


def test_e_the_s1_rank_is_the_rank_with_the_user_bias_set_to_zero(base: Path) -> None:
    bundle = load_bundle_v2(base / "bundle", expected_contract=None)
    method = build_method("baseline", bundle, {"embedding_dim": 8}, "cpu")
    rng = np.random.default_rng(3)
    n, items = bundle.split.num_users, bundle.split.num_items
    state = {
        "user_embeddings.weight": torch.from_numpy(rng.normal(0, 0.1, (n, 8)).astype(np.float32)),
        "user_bias.weight": torch.from_numpy(rng.normal(0, 1.0, (n, 1)).astype(np.float32)),
        "item_embeddings.weight": torch.from_numpy(rng.normal(0, 0.001, (items, 8)).astype(np.float32)),
        "item_bias.weight": torch.from_numpy((rng.permutation(items) * 0.01).reshape(items, 1).astype(np.float32)),
        "global_bias": torch.zeros(1),
    }
    s1 = dict(state)
    s1["user_embeddings.weight"] = tool.mean_row_table(state["user_embeddings.weight"])
    users = list(range(n))
    for u in users:                                                    # the condition of the test holds here
        scores = np.sort(method.client_scores(s1, {}, {}, u, bundle.lists.test_candidates[u]))
        assert np.diff(scores).min() >= 1e-4
    without_bias = dict(s1)
    without_bias["user_bias.weight"] = torch.zeros_like(state["user_bias.weight"])
    for target in ("test", "valid"):
        with_bias = tool.score_ranks(method, s1, bundle, target, users, "S1")
        assert with_bias.tolist() == tool.score_ranks(method, without_bias, bundle, target, users, "S1 b=0").tolist()
    rows = s1["user_embeddings.weight"].numpy()
    assert (rows == rows[0]).all() and rows.dtype == np.float32


# ---------------------------------------------------------------------------
# (f) the reporting case on synthetic L, U, D
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("low,high,d_seed,case", [
    (-0.005, 0.005, (0.001, -0.001, 0.0), "i"),
    (-0.01, 0.005, (0.0, 0.0, 0.0), "iii"),                  # L = -0.01 exactly: not (i)
    (-0.005, 0.01, (0.0, 0.0, 0.0), "iii"),                  # U = +0.01 exactly: not (i)
    (-0.03, -0.01, (-0.02, -0.02, -0.02), "ii+"),            # U <= -0.01, every D_S < 0
    (-0.03, -0.01, (-0.02, -0.02, 0.0), "iii"),              # U <= -0.01 with one D_S >= 0
    (-0.03, -0.012, (-0.02, 0.001, -0.02), "iii"),
    (0.01, 0.03, (0.02, 0.02, 0.02), "ii-"),                 # L >= 0.01 with three D_S > 0
    (0.011, 0.03, (0.02, 0.02, 0.0), "iii"),                 # one D_S = 0
    (-0.02, 0.02, (0.0, 0.0, 0.0), "iii"),                   # wide interval
    (float("nan"), 0.0, (0.0, 0.0, 0.0), "iii"),
])
def test_f_the_reporting_case_follows_section_five(low: float, high: float, d_seed, case: str) -> None:
    assert tool.reporting_case(low, high, list(d_seed)) == case


def test_f_the_group_outside_the_margin_is_named_only_in_case_i() -> None:
    def row(low: float, high: float) -> Dict[str, Any]:
        return {"ci95_bind_low": low, "ci95_bind_high": high, "mean_diff_ndcg": (low + high) / 2,
                "d_seed42": 0.0, "d_seed43": 0.0, "d_seed44": 0.0}

    means = {"own_test": {"all": {"mean_over_seeds": 0.2}}}
    comparisons = {"S1_test": {"all": row(-0.004, 0.004), "sparse": row(0.01, 0.03), "medium": row(-0.03, -0.012),
                               "dense": row(-0.02, 0.0)}}
    report = tool.reporting(comparisons, means)
    assert report["case"] == "i"
    assert [(g["group"], g["side"]) for g in report["group_outside_margin"]] == [("sparse", "above"), ("medium", "below")]
    assert report["c_interval"] == [-0.004, 0.004] and report["interval_includes_zero"] is True
    comparisons["S1_test"]["all"] = row(-0.05, 0.05)
    assert tool.reporting(comparisons, means)["group_outside_margin"] is None


def test_f_the_predictions_follow_section_seven(full_run) -> None:
    _, payload = full_run
    out = payload["predictions"]
    case = payload["reporting"]["case"]
    assert out["B1"]["verdict"] == {"i": "true", "ii+": "false", "ii-": "false"}.get(case, "indistinguishable")
    a1 = out["A1"]["quantity"]
    assert out["A1"]["verdict"] == ("true" if a1 < 0.18 else "false" if a1 > 0.22 else "indistinguishable")
    for name in ("A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3"):
        assert out[name]["verdict"] in ("true", "false", "indistinguishable")
    tb = payload["block_a"]["mean_over_seeds"]["groups"]["sparse"]["r_median"]
    per_seed = [payload["block_a"]["per_seed"][str(s)]["groups"]["sparse"]["r_median"] for s in SEEDS]
    assert tb == pytest.approx(np.mean(per_seed), rel=1e-12)
    assert out["A5"]["verdict"] == "true"                      # BPR gives the biases exactly zero gradient


def _predicted(a1: float = 0.1, a2: float = 0.3, a3: float = 0.6, a4: float = 1.3,
               b2: Tuple[float, float, float, Tuple[float, float, float]] = (-0.002, -0.004, -0.0001, (-0.002,) * 3),
               b3: Tuple[float, float] = (-0.005, 0.005)) -> Dict[str, str]:
    """Verdicts of ``tool.predictions`` on synthetic values (the same value at every seed)."""
    seed_block = {"groups": {"sparse": {"r_median": a1}, "medium": {"r_median": a2}, "dense": {"r_median": a3}},
                  "table": {"mean_abs_ratio": a4, "user_bias_max_abs_delta": 0.0, "global_bias_abs_delta": 0.0}}
    block_a = {"per_seed": {str(s): seed_block for s in SEEDS}, "mean_over_seeds": seed_block}
    d_bar, low, high, d_seed = b2
    comparisons = {
        "S3_test": {"dense": {"mean_diff_ndcg": d_bar, "ci95_bind_low": low, "ci95_bind_high": high,
                              "d_seed42": d_seed[0], "d_seed43": d_seed[1], "d_seed44": d_seed[2]}},
        "S2_test": {"all": {"mean_diff_ndcg": (b3[0] + b3[1]) / 2, "ci95_bind_low": b3[0], "ci95_bind_high": b3[1]}}}
    return {name: row["verdict"] for name, row in tool.predictions(block_a, comparisons, "iii").items()}


@pytest.mark.parametrize("name,kwargs,verdict", [
    ("A1", {"a1": 0.1799}, "true"), ("A1", {"a1": 0.18}, "indistinguishable"), ("A1", {"a1": 0.22}, "indistinguishable"),
    ("A1", {"a1": 0.2201}, "false"),
    ("A2", {"a2": 0.12}, "true"), ("A2", {"a2": 0.58}, "true"), ("A2", {"a2": 0.1199}, "indistinguishable"),
    ("A2", {"a2": 0.5801}, "indistinguishable"), ("A2", {"a2": 0.08}, "indistinguishable"),
    ("A2", {"a2": 0.62}, "indistinguishable"), ("A2", {"a2": 0.0799}, "false"), ("A2", {"a2": 0.6201}, "false"),
    ("A3", {"a3": 0.5201}, "true"), ("A3", {"a3": 0.52}, "indistinguishable"), ("A3", {"a3": 0.48}, "indistinguishable"),
    ("A3", {"a3": 0.4799}, "false"),
    ("A4", {"a4": 1.2001}, "true"), ("A4", {"a4": 1.2}, "indistinguishable"), ("A4", {"a4": 1.1}, "indistinguishable"),
    ("A4", {"a4": 1.0999}, "false"),
    ("B2", {"b2": (-0.002, -0.004, -0.0001, (-0.002, -0.002, -0.002))}, "true"),
    ("B2", {"b2": (-0.001, -0.004, -0.0001, (-0.002, -0.002, -0.002))}, "indistinguishable"),   # d-bar = -0.001
    ("B2", {"b2": (-0.002, -0.004, 0.0, (-0.002, -0.002, -0.002))}, "indistinguishable"),       # U = 0
    ("B2", {"b2": (-0.002, -0.004, -0.0001, (-0.002, -0.002, 0.0))}, "indistinguishable"),      # one D_S = 0
    ("B2", {"b2": (0.0, -0.001, 0.001, (0.0, 0.0, 0.0))}, "false"),                             # L = -0.001
    ("B2", {"b2": (0.0, -0.0011, 0.001, (0.0, 0.0, 0.0))}, "indistinguishable"),
    ("B3", {"b3": (-0.0099, 0.0099)}, "true"), ("B3", {"b3": (-0.01, 0.005)}, "indistinguishable"),
    ("B3", {"b3": (-0.005, 0.01)}, "indistinguishable"), ("B3", {"b3": (-0.02, -0.01)}, "false"),
    ("B3", {"b3": (0.01, 0.02)}, "false"), ("B3", {"b3": (-0.02, -0.0099)}, "indistinguishable"),
])
def test_f_the_prediction_rules_at_their_boundaries(name: str, kwargs: Dict[str, Any], verdict: str) -> None:
    """[m11] A1-A4, B2 and B3 at and next to every registered threshold."""
    assert _predicted(**kwargs)[name] == verdict


def test_f_the_same_side_of_the_central_threshold() -> None:
    seed_values = {42: 0.19, 43: 0.21, 44: 0.19}
    seed_blocks = {str(s): {"groups": {"sparse": {"r_median": v}, "medium": {"r_median": 0.3},
                                       "dense": {"r_median": 0.6}},
                            "table": {"mean_abs_ratio": 1.3, "user_bias_max_abs_delta": 0.0,
                                      "global_bias_abs_delta": 0.0}} for s, v in seed_values.items()}
    block_a = {"per_seed": seed_blocks, "mean_over_seeds": seed_blocks["42"]}
    comparisons = {"S3_test": {"dense": {}}, "S2_test": {"all": {}}}
    out = tool.predictions(block_a, comparisons, "iii")
    assert out["A1"]["same_side_of_central_threshold"] is False and out["A2"]["same_side_of_central_threshold"] is True
    assert out["A1"]["sides"] == ["below", "above", "below"]


# ---------------------------------------------------------------------------
# (g) an existing output is never overwritten
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ANALYSIS.json", "PER_USER.csv.gz"])
def test_g_the_tool_refuses_when_an_output_file_exists(base: Path, tmp_path: Path, name: str, monkeypatch,
                                                       capsys) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_text("kept")
    with pytest.raises(tool.Refused):
        _config(base, out=out)
    monkeypatch.setattr(tool, "_registered_out", lambda: out.resolve())    # the command line writes only there
    code = tool.main(["analyse", "--runs-dir", str(base / "runs"), "--states-root", str(base / "archive"),
                      "--out", str(out)])
    assert code == 2 and "never overwritten" in capsys.readouterr().err
    assert (out / name).read_text() == "kept"
    with pytest.raises(tool.Refused):
        tool.write_outputs(out, {}, pd.DataFrame({"a": [1]}))
    assert (out / name).read_text() == "kept"


# ---------------------------------------------------------------------------
# (h) the statistics go through v2_final.paired_quantities
# ---------------------------------------------------------------------------


def _ranks(n: int, seed: int) -> Dict[int, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {s: {key: rng.integers(1, 21, n).astype(np.int64) for key, _, _ in tool.SCORED} for s in SEEDS}


def test_h_every_comparison_is_paired_quantities_of_x_against_own(base: Path, monkeypatch) -> None:
    groups = np.asarray(load_bundle_v2(base / "bundle", expected_contract=None).split.user_group).astype(str)
    ranks = _ranks(groups.size, 1)
    calls: List[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = []

    def fake(a: Dict[str, np.ndarray], x: Dict[str, np.ndarray]) -> Dict[str, Any]:
        calls.append((a, x))
        d = v2_final._seed_mean(a["ndcg10"]) - v2_final._seed_mean(x["ndcg10"])
        return {"mean_diff_ndcg": 0.5, "ci95_bind_low": 0.2, "ci95_bind_high": 0.8, "d_seed42": 0.5, "d_seed43": 0.4,
                "d_seed44": 0.6, "n_nonzero": int((d != 0).sum()), "marker": "fake"}

    monkeypatch.setattr(v2_final, "paired_quantities", fake)
    stats = tool.block_b_statistics(ranks, groups)
    assert len(calls) == 16

    def metric(values: np.ndarray, name: str) -> np.ndarray:
        if name == "ndcg10":
            return np.asarray([ndcg_at_k(int(r)) for r in values])
        if name == "hr10":
            return (values <= 10).astype(np.float64)
        return 1.0 / values.astype(np.float64)

    expected = [(variant, target, scope) for _, variant, target in tool.COMPARISONS for scope in tool.SCOPES]
    for (a, x), (variant, target, scope) in zip(calls, expected):    # [m11] a = X, x = OWN on all 16 calls
        mask = np.ones(groups.size, dtype=bool) if scope == "all" else groups == scope
        assert set(a) == set(x) == {"ndcg10", "hr10", "mrr"}
        for name in ("ndcg10", "hr10", "mrr"):
            want_a = np.stack([metric(ranks[s][f"{variant}_{target}"], name)[mask] for s in SEEDS])
            want_x = np.stack([metric(ranks[s][f"own_{target}"], name)[mask] for s in SEEDS])
            assert a[name].shape == (3, int(mask.sum()))
            assert np.array_equal(a[name], want_a), (variant, target, scope, name)
            assert np.array_equal(x[name], want_x), (variant, target, scope, name)
    assert all(stats["comparisons"][name][scope]["marker"] == "fake" for name, _, _ in tool.COMPARISONS
               for scope in tool.SCOPES)
    assert tool.reporting(stats["comparisons"], stats["means"])["case"] == "ii-"


def test_h_the_counts_are_the_tools_and_must_match_n_nonzero(base: Path, monkeypatch) -> None:
    groups = np.asarray(load_bundle_v2(base / "bundle", expected_contract=None).split.user_group).astype(str)
    ranks = _ranks(groups.size, 2)
    stats = tool.block_b_statistics(ranks, groups)
    d = v2_final._seed_mean(np.stack([[ndcg_at_k(int(r)) for r in ranks[s]["s2_test"]] for s in SEEDS])) \
        - v2_final._seed_mean(np.stack([[ndcg_at_k(int(r)) for r in ranks[s]["own_test"]] for s in SEEDS]))
    counts = stats["counts"]["S2_test"]["all"]
    assert (counts["up"], counts["tied"], counts["down"]) == (int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()))
    assert counts["n_nonzero"] == counts["up"] + counts["down"]
    real = v2_final.paired_quantities
    monkeypatch.setattr(v2_final, "paired_quantities", lambda a, x: {**real(a, x), "n_nonzero": 7919})
    with pytest.raises(tool.CheckFailed) as failed:
        tool.block_b_statistics(ranks, groups)
    assert failed.value.check == "counts"
    # [m5] the message names the comparison only: no n_nonzero, no count (Block B numbers)
    first = stats["counts"]["S1_test"]["all"]
    assert str(failed.value) == "counts: S1_test all: n_nonzero of paired_quantities is not up + down"
    assert "7919" not in str(failed.value) and str(first["up"] + first["down"]) not in str(failed.value)


# ---------------------------------------------------------------------------
# (i) preconditions refuse before any state is read
# ---------------------------------------------------------------------------


def test_i_a_wrong_machine_is_refused_before_any_state_is_read(base: Path, tmp_path: Path, monkeypatch) -> None:
    def no_read(*args, **kwargs):
        raise AssertionError("a state was read before the preconditions")

    monkeypatch.setattr(tool, "_load_state", no_read)
    monkeypatch.setattr(tool, "locate_inputs", no_read)
    for change in ({"hostname": "bes-aimachine-02-not-this"}, {"torch_version": "0.0.0"}, {"numpy_version": "0.0"},
                   {"python_version": "2.7.18"}, {"torch_threads": 2}):
        cfg = _config(base, out=tmp_path / "out", preconditions=replace(_here(), **change))
        with pytest.raises(tool.Refused) as refused:
            tool.analyse(cfg)
        assert refused.value.what == "precondition" and list(change)[0] in str(refused.value)
    assert not (tmp_path / "out").exists()


def test_i_the_command_line_uses_the_registered_preconditions(base: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    """[m11] The host name is injected, so the refusal is asserted on every machine (the workstation too)."""
    monkeypatch.setattr(tool, "_load_state", lambda *a, **k: (_ for _ in ()).throw(AssertionError("state read")))
    monkeypatch.setattr(tool, "locate_inputs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("inputs read")))
    monkeypatch.setattr(tool.socket, "gethostname", lambda: "a-machine-that-is-not-the-workstation")
    monkeypatch.setattr(tool, "_registered_out", lambda: (tmp_path / "out").resolve())
    monkeypatch.delenv(tool.BUNDLE_ENV, raising=False)
    for extra in (["--out", str(tmp_path / "out")], ["--limit-users", "200", "--no-write"]):
        code = tool.main(["analyse", "--route", "archive", "--runs-dir", str(base / "runs"), "--states-root",
                          str(base / "archive"), "--threads", "1"] + extra)
        err = capsys.readouterr().err
        assert code == 2 and "REFUSED precondition" in err and "a-machine-that-is-not-the-workstation" in err
        assert "registered 'bes-aimachine-02'" in err
    assert not (tmp_path / "out").exists()


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "-c",
                           "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                          cwd=str(repo), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_i_the_git_preconditions_refuse_changed_or_dirty_code(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "code").mkdir(parents=True)
    (repo / "code" / "a.py").write_text("x = 1\n")
    (repo / "tool.py").write_text("y = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "registered code")
    registered = _git(repo, "rev-parse", "HEAD")
    pre = replace(_here(), code_commit=registered, code_paths=("code",), clean_paths=("code", "tool.py"), repo=repo)
    assert tool.check_preconditions(pre)["git_diff_quiet"] is True
    (repo / "tool.py").write_text("y = 2\n")                               # an uncommitted change of the tool
    with pytest.raises(tool.Refused, match="not clean"):
        tool.check_preconditions(pre)
    _git(repo, "checkout", "--", "tool.py")
    (repo / "code" / "new.py").write_text("")                              # an untracked file
    with pytest.raises(tool.Refused, match="not clean"):
        tool.check_preconditions(pre)
    (repo / "code" / "new.py").unlink()
    (repo / "code" / "a.py").write_text("x = 2\n")
    _git(repo, "commit", "-q", "-am", "changed code")                      # committed, but not the registered code
    with pytest.raises(tool.Refused, match="differs from"):
        tool.check_preconditions(pre)


def test_i_non_registered_preconditions_cannot_target_the_registered_folder(base: Path) -> None:
    registered = _REPO_ROOT / tool.OUT_REL
    before = sorted(p.name for p in registered.iterdir()) if registered.is_dir() else None
    with pytest.raises(tool.Refused, match="registered output folder"):
        _config(base, out=registered)
    after = sorted(p.name for p in registered.iterdir()) if registered.is_dir() else None
    assert before == after


def test_i_the_code_precondition_covers_the_three_statistics_files() -> None:
    """[m7] git diff --quiet 6a87dbd HEAD also on v2_final.py, gate_stats.py, inspect_global_state.py."""
    for rel in ("scripts/thesis/v2_final.py", "scripts/thesis/gate_stats.py", "scripts/thesis/inspect_global_state.py",
                "scripts/foundation/fedrec_foundation", "federated-baseline-cf/federated_baseline_cf"):
        assert rel in tool.Preconditions().code_paths
    assert tool.Preconditions().code_commit == "6a87dbd"


def test_i_the_bundle_variable_is_refused_with_the_registered_settings(base: Path, tmp_path: Path, monkeypatch,
                                                                     capsys) -> None:
    """[m10] FEDREC_FOUNDATION_V2_DATA_DIR would redirect the registered bundle: refused, exit 2, before anything."""
    monkeypatch.setenv(tool.BUNDLE_ENV, str(base / "bundle"))
    monkeypatch.setattr(tool, "locate_inputs", lambda *a, **k: (_ for _ in ()).throw(AssertionError("inputs read")))
    code = tool.main(["analyse", "--route", "archive", "--runs-dir", str(base / "runs"), "--states-root",
                      str(base / "archive"), "--threads", "1", "--limit-users", "200", "--no-write"])
    err = capsys.readouterr().err
    assert code == 2 and "REFUSED precondition" in err and tool.BUNDLE_ENV in err


def test_i_the_loaded_bundle_directory_is_recorded(base: Path, full_run) -> None:
    _, payload = full_run
    assert payload["inputs"]["bundle_dir"] == str((base / "bundle").resolve())                    # [m10]
    assert payload["trust_checks"]["T4"]["population"] == {"users": 30, "heavy_items": 512, "users_heavy": 0,
                                                           "group_sizes": {"sparse": 10, "medium": 10, "dense": 10}}


def test_m1_the_registered_settings_write_only_into_the_registered_folder(base: Path, tmp_path: Path,
                                                                          capsys) -> None:
    """[M1] With the registered settings a full run into any other folder is refused (exit 2)."""
    elsewhere = tmp_path / "elsewhere"
    with pytest.raises(tool.Refused, match="writes only into") as refused:
        tool.AnalyseConfig(runs_dir=base / "runs", states_root=base / "archive", out=elsewhere)
    assert refused.value.what == "arguments"
    code = tool.main(["analyse", "--route", "archive", "--runs-dir", str(base / "runs"), "--states-root",
                      str(base / "archive"), "--threads", "1", "--out", str(elsewhere)])
    assert code == 2 and "writes only into" in capsys.readouterr().err
    assert not elsewhere.exists()
    tool.AnalyseConfig(runs_dir=base / "runs", states_root=base / "archive", limit_users=200, no_write=True)
    registered_out = _REPO_ROOT / tool.OUT_REL
    if any((registered_out / name).exists() for name in ("ANALYSIS.json", "PER_USER.csv.gz")):
        # after the registered run of 2026-12-22 the folder holds its outputs: they are never overwritten
        with pytest.raises(tool.Refused, match="never overwritten") as kept:
            tool.AnalyseConfig(runs_dir=base / "runs", states_root=base / "archive", out=registered_out)
        assert kept.value.what == "outputs"
    else:
        registered = tool.AnalyseConfig(runs_dir=base / "runs", states_root=base / "archive",   # accepted; nothing run
                                        out=registered_out)
        assert registered.registered() is True
    assert tool.AnalyseConfig(runs_dir=base / "runs", states_root=base / "archive", out=tmp_path / "x",
                              preconditions=_here()).registered() is False


@pytest.mark.parametrize("change,words", [
    ({"group_sizes": {"sparse": 11, "medium": 9, "dense": 10}}, "groups"),
    ({"users_heavy": 364}, "more than 512"),
    ({"users_not_in_round_1": 5436}, "not in round 1"),
])
def test_m6_a_population_other_than_the_registered_one_fails_t4(base: Path, tmp_path: Path, monkeypatch,
                                                                change: Dict[str, Any], words: str) -> None:
    """[m6] Users not in round 1, users with more than 512 items, group sizes: a mismatch fails T4 (exit 3)."""
    root = _copy(base, tmp_path)
    _no_block_computation(monkeypatch)
    monkeypatch.setattr(tool, "_load_state", lambda *a, **k: (_ for _ in ()).throw(AssertionError("state read")))
    with pytest.raises(tool.CheckFailed) as failed:
        tool.analyse(_config(root, registration=replace(_registration(root), **change)))
    assert failed.value.check == "T4" and words in str(failed.value)
    assert not (root / "out").exists()


def test_m3_every_state_file_is_read_once_and_loaded_from_the_hashed_bytes(base: Path, monkeypatch) -> None:
    reads: List[str] = []
    real_read, real_load = tool._read_bytes, torch.load

    def counted(path: Path) -> Tuple[bytes, str]:
        reads.append(str(path))
        return real_read(path)

    def from_memory(source, *args, **kwargs):
        assert isinstance(source, io.BytesIO), f"torch.load was given {type(source).__name__}, not the hashed bytes"
        return real_load(source, *args, **kwargs)

    monkeypatch.setattr(tool, "_read_bytes", counted)
    monkeypatch.setattr(tool.torch, "load", from_memory)
    result = tool.analyse(_config(base, out=None, limit_users=3, no_write=True))
    assert sorted(reads) == sorted(set(reads)) and len(reads) == 2 * len(SEEDS)
    for seed in SEEDS:
        for key, record in result["trust_checks"]["T1"][str(seed)]["files"].items():
            assert record["file_sha256"] == record["manifest_line"] == _sha(Path(record["path"]))


def test_m9_an_exception_between_the_two_writes_leaves_no_file(tmp_path: Path, monkeypatch) -> None:
    """[m9] Both files or neither: no published file and no temporary file remain after a failure."""
    frame = pd.DataFrame({"a": [1, 2]})
    real_publish, real_temp = tool._publish, tool._write_temp
    for target, real in (("_publish", real_publish), ("_write_temp", real_temp)):
        for failing_call in (1, 2):
            out = tmp_path / f"{target}{failing_call}"
            out.mkdir()
            calls = {"n": 0}

            def flaky(*args, _real=real, _fail=failing_call, _calls=calls):
                _calls["n"] += 1
                if _calls["n"] == _fail:
                    raise OSError("simulated crash")
                return _real(*args)

            monkeypatch.setattr(tool, target, flaky)
            with pytest.raises(OSError, match="simulated crash"):
                tool.write_outputs(out, {"x": 1}, frame)
            assert sorted(p.name for p in out.iterdir()) == [], (target, failing_call)
            monkeypatch.setattr(tool, target, real)
    out = tmp_path / "ok"
    written = tool.write_outputs(out, {"x": 1}, frame)
    assert sorted(p.name for p in out.iterdir()) == sorted(tool.OUTPUT_FILES) and all(p.is_file() for p in written)


def test_r2_another_archive_folder_is_recorded_as_not_the_run_json_path(base: Path, tmp_path: Path, full_run) -> None:
    """[R2] ARCHIVE_ROOT override: the run is valid but archive_path_matches_run_json is false."""
    _, payload = full_run
    assert all(payload["inputs"][str(s)]["archive_path_matches_run_json"] is True for s in SEEDS)
    root = _copy(base, tmp_path)
    shutil.copytree(root / "archive", root / "elsewhere")
    other = tool.analyse(_config(root, states_root=root / "elsewhere"))
    for seed in SEEDS:
        record = other["inputs"][str(seed)]
        assert record["archive_path_matches_run_json"] is False
        assert record["archive_path_read"] == str((root / "elsewhere" / f"seed{seed}").resolve())


# ---------------------------------------------------------------------------
# the wrapper (m8, R2): clean stop without the archive, no unpushed commit at start
# ---------------------------------------------------------------------------

WRAPPER_REL = ".bug-investigation/run_v2_baseline_user_rows.sh"


def _wrapper_checkout(tmp_path: Path) -> Path:
    """A clone with the files the wrapper checks before it runs any Python, pushed to its upstream."""
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(tmp_path, "clone", "-q", str(remote), str(work))
    files = {WRAPPER_REL: (_REPO_ROOT / WRAPPER_REL).read_text(), tool.TOOL_REL: "# placeholder\n",
             f"{tool.OUT_REL}/README.md": "registration\n", f"{tool.OUT_REL}/RESULT.md": "template\n"}
    files.update({f"results/federated_v2/final_runs/runs/baseline/seed{s}/RUN.json": "{}\n" for s in SEEDS})
    for rel, text in files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(text)
    _git(work, "add", "-A")
    _git(work, "commit", "-q", "-m", "registration, tool, wrapper")
    _git(work, "push", "-q", "-u", "origin", "HEAD")
    return work


def _archive_root(tmp_path: Path) -> Path:
    root = tmp_path / "hdd"
    for seed in SEEDS:
        (root / "federated_v2" / "final_runs" / "baseline" / f"seed{seed}").mkdir(parents=True)
        (root / "federated_v2" / "final_runs" / "baseline" / f"seed{seed}" / "MANIFEST.sha256").write_text("")
    return root


def _run_wrapper(work: Path, archive_root: Path) -> "subprocess.CompletedProcess[str]":
    env = dict(os.environ, ARCHIVE_ROOT=str(archive_root))
    return subprocess.run(["bash", WRAPPER_REL], cwd=str(work), env=env, capture_output=True, text=True, timeout=300)


def test_m8_the_wrapper_stops_cleanly_when_the_archive_is_absent(tmp_path: Path) -> None:
    work = _wrapper_checkout(tmp_path)
    root = tmp_path / "not-mounted"
    done = _run_wrapper(work, root)
    assert done.returncode == 1 and "is absent" in done.stderr and "archive" in done.stderr
    # [R2] the root it uses and the override note are printed before the stop
    assert f"ARCHIVE_ROOT={root}; the three items are read from {root}/federated_v2/final_runs/baseline" in done.stdout
    assert "NOTE: ARCHIVE_ROOT overrides /mnt/nfs-data/vinh_dataset/movie-rec" in done.stdout
    assert _git(work, "status", "--porcelain") == ""


def test_m8_the_wrapper_refuses_to_start_with_unpushed_commits(tmp_path: Path) -> None:
    work = _wrapper_checkout(tmp_path)
    archive = _archive_root(tmp_path)
    _git(work, "commit", "-q", "--allow-empty", "-m", "a local commit that is not on the upstream")
    done = _run_wrapper(work, archive)
    assert done.returncode == 1 and "not on its upstream" in done.stderr, done.stderr
    _git(work, "push", "-q")
    done = _run_wrapper(work, archive)                     # now it passes that check and stops at the empty manifests
    assert done.returncode == 1 and "not on its upstream" not in done.stderr and "sha256sum -c failed" in done.stderr
    assert "torch threads: default" in done.stdout and "resolved" in done.stdout
    _git(work, "branch", "-q", "--unset-upstream")
    done = _run_wrapper(work, archive)
    assert done.returncode == 1 and "no upstream" in done.stderr


def test_i_committed_inputs_are_required_by_the_registered_preconditions(base: Path, tmp_path: Path) -> None:
    cfg = _config(base, out=tmp_path / "out", preconditions=replace(_here(), committed_inputs=True))
    with pytest.raises(tool.Refused, match="git checkout|not committed"):
        tool.analyse(cfg)


# ---------------------------------------------------------------------------
# the probe and the command-line arguments
# ---------------------------------------------------------------------------


def test_the_probe_scores_own_only_prints_pass_and_timing_and_writes_nothing(
        base: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    _no_block_computation(monkeypatch)
    before = sorted(p.relative_to(base).as_posix() for p in base.rglob("*"))
    result = tool.analyse(_config(base, out=None, limit_users=5, no_write=True))
    assert result["probe"] is True and result["trust_checks"]["T3"]["users_scored"] == 5
    printed = capsys.readouterr().out.splitlines()
    assert all(("PASS" in line or "timing" in line) for line in printed), printed
    assert sorted(p.relative_to(base).as_posix() for p in base.rglob("*")) == before


@pytest.mark.parametrize("args,message", [
    (["--limit-users", "5"], "go together"),
    (["--no-write"], "go together"),
    (["--limit-users", "5", "--no-write", "--out", "X"], "writes nothing"),
    ([], "--out is required"),
    (["--states-dir", "42=/tmp/x", "--out", "X"], "reexecution only"),
    (["--route", "reexecution", "--out", "X"], "at least one --states-dir"),
    (["--route", "reexecution", "--states-dir", "41=/tmp/x", "--out", "X"], "seeds [41]"),
    (["--route", "reexecution", "--states-dir", "42", "--out", "X"], "SEED=DIR"),
])
def test_the_command_line_refuses_inconsistent_arguments(base: Path, tmp_path: Path, args: List[str], message: str,
                                                         capsys) -> None:
    args = [str(tmp_path / "out") if a == "X" else a for a in args]
    code = tool.main(["analyse", "--runs-dir", str(base / "runs"), "--states-root", str(base / "archive")] + args)
    assert code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
