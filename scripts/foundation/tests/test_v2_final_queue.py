"""The queue runner of the registered final runs (``scripts/thesis/v2_final_queue.py``) and its wrapper.

README ``results/federated_v2/final_runs/README.md`` section 14.1: P3 (the wrapper ``run_v2_final_runs.sh`` and
the queue it starts, section 14.5) and P6 (the archive step). Fake ``flwr``, lean and gate commands in throwaway
git repositories with a bare ``origin``; the fakes print test-like strings to their own output so that a leak to
the terminal would be seen. Two slow tests (skipped with ``FEDREC_SKIP_SLOW=1``) run a real two-round Flower
simulation and a real lean run on a synthetic bundle, and a real Flower run that times out.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from fedrec_foundation.v2.testing import publish_synthetic_bundle  # noqa: E402
from thesis import v2_final, v2_final_queue as q  # noqa: E402

CONFIGURATIONS = ("baseline", "personalized", "pfedrec", "adaptive_sum", "adaptive_module")
METHOD = {"baseline": "baseline", "personalized": "personalized", "pfedrec": "pfedrec",
          "adaptive_sum": "adaptive", "adaptive_module": "adaptive"}
SEEDS = (42, 43, 44)
F = "results/federated_v2/final_runs"
RUNS_REL = f"{F}/runs"
PLAN_REL = f"{F}/PLAN.json"
README_REL = f"{F}/README.md"
SELECTED_REL = "results/federated_v2/tuning_seed7/runs/SELECTED.json"
USERS = 8
LEAKS = ("test_ndcg10", "test_hr10", "test NDCG")
README_TEXT = ("# registration v1.1\n\n## 5. Chấm điểm\nrules of sections 5-9\n\n## 10. Chẩn đoán\n\n"
               "## 15. Nhật ký thay đổi\n\n| 2026-12-15 | 1.1 | registered |\n")
SLOW = pytest.mark.skipif(os.environ.get("FEDREC_SKIP_SLOW") == "1",
                          reason="real Flower simulations (about a minute); skipped with FEDREC_SKIP_SLOW=1")

# ---------------------------------------------------------------------------
# fake flwr / lean / gate (one stdlib-only script, three modes)
# ---------------------------------------------------------------------------

FAKE_TOOLS = r'''
import json, math, os, random, re, signal, socket, subprocess, sys, time
from pathlib import Path

USERS = int(os.environ.get("FAKE_USERS", "8"))
RUN_ENV = os.environ.get("FAKE_RUN_ENV", "")
GROUPS = ("sparse", "medium", "dense")


def counter(kind, label):
    folder = Path(os.environ["FAKE_STATE"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (kind + "__" + label.replace("/", "_") + ".count")
    n = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(n))
    return n


def behaviour(kind, label, n):
    path = os.environ.get("FAKE_BEHAVIOUR", "")
    spec = json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    sequence = spec.get(label, {}).get(kind) or ["ok"]
    return sequence[min(n, len(sequence)) - 1]


def number(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def code_head():
    """HEAD of the checkout the code runs from (first PYTHONPATH entry is <code root>/scripts/foundation)."""
    root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).parent.parent
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def metrics(rank):
    hit = 1.0 if rank <= 10 else 0.0
    return hit, (1.0 / math.log2(rank + 1) if rank <= 10 else 0.0)


def write_run(out, method, seed, transport, status, hparams, run_id, variant):
    rng = random.Random("%s-%s" % (method, seed))
    ranks = [(rng.randint(1, 100), rng.randint(1, 100)) for _ in range(USERS)]
    if variant:
        ranks[0] = (ranks[0][0], ranks[0][1] % 100 + 1)
    ok = status == "ok"
    lines = ["user_idx,user_group,valid_rank,valid_hr10,valid_ndcg10,test_rank,test_hr10,test_ndcg10"]
    for u, (valid, test) in enumerate(ranks):
        vh, vn = metrics(valid)
        th, tn = metrics(test)
        lines.append("%d,%s,%d,%r,%r,%d,%r,%r" % (u, GROUPS[u % 3], valid, vh, vn, test, th, tn))
    summary = {"overall": {"valid_ndcg10": 0.31, "valid_hr10": 0.5, "test_ndcg10": 0.29, "test_hr10": 0.45}}
    payload = {
        "status": status, "failed_round": None if ok else 2, "failure": None, "method": method,
        "config": {"method": method, "run_seed": seed, "num_rounds": 3, "targets": "both", "hparams": hparams,
                   "weight_policy": "uniform" if method == "pfedrec" else "num_positives",
                   "save_states": "all" if transport == "flower" else "none", "transport": transport,
                   "run_id": run_id},
        "bundle_contract": "synthetic",
        "environment": {"torch_threads": 1,
                        "hostname": "another-host" if RUN_ENV == "otherhost" else socket.gethostname(),
                        "git_commit": "0" * 40 if RUN_ENV == "oldcommit" else code_head(),
                        "git_dirty": RUN_ENV == "dirty", "source_sha256": "s" + method,
                        "torch_version": "t", "numpy_version": "n", "python_version": "p"},
        "final_global_sha256": "g%s%s" % (method, seed), "final_server_state_sha256": "s",
        "selected_clients_per_round": [list(range(USERS)) for _ in range(3)],
        "train_loss_per_round": [0.7, 0.6, 0.5],
        "in_loop": [{"round": 3, "n": USERS, "valid_ndcg10": 0.3, "test_ndcg10": 0.2}],
        "summary": summary if ok else None, "never_sampled_users": [], "nonfinite_users": [] if ok else [1],
        "warnings": [], "wall_clock_seconds": 1.0,
    }
    if ok:
        (out / "per_user.csv").write_text("\n".join(lines) + "\n")
        (out / "per_user.csv.meta.json").write_text(json.dumps({"bundle_contract": "synthetic"}))
    (out / "results.json").write_text(json.dumps(payload, indent=2))


def hang():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    subprocess.Popen([sys.executable, "-c",
                      "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"])
    subprocess.Popen([sys.executable, "-c", "import os, time; os.setsid(); time.sleep(600)"])
    time.sleep(600)


def flwr(argv):
    config = argv[argv.index("--run-config") + 1]
    pairs = dict(re.findall(r'(\S+?)=("[^"]*"|\S+)', config))

    def value(key):
        text = pairs[key]
        return text[1:-1] if text.startswith('"') else number(text)

    method, seed, label = value("method"), value("run-seed"), value("run-label")
    hparams = {k: number(v) for k, v in (p.split("=", 1) for p in value("hparams").split())}
    what = behaviour("flower", label, counter("flower", label))
    print("[v2] fake flower: test_ndcg10 0.1234 | test NDCG@10 0.1234 | test_hr10 0.5000", flush=True)
    if what == "crash":
        sys.exit(1)
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + os.urandom(3).hex()
    out = Path(os.environ["FEDREC_V2_RESULTS_DIR"]) / method / run_id
    out.mkdir(parents=True)
    private = Path(os.environ["FEDREC_V2_PRIVATE_DIR"]) / run_id
    private.mkdir(parents=True, exist_ok=True)
    for round_num in range(1, (2 if what == "abort2" else 1) + 1):
        (out / ("global_state_round_%03d.pt" % round_num)).write_bytes(os.urandom(64))
        (out / ("server_state_round_%03d.npz" % round_num)).write_bytes(os.urandom(32))
    for user in range(USERS if not what.startswith("abort") else USERS // 2):
        (private / ("user_%d.pt" % user)).write_bytes(os.urandom(48))
    if what.startswith("abort"):
        sys.exit(0)                      # flwr run exits 0 even when the app failed
    if what == "touch":                  # someone edits a bound path while the run goes on
        repo = Path(os.environ["FEDREC_V2_RESULTS_DIR"]).parents[6]
        with open(repo / "federated-v2" / "federated_v2" / "app.py", "a") as handle:
            handle.write("# edited during the queue\n")
    if what == "hang":
        hang()
    write_run(out, method, seed, "flower", "ok" if what in ("ok", "touch") else "invalid_nonfinite", hparams, run_id,
              False)
    sys.exit(0)


def lean(argv):
    out = Path(argv[argv.index("--out") + 1])
    method, seed = argv[argv.index("--method") + 1], int(argv[argv.index("--seed") + 1])
    sets = [argv[i + 1] for i, a in enumerate(argv) if a == "--set"]
    hparams = {k: number(v) for k, v in (p.split("=", 1) for p in sets)}
    label = "final_runs/%s/%s" % (out.parent.parent.name, out.parent.name)
    what = behaviour("lean", label, counter("lean", label))
    print("[lean_run] fake: test NDCG@10 0.4321 HR@10 0.5000 | test_ndcg10 | test_hr10", flush=True)
    if (out / "results.json").exists():
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    if what == "abort":
        (out / "partial.txt").write_text("cut off")
        sys.exit(1)
    if what == "abortcsv":               # killed between per_user.csv and results.json
        (out / "per_user.csv").write_text("user_idx,test_ndcg10\n0,0.5\n")
        sys.exit(1)
    if what == "hang":
        time.sleep(600)
    status = "invalid_nonfinite" if what == "invalid" else "ok"
    write_run(out, method, seed, "in_process", status, hparams, "", what == "differ")
    sys.exit(0 if status == "ok" else 3)


def gate(argv):
    out = Path(argv[argv.index("--out") + 1])
    if out.exists() and any(out.iterdir()):
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)
    counter("gate", out.name)
    methods = ["baseline", "personalized", "pfedrec", "adaptive"]
    if "--methods" in argv:
        methods = [argv[argv.index("--methods") + 1]]
    sets = [argv[i + 1] for i, a in enumerate(argv) if a == "--set"]
    flower = [argv[i + 1] for i, a in enumerate(argv) if a == "--flower-config"]
    aggregation = argv[argv.index("--item-aggregation") + 1] if "--item-aggregation" in argv else "mean"
    mode, target = os.environ.get("FAKE_GATE_MODE", ""), os.environ.get("FAKE_GATE_TARGET", "")
    if out.name == target and mode == "nofile":
        sys.exit(0)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    host = os.environ.get("FAKE_GATE_HOST") if out.name == target and os.environ.get("FAKE_GATE_HOST") \
        else socket.gethostname()
    if out.name == target and mode == "settings":
        sets = sets + ["lr=9"]
    reports = {}
    for method in methods:
        for directory in (out / "lean" / method, out / "flower" / method / "20261216-000000-abcdef"):
            directory.mkdir(parents=True)
            flower_side = directory.parent.name == method and directory.parent.parent.name == "flower"
            saves = "all" if flower_side and any('save-states="all"' in f for f in flower) else "none"
            if out.name == target and mode == "nosave" and flower_side:
                saves = "none"
            if out.name == target and mode == "leansave" and not flower_side:
                saves = "all"
            result = {"status": "ok", "config": {"targets": "valid", "method": method, "save_states": saves},
                      "environment": {"hostname": host, "git_commit": commit,
                                      "git_dirty": out.name == target and mode == "dirty"},
                      "summary": {"overall": {"valid_ndcg10": 0.3}}}
            if out.name == target and mode == "testkey":
                result["summary"]["overall"]["test_ndcg10"] = 0.2
            (directory / "results.json").write_text(json.dumps(result))
            (directory / "per_user.csv").write_text("user_idx\n0\n")
        reports[method] = {"identical": not (out.name == target and mode == "fail"),
                           "users_trained_more_than_once": 3 if out.name == target and mode == "repeats" else 12}
    passed = all(r["identical"] for r in reports.values()) and not (out.name == target and mode == "passedfalse")
    settings = {"methods": methods, "rounds": 3, "fraction_train": 0.02, "seed": 38, "min_repeats": 5,
                "item_aggregation": aggregation, "set": sets, "flower_config": flower, "out": str(out)}
    (out / "GATE.json").write_text(json.dumps({"settings": settings, "methods": reports, "passed": passed}))
    print("[gate] fake gate", out.name, "PASSED" if passed else "NOT PASSED", flush=True)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    if sys.argv[1] == "-m":              # the registered lean command, run through the fake interpreter
        lean(sys.argv[3:])
    {"flwr": flwr, "lean": lean, "gate": gate}[sys.argv[1]](sys.argv[2:])
'''


def _git(repo: Path, *args: str, check: bool = True) -> str:
    done = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True)
    if check:
        assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _commit_paths(repo: Path, message: str, *paths: str) -> str:
    """Commit only ``paths`` (what a commit made on the laptop and pulled here holds)."""
    _git(repo, "add", "--", *paths)
    _git(repo, "commit", "-q", "-m", message, "--", *paths)
    return _git(repo, "rev-parse", "HEAD")


def _entry(index: int, configuration: str, seed: int, timeout: int) -> Dict[str, Any]:
    method = METHOD[configuration]
    rel = f"{RUNS_REL}/{configuration}/seed{seed}"
    settings = {"local_epochs": 1, "lr": 0.01}
    return {
        "index": index, "configuration": configuration, "method": method, "seed": seed, "item_aggregation": "mean",
        "settings": settings, "hparams": "local_epochs=1 lr=0.01",
        "flags": {"edge": "interior", "axes": {}, "above_itempop": True},
        "flower_run_config": v2_final.flower_run_config(configuration, seed, "mean", "local_epochs=1 lr=0.01"),
        "lean_command": v2_final.lean_command(configuration, seed, "mean", settings),
        "results_dir": rel, "tuning_wall_clock_seconds": 1.0, "expected_minutes": 0.5, "timeout_seconds": timeout,
        "tuning_point": "p", "difference_to_itempop": None, "tuning_hparams": {"local_epochs": "1", "lr": "0.01"},
    }


def _plan_runs(timeout: int = 60) -> List[Dict[str, Any]]:
    order = [(c, s) for s in SEEDS for c in CONFIGURATIONS]
    return [_entry(i + 1, c, s, timeout) for i, (c, s) in enumerate(order)]


def _make_repo(root: Path, runs: Optional[List[Dict[str, Any]]] = None, timeout: int = 60) -> Dict[str, Any]:
    """A results repository with every bound path, the registration, the tuning table and a committed PLAN.json."""
    root.mkdir(parents=True, exist_ok=True)
    fake = root / "fake_tools.py"
    fake.write_text(FAKE_TOOLS)
    flwr = root / "fake_flwr"
    flwr.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" flwr "$@"\n')
    flwr.chmod(0o755)
    python = root / "fake_python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    python.chmod(0o755)
    origin, repo = root / "origin.git", root / "repo"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/main"], cwd=str(repo), check=True)
    for key, value in (("user.name", "test"), ("user.email", "test@example.org"), ("commit.gpgsign", "false"),
                       ("core.hooksPath", "/dev/null")):
        _git(repo, "config", key, value)
    (repo / ".gitignore").write_text(".private_state/\n*.pt\nwandb/\n__pycache__/\n")
    for rel in q.CODE_PATHS:
        (repo / rel).mkdir(parents=True, exist_ok=True)
        (repo / rel / "code.py").write_text(f"# {rel}\n")
    files = ["federated-v2/federated_v2/app.py"] + [rel for rel in q.BOUND_PATHS
                                                     if rel not in q.CODE_PATHS and rel not in ("federated-v2", q.PLAN_REL)]
    for rel in files:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(f"# {rel}\n")
    tuning = _commit_all(repo, "code of the tuning")
    (repo / README_REL).parent.mkdir(parents=True, exist_ok=True)
    (repo / README_REL).write_text(README_TEXT)
    reg = _commit_all(repo, "registration")
    (repo / SELECTED_REL).parent.mkdir(parents=True, exist_ok=True)
    (repo / SELECTED_REL).write_text("{}\n")
    s_add = _commit_all(repo, "tuning table")
    rules = hashlib.sha256(v2_final.readme_rules(README_TEXT).encode("utf-8")).hexdigest()
    plan = {"registration_commit": reg, "readme_rules_sha256": rules, "selected_added_commit": s_add,
            "runs": runs or _plan_runs(timeout)}
    (repo / PLAN_REL).write_text(json.dumps(plan, indent=2) + "\n")
    plan_commit = _commit_all(repo, "plan")
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "-u", "origin", "main")
    for name in ("hdd", "state", "nvme"):
        (root / name).mkdir(exist_ok=True)
    return {"root": root, "repo": repo, "origin": origin, "fake": fake, "flwr": flwr, "python": python,
            "tuning": tuning, "reg": reg,
            "s_add": s_add, "plan_commit": plan_commit, "plan": plan, "hdd": root / "hdd", "state": root / "state",
            "nvme": root / "nvme"}


@pytest.fixture(autouse=True)
def quiet(tmp_path: Path, monkeypatch) -> List[float]:
    """No 30-minute waits, a W&B key, no Ray cluster of this machine in the way; returns the waits asked for."""
    waits: List[float] = []
    monkeypatch.setattr(q, "_sleep", waits.append)
    monkeypatch.setattr(q, "_wandb_key_present", lambda: True)
    monkeypatch.setattr(q, "_ray_cluster_file", lambda: tmp_path / "no-ray" / "ray_current_cluster")
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.delenv("FAKE_RUN_ENV", raising=False)
    return waits


@pytest.fixture
def info(tmp_path: Path, monkeypatch) -> Dict[str, Any]:
    made = _make_repo(tmp_path / "q")
    monkeypatch.setenv("FAKE_STATE", str(made["state"]))
    monkeypatch.setenv("FAKE_USERS", str(USERS))
    monkeypatch.delenv("FAKE_BEHAVIOUR", raising=False)
    monkeypatch.delenv("FAKE_GATE_MODE", raising=False)
    monkeypatch.delenv("FAKE_GATE_TARGET", raising=False)
    monkeypatch.delenv("FAKE_GATE_HOST", raising=False)
    return made


def _args(info: Dict[str, Any], *extra: str) -> List[str]:
    return ["run", "--repo", str(info["repo"]), "--archive-root", str(info["hdd"]),
            "--private-root", str(info["nvme"]), "--flwr", str(info["flwr"]), "--python", str(info["python"]),
            "--tuning-commit", info["tuning"], "--gate-command", f"{sys.executable} {info['fake']} gate",
            "--expected-users", str(USERS), "--poll-seconds", "0.05", "--kill-grace-seconds", "1", *extra]


def _behave(info: Dict[str, Any], monkeypatch, spec: Dict[str, Dict[str, List[str]]]) -> None:
    path = info["root"] / "behaviour.json"
    path.write_text(json.dumps(spec))
    monkeypatch.setenv("FAKE_BEHAVIOUR", str(path))


def _count(info: Dict[str, Any], kind: str, label: str) -> int:
    path = info["state"] / (kind + "__" + label.replace("/", "_") + ".count")
    return int(path.read_text()) if path.exists() else 0


def _run(info: Dict[str, Any], capfd, *extra: str) -> Any:
    code = q.main(_args(info, *extra))
    out, err = capfd.readouterr()
    return code, out + err


def _item(info: Dict[str, Any], configuration: str = "baseline", seed: int = 42) -> Path:
    return info["repo"] / RUNS_REL / configuration / f"seed{seed}"


def _run_json(info: Dict[str, Any], configuration: str = "baseline", seed: int = 42) -> Dict[str, Any]:
    return json.loads((_item(info, configuration, seed) / "RUN.json").read_text())


def _label(configuration: str = "baseline", seed: int = 42) -> str:
    return f"final_runs/{configuration}/seed{seed}"


def _analyse_accepts(info: Dict[str, Any], configuration: str = "baseline", seed: int = 42) -> v2_final.Item:
    """The registered analysis reads the wrapper's RUN.json and agrees with the files (K6, K12)."""
    entry = next(r for r in info["plan"]["runs"] if r["configuration"] == configuration and r["seed"] == seed)
    run = _run_json(info, configuration, seed)
    item = v2_final.Item(entry=entry, directory=_item(info, configuration, seed), run=run)
    v2_final._resolve_outcome(item, 5)
    return item


def _commits(repo: Path, since: str) -> List[List[str]]:
    """The files of every commit after ``since`` (oldest first)."""
    hashes = _git(repo, "rev-list", "--reverse", f"{since}..HEAD").split()
    return [_git(repo, "show", "--name-only", "--format=", h).split() for h in hashes]


def _no_leak(text: str) -> None:
    for word in LEAKS:
        assert word not in text, f"the terminal shows {word!r}"


# ---------------------------------------------------------------------------
# the decision of README section 3 (pure function)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flower, lean, nf, nl, letter, action", [
    (None, None, 0, 0, None, "run_both"),
    (None, "ok", 0, 1, None, "run_flower"),
    ("ok", None, 1, 0, None, "run_lean"),
    ("ok", "ok", 1, 1, "a", "crosscheck"),
    (None, "invalid_nonfinite", 1, 1, "b", "final"),
    ("invalid_nonfinite", "invalid_nonfinite", 1, 1, "b", "final"),
    (None, "invalid_nonfinite", 3, 1, "b", "final"),
    ("ok", "invalid_nonfinite", 1, 1, "d", "stop"),
    ("invalid_nonfinite", "ok", 1, 1, "d", "stop"),
    (None, "ok", 1, 1, "c", "run_flower"),
    (None, "ok", 2, 1, "c", "run_flower"),
    (None, "ok", 3, 1, "c", "substitute"),
    ("ok", None, 1, 1, "e", "run_lean"),
    ("invalid_nonfinite", None, 1, 2, "e", "run_lean"),
    ("ok", None, 1, 3, "e", "stop"),
    (None, None, 1, 1, "f", "run_both"),
    (None, None, 2, 2, "f", "run_both"),
    (None, None, 3, 2, "f", "run_lean"),
    (None, None, 2, 3, "f", "stop"),
    (None, None, 3, 3, "f", "stop"),
    ("weird", "ok", 1, 1, "d", "stop"),
    ("ok", "weird", 1, 1, "d", "stop"),
    ("unreadable", None, 1, 1, "d", "stop"),
    (None, "unreadable", 1, 1, "d", "stop"),
])
def test_the_decision_follows_the_registered_table(flower, lean, nf, nl, letter, action) -> None:
    decision = q.decide_item(flower, lean, nf, nl)
    assert (decision.letter, decision.action) == (letter, action)


def test_the_attempt_limit_is_the_registered_three() -> None:
    assert q.MAX_ATTEMPTS == 3 == v2_final.MAX_ATTEMPTS
    assert q.decide_item(None, "ok", 2, 1).action == "run_flower"
    assert q.decide_item(None, "ok", 3, 1).action == "substitute"


def test_the_bound_paths_are_the_registered_list_plus_the_queue_runner() -> None:
    registered = set(q.CODE_PATHS) | {"federated-v2", "scripts/thesis/v2_final.py", "scripts/thesis/v2_equivalence_gate.py",
                                      "scripts/thesis/gate_stats.py", ".bug-investigation/run_v2_final_runs.sh",
                                      "results/federated_v2/final_runs/PLAN.json"}
    assert set(q.BOUND_PATHS) == registered | {"scripts/thesis/v2_final_queue.py", "scripts/thesis/v2_tuning.py",
                                               "scripts/thesis/__init__.py"}
    assert q.CODE_PATHS == ("scripts/foundation/fedrec_foundation", "federated-baseline-cf/federated_baseline_cf",
                            "federated-personalized-cf/federated_personalized_cf", "federated-pfedrec/federated_pfedrec",
                            "federated-adaptive-personalized-cf/federated_adaptive_personalized_cf", "data/derived_v2")


def test_the_four_gates_are_those_of_section_14_3() -> None:
    specs = {spec.name: spec for spec in q.GATE_SPECS}
    assert list(specs) == ["default", "adaptive_sum", "rowwise", "final_keys"]
    assert specs["default"].args == ()
    assert specs["adaptive_sum"].args == ("--methods", "adaptive", "--set", "fusion_init=sum")
    assert specs["rowwise"].args == ("--item-aggregation", "rowwise", "--set", "local_epochs=2", "--set", "lr=0.05")
    assert specs["final_keys"].args == (
        "--flower-config",
        'save-states="all" wandb-enabled=true wandb-project="federated-cf-protocol-v2" '
        'wandb-entity="vinh-federated-learning"')


# ---------------------------------------------------------------------------
# P3: one item, the classes (a)-(f)
# ---------------------------------------------------------------------------


def test_two_items_classified_a_with_status_only_on_the_terminal(info, capfd) -> None:
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 0, terminal
    for configuration in ("baseline", "personalized"):
        run = _run_json(info, configuration)
        assert run["classification"] == "a" and run["lean_substituted"] is False and run["crosscheck_identical"] is True
        assert run["reg_run"] == info["plan_commit"] and run["host"] == socket.gethostname()
        flower = [a for a in run["attempts"] if a["path"] == "flower"]
        assert len(flower) == 1 and flower[0]["results_status"] == "ok" and flower[0]["exit_code"] == 0
        assert flower[0]["timed_out"] is False and flower[0]["process_group_killed"] is False
        assert isinstance(flower[0]["free_gb_before"], float) and isinstance(flower[0]["free_gb_after"], float)
        assert flower[0]["private_dir"] == str(info["nvme"] / configuration / "seed42" / Path(flower[0]["run_dir"]).name)
        assert flower[0]["run_dir_created"] is True and flower[0]["highest_saved_round"] == 1
        environment = flower[0]["run_environment"]
        assert environment["git_dirty"] is False and environment["hostname"] == socket.gethostname()
        assert environment["git_commit"] == _git(_REPO_ROOT, "rev-parse", "HEAD")
        assert run["versions"] == q._versions()
        item = _analyse_accepts(info, configuration)
        assert item.source == "flower"
        cross = json.loads((_item(info, configuration) / "CROSSCHECK.json").read_text())
        assert cross["identical"] is True
        for log in ("flower.log", "lean.log"):
            assert "test_ndcg10" in (_item(info, configuration) / log).read_text()     # the output went to the log
    _no_leak(terminal)
    assert "classified (a)" in terminal
    assert not (_item(info, "pfedrec") / "RUN.json").exists()


def test_a_flwr_that_exits_0_without_results_is_an_abort_never_a_success(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "ok"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    flower = [a for a in run["attempts"] if a["path"] == "flower"]
    assert [a["results_status"] for a in flower] == [None, "ok"]
    assert flower[0]["exit_code"] == 0                      # flwr said 0 ...
    assert flower[0]["run_dir"] != flower[1]["run_dir"]     # ... and the re-run has a new run id
    assert run["classification"] == "a" and run["outcomes"] == ["c", "a"]
    assert _count(info, "lean", _label()) == 1               # the lean run is not repeated
    _analyse_accepts(info)


def test_lean_diverged_and_flower_aborted_is_b_without_a_rerun(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort"], "lean": ["invalid"]}})
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["classification"] == "b" and run["stopped"] is False and run["lean_substituted"] is False
    assert _count(info, "flower", _label()) == 1 and _count(info, "lean", _label()) == 1
    assert _run_json(info, "personalized")["classification"] == "a"          # the queue goes on
    item = _analyse_accepts(info)
    assert item.diverged and item.failed_round == 2


def test_flower_aborted_three_times_with_lean_ok_is_replaced_by_lean_at_any_seed(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "crash", "abort"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["classification"] == "c" and run["lean_substituted"] is True
    flower = [a for a in run["attempts"] if a["path"] == "flower"]
    assert len(flower) == 3 and all(a["results_status"] is None for a in flower)
    assert [a["run_dir_created"] for a in flower] == [True, False, True]
    dirs = [a["run_dir"] for a in flower if a["run_dir"]]
    assert len(set(dirs)) == len(dirs) == 2                  # the crash made no directory, each abort a new one
    assert _count(info, "flower", _label()) == 3
    item = _analyse_accepts(info)                            # seed 42 too (decision 6)
    assert item.source == "lean"
    assert "replaced by its lean run" in terminal


def test_both_aborted_is_f_and_reruns_both_paths(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "ok"], "lean": ["abort", "ok"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["outcomes"] == ["f", "a"] and run["classification"] == "a"
    assert (_item(info) / "lean.aborted.1" / "partial.txt").is_file()
    lean = [a for a in run["attempts"] if a["path"] == "lean"]
    assert lean[0]["run_dir"].endswith("lean.aborted.1") and lean[1]["run_dir"].endswith("/lean")
    _analyse_accepts(info)


def test_lean_that_never_finishes_three_times_stops_the_queue_as_f(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort"], "lean": ["abort"]}})
    code, terminal = _run(info, capfd, "--max-items", "3")
    assert code == 1, terminal
    run = _run_json(info)
    assert run["classification"] == "f" and run["stopped"] is True
    assert _count(info, "lean", _label()) == 3 and _count(info, "flower", _label()) == 3
    assert "[CHECK]" in terminal
    assert not (_item(info, "personalized") / "RUN.json").exists()
    assert _git(info["repo"], "status", "--porcelain", "--", f"{RUNS_REL}/baseline/seed42/RUN.json") == ""


def test_lean_aborted_with_flower_ok_reruns_lean_only_e(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"lean": ["abort", "ok"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["outcomes"] == ["e", "a"] and run["classification"] == "a"
    assert _count(info, "flower", _label()) == 1 and _count(info, "lean", _label()) == 2
    assert (_item(info) / "lean.aborted.1").is_dir()
    _analyse_accepts(info)


@pytest.mark.parametrize("flower, lean", [("ok", "invalid"), ("invalid", "ok"), ("ok", "differ")])
def test_disagreeing_paths_are_d_and_stop_the_queue(info, capfd, monkeypatch, flower, lean) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": [flower], "lean": [lean]}})
    code, terminal = _run(info, capfd, "--max-items", "3")
    assert code == 1, terminal
    run = _run_json(info)
    assert run["classification"] == "d" and run["stopped"] is True and run["lean_substituted"] is False
    assert _count(info, "flower", _label()) == 1 and _count(info, "lean", _label()) == 1
    assert "[CHECK]" in terminal and "(d)" in terminal
    assert not (_item(info, "personalized") / "RUN.json").exists()
    head = _git(info["repo"], "show", "--name-only", "--format=", "HEAD").split()
    assert sorted(head) == sorted([f"{RUNS_REL}/baseline/seed42/RUN.json", f"{RUNS_REL}/baseline/seed42/CROSSCHECK.json"])
    _no_leak(terminal)


def test_a_timed_out_flower_run_is_killed_with_its_whole_process_group(tmp_path, capfd, monkeypatch) -> None:
    info = _make_repo(tmp_path / "q", timeout=3)
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    monkeypatch.setenv("FAKE_USERS", str(USERS))
    _behave(info, monkeypatch, {_label(): {"flower": ["hang", "ok"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    first = [a for a in run["attempts"] if a["path"] == "flower"][0]
    assert first["timed_out"] is True and first["process_group_killed"] is True and first["leftover_processes"] == []
    assert first["stray_processes_killed"] >= 1                 # the child that left the group (setsid) was found
    assert run["classification"] == "a"
    assert q.processes_with_marker(q.QUEUE_MARKER, str(info["repo"].resolve())) == []
    assert "timed out" in terminal


def test_a_process_that_survives_stops_the_queue_before_the_next_attempt(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "ok"]}})
    calls: List[str] = []

    def survivor(name: str, value: str, wait_seconds: float = 10.0) -> List[int]:
        calls.append(value)
        return [99999999] if len(calls) > len(q.GATE_SPECS) else []      # the gates of step 0 end cleanly

    monkeypatch.setattr(q, "kill_marked", survivor)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 1, terminal
    assert "K13" in terminal and "[CHECK]" in terminal
    assert _count(info, "flower", _label()) == 1                # no second attempt next to a survivor


# ---------------------------------------------------------------------------
# P3: disk (K13)
# ---------------------------------------------------------------------------


def test_an_adaptive_item_is_refused_below_ten_gigabytes(info, capfd, monkeypatch) -> None:
    monkeypatch.setattr(q, "_free_gb", lambda path: 5.0)
    code, terminal = _run(info, capfd, "--max-items", "5")
    assert code == 1, terminal
    for configuration in ("baseline", "personalized", "pfedrec"):
        assert _run_json(info, configuration)["classification"] == "a"
    assert not (_item(info, "adaptive_sum") / "RUN.json").exists()
    assert _count(info, "flower", _label("adaptive_sum")) == 0
    assert "K13" in terminal and "adaptive_sum" in terminal


def test_an_adaptive_item_starts_with_exactly_ten_gigabytes(info, capfd, monkeypatch) -> None:
    monkeypatch.setattr(q, "_free_gb", lambda path: 10.0)
    code, terminal = _run(info, capfd, "--max-items", "4")
    assert code == 0, terminal
    assert _run_json(info, "adaptive_sum")["classification"] == "a"


def test_another_item_is_refused_below_three_gigabytes(info, capfd, monkeypatch) -> None:
    monkeypatch.setattr(q, "_free_gb", lambda path: 2.5)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 1, terminal
    assert _count(info, "flower", _label()) == 0 and not (_item(info) / "RUN.json").exists()


# ---------------------------------------------------------------------------
# P3: refusal to start (exit 3, nothing run)
# ---------------------------------------------------------------------------


def _refused(info: Dict[str, Any], capfd, *words: str) -> str:
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 3, terminal
    for word in words:
        assert word in terminal, terminal
    assert _count(info, "flower", _label()) == 0 and _count(info, "lean", _label()) == 0
    return terminal


def test_refuses_a_plan_that_is_not_committed(info, capfd) -> None:
    plan = info["repo"] / PLAN_REL
    plan.write_text(plan.read_text().replace('"timeout_seconds": 60', '"timeout_seconds": 61', 1))
    _refused(info, capfd, "PLAN.json", "not committed")


def test_refuses_uncommitted_changes_in_a_bound_path(info, capfd) -> None:
    (info["repo"] / "federated-v2/federated_v2/app.py").write_text("# edited on the workstation\n")
    _refused(info, capfd, "uncommitted")


def test_refuses_an_untracked_file_in_a_bound_path(info, capfd) -> None:
    (info["repo"] / "scripts/foundation/fedrec_foundation/new.py").write_text("x = 1\n")
    _refused(info, capfd, "uncommitted")


def test_refuses_a_bound_path_missing_from_head(tmp_path, capfd, monkeypatch) -> None:
    info = _make_repo(tmp_path / "q")
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    _git(info["repo"], "rm", "-q", q.WRAPPER_REL)
    _commit_all(info["repo"], "the wrapper is gone")
    _refused(info, capfd, q.WRAPPER_REL)


def test_a_bound_path_that_differs_from_reg_run_is_detected(info) -> None:
    repo = info["repo"]
    assert q.bound_paths_differ(repo, info["plan_commit"], "HEAD") is False
    assert q.bound_paths_differ(repo, info["reg"], info["plan_commit"]) is True       # PLAN.json added since
    (repo / "docs.txt").write_text("not bound\n")
    later = _commit_all(repo, "outside the bound paths")
    assert q.bound_paths_differ(repo, info["plan_commit"], later) is False
    assert q.reg_run_of(repo) == info["plan_commit"]


def test_refuses_when_the_code_paths_differ_from_the_tuning_commit(info, capfd) -> None:
    (info["repo"] / "scripts/foundation/fedrec_foundation/code.py").write_text("# changed after the tuning\n")
    _commit_all(info["repo"], "a change of the runner")
    _refused(info, capfd, "K3")


def test_refuses_a_registration_written_after_the_tuning_table(tmp_path, capfd, monkeypatch) -> None:
    info = _make_repo(tmp_path / "q")
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    repo = info["repo"]
    (repo / README_REL).write_text(README_TEXT + "| 2026-12-16 | 1.2 | after the table |\n")
    late = _commit_all(repo, "late registration")
    plan = json.loads((repo / PLAN_REL).read_text())
    plan["registration_commit"] = late
    (repo / PLAN_REL).write_text(json.dumps(plan, indent=2) + "\n")
    _commit_all(repo, "plan on the late registration")
    _refused(info, capfd, "K0")


def test_refuses_a_registration_that_is_not_an_ancestor_of_reg_run(tmp_path, capfd, monkeypatch) -> None:
    info = _make_repo(tmp_path / "q")
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    repo = info["repo"]
    _git(repo, "checkout", "-q", "-b", "side", info["tuning"])
    (repo / "side.txt").write_text("side\n")
    side = _commit_all(repo, "a commit beside the history")
    _git(repo, "checkout", "-q", "-")
    plan = json.loads((repo / PLAN_REL).read_text())
    plan["registration_commit"] = side
    (repo / PLAN_REL).write_text(json.dumps(plan, indent=2) + "\n")
    _commit_all(repo, "plan names a registration off the history")
    _refused(info, capfd, "K0")


def test_refuses_when_readme_sections_5_to_9_changed_after_the_plan(info, capfd) -> None:
    readme = info["repo"] / README_REL
    readme.write_text(readme.read_text().replace("rules of sections 5-9", "rules of sections 5-9, edited"))
    _commit_paths(info["repo"], "a change of the decision rules", README_REL)
    _refused(info, capfd, "K0", "sections 5-9")


def test_a_rules_change_after_item_1_started_is_recorded_and_the_queue_goes_on(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    readme = info["repo"] / README_REL
    readme.write_text(readme.read_text().replace("rules of sections 5-9", "rules of sections 5-9, edited"))
    _commit_paths(info["repo"], "a change of the decision rules after item 1", README_REL)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    assert "[CHECK] README sections 5-9 changed after item 1 started" in terminal
    assert "deviation" in json.loads((info["repo"] / F / "QUEUE.json").read_text())["checks"]["K0"]
    assert _run_json(info, "personalized")["classification"] == "a"


def test_refuses_a_failed_gate_and_commits_nothing(info, capfd, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_GATE_MODE", "fail")
    monkeypatch.setenv("FAKE_GATE_TARGET", "rowwise")
    before = _git(info["repo"], "rev-parse", "HEAD")
    _refused(info, capfd, "K4", "rowwise")
    assert _git(info["repo"], "rev-parse", "HEAD") == before


def test_refuses_a_gate_that_wrote_no_gate_file(info, capfd, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_GATE_MODE", "nofile")
    monkeypatch.setenv("FAKE_GATE_TARGET", "final_keys")
    _refused(info, capfd, "K4", "final_keys")


def test_refuses_a_gate_result_with_a_test_key(info, capfd, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_GATE_MODE", "testkey")
    monkeypatch.setenv("FAKE_GATE_TARGET", "default")
    _refused(info, capfd, "K4", "default")


@pytest.mark.parametrize("mode, word", [("passedfalse", "did not pass"), ("settings", "settings"),
                                        ("repeats", "repeated users"), ("dirty", "dirty tree")])
def test_refuses_a_gate_file_that_is_not_the_registered_passing_gate(info, capfd, monkeypatch, mode, word) -> None:
    monkeypatch.setenv("FAKE_GATE_MODE", mode)
    monkeypatch.setenv("FAKE_GATE_TARGET", "adaptive_sum")
    _refused(info, capfd, "K4", "adaptive_sum", word)


def test_refuses_to_start_next_to_a_live_process_of_an_earlier_attempt(info, capfd) -> None:
    env = dict(os.environ)
    env[q.QUEUE_MARKER] = str(info["repo"].resolve())
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
    try:
        _refused(info, capfd, "K13", str(orphan.pid))
    finally:
        orphan.kill()
        orphan.wait()


def test_test_only_options_are_refused_on_the_tool_checkout(capfd) -> None:
    with pytest.raises(SystemExit):
        q.main(["run", "--repo", str(_REPO_ROOT), "--max-items", "1"])
    assert "tests only" in capfd.readouterr().err


# ---------------------------------------------------------------------------
# P3: gates, QUEUE.json and the commits of step 0
# ---------------------------------------------------------------------------


def test_step_0_runs_the_four_gates_and_commits_them_with_queue_json_only(info, capfd) -> None:
    code, terminal = _run(info, capfd, "--max-items", "0")
    assert code == 0, terminal
    commits = _commits(info["repo"], info["plan_commit"])
    assert len(commits) == 1
    files = commits[0]
    assert f"{F}/QUEUE.json" in files
    for name in ("default", "adaptive_sum", "rowwise", "final_keys"):
        assert f"{F}/GATE_WORKSTATION/{name}/GATE.json" in files
    assert all(f == f"{F}/QUEUE.json" or (f.startswith(f"{F}/GATE_WORKSTATION/")
                                          and f.rsplit("/", 1)[-1] in ("GATE.json", "results.json")) for f in files)
    assert len([f for f in files if f.endswith("results.json")]) == 2 * (4 + 1 + 4 + 4)
    queue = json.loads((info["repo"] / F / "QUEUE.json").read_text())
    assert queue["reg"] == info["reg"] and queue["reg_run"] == info["plan_commit"]
    assert queue["checks"]["K0"] == "pass" and queue["checks"]["K3"] == "pass"
    assert {k: v["status"] for k, v in queue["checks"]["K4"].items()} == {
        "default": "ran", "adaptive_sum": "ran", "rowwise": "ran", "final_keys": "ran"}
    assert queue["host"] == socket.gethostname() and queue["cores"] >= 1
    assert queue["remaining_items"] == 15 and queue["expected_minutes_remaining"] == pytest.approx(7.5)
    assert _git(info["repo"], "rev-parse", "HEAD") == _git(info["repo"], "rev-parse", "origin/main")   # pushed
    settings = json.loads((info["repo"] / F / "GATE_WORKSTATION/final_keys/GATE.json").read_text())["settings"]
    assert settings["flower_config"] == [q.GATE_SPECS[3].args[1]]


def test_a_valid_committed_gate_is_reused_at_the_next_start(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "0")[0] == 0
    code, terminal = _run(info, capfd, "--max-items", "0")
    assert code == 0, terminal
    assert all(_count(info, "gate", name) == 1 for name in ("default", "adaptive_sum", "rowwise", "final_keys"))
    queue = json.loads((info["repo"] / F / "QUEUE.json").read_text())
    assert {v["status"] for v in queue["checks"]["K4"].values()} == {"reused"}


def test_a_gate_of_another_machine_is_superseded_and_run_again(info, capfd, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_GATE_HOST", "another-machine")
    monkeypatch.setenv("FAKE_GATE_TARGET", "rowwise")
    # the first start refuses (the gate it ran is not of this machine) ...
    code, terminal = _run(info, capfd, "--max-items", "0")
    assert code == 3 and "rowwise" in terminal
    monkeypatch.delenv("FAKE_GATE_HOST")
    # ... the next one moves it aside and runs it again
    code, terminal = _run(info, capfd, "--max-items", "0")
    assert code == 0, terminal
    assert _count(info, "gate", "rowwise") == 2
    assert _count(info, "gate", "default") == 2              # valid but never committed: run again, not reused
    assert (info["repo"] / F / "GATE_WORKSTATION/superseded/rowwise.1/GATE.json").is_file()
    assert json.loads((info["repo"] / F / "GATE_WORKSTATION/rowwise/GATE.json").read_text())["passed"] is True


def test_committed_gates_of_older_code_are_moved_aside_in_git_and_run_again(info, capfd) -> None:
    repo = info["repo"]
    assert _run(info, capfd, "--max-items", "0")[0] == 0
    (repo / "federated-v2/federated_v2/app.py").write_text("# a fix before item 1\n")
    fix = _commit_paths(repo, "a fix of the app before item 1", "federated-v2/federated_v2/app.py")
    code, terminal = _run(info, capfd, "--max-items", "0")
    assert code == 0, terminal
    assert all(_count(info, "gate", name) == 2 for name in ("default", "adaptive_sum", "rowwise", "final_keys"))
    files = _commits(repo, fix)[0]
    lean = f"{F}/GATE_WORKSTATION/default/lean/baseline/results.json"           # now names the new commit
    assert lean in files and f"{F}/GATE_WORKSTATION/superseded/default.1/lean/baseline/results.json" in files
    assert f"{F}/GATE_WORKSTATION/superseded/default.1/GATE.json" in files
    assert json.loads((repo / lean).read_text())["environment"]["git_commit"] == fix
    assert _git(repo, "status", "--porcelain", "--", f"{F}/GATE_WORKSTATION").count(".json") == 0


# ---------------------------------------------------------------------------
# P3: restart (section 14.7)
# ---------------------------------------------------------------------------


def test_an_item_with_a_committed_final_run_json_is_skipped(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    first = _run_json(info)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    assert _count(info, "flower", _label()) == 1 and _count(info, "lean", _label()) == 1
    assert _run_json(info)["attempts"] == first["attempts"]
    assert _run_json(info, "personalized")["classification"] == "a"


def test_a_final_item_whose_commit_was_cut_off_is_committed_at_the_next_start(info, capfd, monkeypatch) -> None:
    real = q.commit_files

    def cut(ctx: Any, rels: Sequence[str], message: str, allowed: Any) -> bool:
        if message.endswith("baseline seed 42 classified"):
            raise KeyboardInterrupt("the machine went down between RUN.json and its commit")
        return real(ctx, rels, message, allowed)

    monkeypatch.setattr(q, "commit_files", cut)
    assert _run(info, capfd, "--max-items", "1")[0] == 130
    monkeypatch.setattr(q, "commit_files", real)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    assert _count(info, "flower", _label()) == 1                       # skipped, not run again
    for name in ("RUN.json", "CROSSCHECK.json"):
        assert _git(info["repo"], "status", "--porcelain", "--", f"{RUNS_REL}/baseline/seed42/{name}") == ""
        assert _git(info["repo"], "ls-files", "--", f"{RUNS_REL}/baseline/seed42/{name}")
    assert _run_json(info)["private_state"]["action"] == "archived"


def test_a_stopped_item_is_not_skipped_and_is_redone_only_after_section_15(info, capfd, monkeypatch) -> None:
    repo = info["repo"]
    _behave(info, monkeypatch, {_label(): {"flower": ["ok", "ok"], "lean": ["differ", "ok"]}})
    assert _run(info, capfd, "--max-items", "1")[0] == 1
    assert _run_json(info)["classification"] == "d"
    # restart without a line in section 15: refused, the item is not skipped either
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 3 and "section 15" in terminal and "(d)" in terminal
    assert _count(info, "flower", _label()) == 1
    (repo / README_REL).write_text(README_TEXT + "| 2026-12-20 | 1.1 | item 1 stopped at (d): cause ... |\n")
    _commit_paths(repo, "README section 15: cause of the stop of item 1", README_REL)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["classification"] == "a" and len(run["attempts"]) == 2
    old = repo / F / "superseded/runs/baseline/seed42.1"
    assert json.loads((old / "RUN.json").read_text())["classification"] == "d"
    assert (old / "flower").is_dir()
    # K15: CROSSCHECK.json is superseded by a move, never modified in place (RUN.json may be updated)
    assert _git(repo, "log", "--diff-filter=M", "--format=%h", "--", f"{RUNS_REL}/baseline/seed42/CROSSCHECK.json") == ""
    _analyse_accepts(info)


def test_an_interrupted_attempt_is_recorded_as_aborted_and_run_again(info, capfd) -> None:
    item = _item(info)
    method_dir = item / "flower" / "baseline" / "20261216-010101-dead00"
    method_dir.mkdir(parents=True)
    (method_dir / "global_state_round_001.pt").write_bytes(b"partial")
    (item / "lean").mkdir(parents=True)
    (item / "lean" / "partial.txt").write_text("cut off")
    run = {"configuration": "baseline", "seed": 42, "index": 1, "method": "baseline",
           "results_dir": f"{RUNS_REL}/baseline/seed42", "reg_run": info["plan_commit"], "classification": None,
           "outcomes": [], "attempts": [
               {"path": "flower", "attempt": 1, "start": "2026-12-16T01:01:01", "end": None, "exit_code": None,
                "timed_out": False, "process_group_killed": False, "results_status": None, "run_dir": None,
                "private_dir": str(info["nvme"] / "baseline/seed42"), "free_gb_before": 50.0, "free_gb_after": None,
                "dirs_before": [], "reg_run": info["plan_commit"]},
               {"path": "lean", "attempt": 1, "start": "2026-12-16T01:01:01", "end": None, "exit_code": None,
                "timed_out": False, "process_group_killed": False, "results_status": None,
                "run_dir": f"{RUNS_REL}/baseline/seed42/lean", "private_dir": None, "free_gb_before": 50.0,
                "free_gb_after": None, "reg_run": info["plan_commit"]}]}
    (item / "RUN.json").write_text(json.dumps(run))
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    flower = [a for a in run["attempts"] if a["path"] == "flower"]
    lean = [a for a in run["attempts"] if a["path"] == "lean"]
    assert flower[0]["interrupted"] is True and flower[0]["run_dir"].endswith("20261216-010101-dead00")
    assert flower[0]["results_status"] is None and flower[1]["results_status"] == "ok"
    assert lean[0]["interrupted"] is True and lean[0]["run_dir"].endswith("lean.aborted.1")
    assert run["classification"] == "a" and run["outcomes"][0] == "f"
    _analyse_accepts(info)


def test_refuses_to_continue_when_the_code_changed_since_an_item_ran(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    (info["repo"] / "federated-v2/federated_v2/app.py").write_text("# a fix\n")
    _commit_paths(info["repo"], "a fix of the app", "federated-v2/federated_v2/app.py")
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 3 and "K11" in terminal and "7.7" in terminal
    assert not (_item(info, "personalized") / "RUN.json").exists()


# ---------------------------------------------------------------------------
# P3: what is committed when (K15, K17)
# ---------------------------------------------------------------------------


def test_fifteen_items_commit_only_run_and_crosscheck_then_the_tables_in_one_commit(info, capfd, monkeypatch) -> None:
    repo = info["repo"]
    _behave(info, monkeypatch, {_label("personalized"): {"lean": ["abortcsv", "ok"]}})
    code, terminal = _run(info, capfd)
    assert code == 0, terminal
    assert "[DONE] 15/15 classified" in terminal
    _no_leak(terminal)
    commits = _commits(repo, info["plan_commit"])
    test_names = set(v2_final.TEST_FILES)
    last = commits[-1]
    for files in commits[:-1]:
        for f in files:
            name = f.rsplit("/", 1)[-1]
            assert not f.endswith((".pt", ".npz", ".log"))
            if f.startswith(f"{RUNS_REL}/"):
                assert name in ("RUN.json", "CROSSCHECK.json"), f
            else:
                assert f == f"{F}/QUEUE.json" or f.startswith(f"{F}/GATE_WORKSTATION/"), f
    assert any(f.endswith("/CROSSCHECK.json") for files in commits[:-1] for f in files)
    assert f"{RUNS_REL}/RUNS_SHA256.txt" in last
    assert all(f.rsplit("/", 1)[-1] in test_names or f == f"{RUNS_REL}/RUNS_SHA256.txt" for f in last)
    assert len([f for f in last if f.endswith("per_user.csv")]) == 31           # both paths of every item ...
    assert f"{RUNS_REL}/personalized/seed42/lean.aborted.1/per_user.csv" in last  # ... and a cut-off lean table
    message = _git(repo, "log", "-1", "--format=%s")
    assert message == "chore(results): protocol v2 final runs — per-user tables (all fifteen items classified)"
    # RUNS_SHA256.txt matches every committed file under runs/
    runs = repo / RUNS_REL
    lines = (runs / "RUNS_SHA256.txt").read_text().splitlines()
    listed = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}
    committed = [p[len(RUNS_REL) + 1:] for p in _git(repo, "ls-files", "--", RUNS_REL).split()
                 if not p.endswith("RUNS_SHA256.txt")]
    assert sorted(listed) == sorted(committed)
    for rel, digest in listed.items():
        assert hashlib.sha256((runs / rel).read_bytes()).hexdigest() == digest
    for configuration in CONFIGURATIONS:
        for seed in SEEDS:
            _analyse_accepts(info, configuration, seed)
    assert _git(repo, "status", "--porcelain", "--", RUNS_REL, f"{F}/QUEUE.json").count("RUN.json") == 0
    # a later start finds everything done and changes nothing under runs/
    head = _git(repo, "rev-parse", "HEAD")
    code, terminal = _run(info, capfd)
    assert code == 0 and "[DONE] 15/15 classified" in terminal
    assert [f for files in _commits(repo, head) for f in files if f.startswith(RUNS_REL)] == []


def _context(info: Dict[str, Any]) -> Any:
    cfg = q.QueueConfig(repo=info["repo"], code_root=_REPO_ROOT, archive_root=None, private_root=info["nvme"],
                        python=sys.executable, flwr="flwr", push=False)
    return q.Context(cfg=cfg, plan={}, reg="", reg_run="", s_add="", host="h", expected_users=USERS)


def test_a_per_item_commit_refuses_a_table_with_test_numbers(info) -> None:
    rel = f"{RUNS_REL}/baseline/seed42"
    (info["repo"] / rel / "lean").mkdir(parents=True)
    (info["repo"] / rel / "RUN.json").write_text("{}\n")
    (info["repo"] / rel / "lean" / "per_user.csv").write_text("user_idx,test_ndcg10\n0,0.5\n")
    head = _git(info["repo"], "rev-parse", "HEAD")
    with pytest.raises(q.QueueStop, match="K17"):
        q.commit_files(_context(info), [f"{rel}/RUN.json", f"{rel}/lean/per_user.csv"], "m", q._item_allowed(rel))
    assert _git(info["repo"], "rev-parse", "HEAD") == head


@pytest.mark.parametrize("name", ["flower/baseline/x/global_state_round_001.pt", "flower/baseline/x/server_state_round_001.npz",
                                  "lean.log"])
def test_no_commit_ever_holds_a_state_file_or_a_log(info, name) -> None:
    rel = f"{RUNS_REL}/baseline/seed42/{name}"
    (info["repo"] / rel).parent.mkdir(parents=True, exist_ok=True)
    (info["repo"] / rel).write_bytes(b"x")
    with pytest.raises(q.QueueStop, match="K17"):
        q.commit_files(_context(info), [rel], "m", lambda r: True)
    assert _git(info["repo"], "ls-files", "--", rel) == ""


def test_per_item_commit_messages_are_the_registered_ones(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    messages = _git(info["repo"], "log", "--format=%s", f"{info['plan_commit']}..HEAD").splitlines()
    assert "chore(results): protocol v2 final run baseline seed 42 classified" in messages


# ---------------------------------------------------------------------------
# P6: the archive step
# ---------------------------------------------------------------------------


def _sources(tmp_path: Path, count: int = 5) -> List[Any]:
    originals = tmp_path / "nvme" / "run1"
    originals.mkdir(parents=True)
    sources = []
    for i in range(count):
        path = originals / f"user_{i}.pt"
        path.write_bytes(os.urandom(100 + i))
        sources.append((path, f"run1/private/{path.name}"))
    return sources


def test_archive_copies_verifies_the_manifest_and_only_then_links(tmp_path) -> None:
    sources = _sources(tmp_path)
    content = {p: p.read_bytes() for p, _ in sources}
    dest = tmp_path / "hdd" / "final_runs" / "baseline" / "seed42"
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)
    assert report["action"] == "archived" and report["files"] == 5
    assert report["bytes"] == sum(len(c) for c in content.values())
    manifest = (dest / "MANIFEST.sha256").read_text().splitlines()
    assert report["manifest_sha256"] == hashlib.sha256((dest / "MANIFEST.sha256").read_bytes()).hexdigest()
    for line in manifest:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == digest
    for path, rel in sources:
        assert path.is_symlink() and Path(os.readlink(path)) == dest / rel
        assert path.read_bytes() == content[path]
    again = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)      # idempotent
    assert again["action"] == "archived" and again["manifest_sha256"] == report["manifest_sha256"]


def test_archive_with_one_wrong_copy_deletes_and_links_nothing(tmp_path, monkeypatch) -> None:
    sources = _sources(tmp_path)
    content = {p: p.read_bytes() for p, _ in sources}
    real_copy = q._copy_file

    def bad_copy(src: Path, dst: Path) -> None:
        real_copy(src, dst)
        if src.name == "user_3.pt":
            dst.write_bytes(b"flipped")

    monkeypatch.setattr(q, "_copy_file", bad_copy)
    said: List[str] = []
    dest = tmp_path / "hdd" / "x"
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=said.append)
    assert report["action"] == "archive_failed"
    assert any("[CHECK]" in line for line in said)
    for path, rel in sources:
        assert not path.is_symlink() and path.read_bytes() == content[path]      # every original kept
        assert (dest / rel).exists()                                              # no copy deleted either


def test_archive_refuses_a_link_that_does_not_point_into_the_archive(tmp_path) -> None:
    sources = _sources(tmp_path, 2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_bytes(b"x")
    sources[1][0].unlink()
    sources[1][0].symlink_to(elsewhere)
    dest = tmp_path / "hdd" / "y"
    (dest / sources[1][1]).parent.mkdir(parents=True)
    (dest / sources[1][1]).write_bytes(b"an older copy")
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)
    assert report["action"] == "archive_failed"
    assert not sources[0][0].is_symlink()


def test_the_item_archive_moves_private_and_global_states_and_records_them(info, capfd) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    run = _run_json(info)
    state = run["private_state"]
    run_id = Path([a for a in run["attempts"] if a["path"] == "flower"][0]["run_dir"]).name
    archive = info["hdd"] / "federated_v2/final_runs/baseline/seed42"
    assert state["action"] == "archived" and state["archive_path"] == str(archive)
    assert state["files"] == USERS + 2 and state["private_files_found"] == USERS and state["complete"] is True
    private = info["nvme"] / "baseline/seed42" / run_id
    assert all(p.is_symlink() for p in private.iterdir()) and len(list(private.iterdir())) == USERS
    flower_dir = _item(info) / "flower" / "baseline" / run_id
    assert (flower_dir / "global_state_round_001.pt").is_symlink()
    assert not (flower_dir / "results.json").is_symlink()
    assert (archive / run_id / "global" / "server_state_round_001.npz").is_file()
    head = _git(info["repo"], "show", "--name-only", "--format=", "HEAD").split()
    assert head == [f"{RUNS_REL}/baseline/seed42/RUN.json"]
    assert _git(info["repo"], "log", "-1", "--format=%s") == \
        "chore(results): protocol v2 final run baseline seed 42 states archived"


def test_a_valid_item_with_a_missing_private_state_stops_the_queue_after_its_commit(info, capfd) -> None:
    args = _args(info, "--max-items", "2")
    args[args.index("--expected-users") + 1] = str(USERS + 1)
    code = q.main(args)
    terminal = "".join(capfd.readouterr())
    assert code == 1, terminal
    state = _run_json(info)["private_state"]
    assert state["private_files_expected"] == USERS + 1 and state["private_files_found"] == USERS
    assert state["complete"] is False and "[CHECK]" in terminal and "K13" in terminal
    assert _git(info["repo"], "status", "--porcelain", "--", f"{RUNS_REL}/baseline/seed42/RUN.json") == ""
    assert not (_item(info, "personalized") / "RUN.json").exists()


def test_without_an_archive_root_the_states_are_kept(info, capfd) -> None:
    args = _args(info, "--max-items", "1")
    args[args.index("--archive-root") + 1] = str(info["root"] / "not-mounted")
    code = q.main(args)
    terminal = "".join(capfd.readouterr())
    assert code == 0, terminal
    assert _run_json(info)["private_state"]["action"] == "kept"
    assert not (info["root"] / "not-mounted").exists()
    assert "[CHECK]" in terminal


def test_archive_refuses_while_a_process_of_the_queue_runs(info, capfd, monkeypatch) -> None:
    archiving: List[bool] = []
    real_sweep, real_archive = q.processes_with_marker, q.archive_item

    def sweep(name: str, value: str) -> List[int]:
        return [12345] if archiving and name == q.QUEUE_MARKER else real_sweep(name, value)

    def archive(*args: Any, **kwargs: Any) -> Any:
        archiving.append(True)            # from here on a (pretended) simulation process of this queue is alive
        return real_archive(*args, **kwargs)

    monkeypatch.setattr(q, "processes_with_marker", sweep)
    monkeypatch.setattr(q, "archive_item", archive)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    assert _run_json(info)["private_state"]["action"] == "kept"
    assert not any(p.is_symlink() for p in (info["nvme"] / "baseline/seed42").rglob("*.pt"))


# ---------------------------------------------------------------------------
# review 1: transient failures (environment before every Flower attempt, the wait, the same-round rule)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("aborts, letter, action", [
    ([(True, 7), (True, 7), (True, 7)], "d", "stop"),
    ([(True, None), (True, None), (True, None)], "d", "stop"),
    ([(True, 7), (True, 8), (True, 7)], "c", "substitute"),
    ([(True, 7), (False, None), (True, 7)], "c", "substitute"),
    ([(False, None), (False, None), (False, None)], "c", "substitute"),
])
def test_three_flower_aborts_at_one_saved_round_are_deterministic(aborts, letter, action) -> None:
    decision = q.decide_item(None, "ok", 3, 1, aborts)
    assert (decision.letter, decision.action) == (letter, action)
    assert q.decide_item(None, "ok", 2, 1, aborts[:2]).action == "run_flower"


def test_three_aborts_at_the_same_saved_round_stop_the_queue_as_d(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "abort", "abort"]}})
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 1, terminal
    run = _run_json(info)
    assert run["classification"] == "d" and run["stopped"] is True and run["lean_substituted"] is False
    flower = [a for a in run["attempts"] if a["path"] == "flower"]
    assert [(a["run_dir_created"], a["highest_saved_round"]) for a in flower] == [(True, 1)] * 3
    assert "same saved round" in terminal
    assert not (_item(info, "personalized") / "RUN.json").exists()


def test_three_aborts_at_different_rounds_are_replaced_by_lean(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "abort2", "abort"]}})
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 0, terminal
    run = _run_json(info)
    assert run["classification"] == "c" and run["lean_substituted"] is True
    assert [a["highest_saved_round"] for a in run["attempts"] if a["path"] == "flower"] == [1, 2, 1]
    _analyse_accepts(info)


def test_flower_retries_wait_the_registered_time_and_lean_retries_do_not(info, capfd, monkeypatch, quiet) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "abort2", "ok"], "lean": ["abort", "ok"]},
                                _label("personalized"): {"lean": ["abort", "ok"]}})
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 0, terminal
    assert q.RETRY_WAIT_SECONDS == 1800 and quiet == [1800, 1800]        # before Flower attempts 2 and 3 only
    assert _run_json(info)["classification"] == "a" and _run_json(info, "personalized")["classification"] == "a"


def test_a_missing_wandb_key_stops_before_a_flower_attempt_without_counting_it(info, capfd, monkeypatch) -> None:
    monkeypatch.setattr(q, "_wandb_key_present", lambda: False)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 1 and "W&B" in terminal, terminal
    assert _count(info, "flower", _label()) == 0 and _count(info, "lean", _label()) == 0
    assert _run_json(info)["attempts"] == []


def test_a_ray_address_is_refused_at_step_0(info, capfd, monkeypatch) -> None:
    monkeypatch.setenv("RAY_ADDRESS", "10.0.0.1:6379")
    _refused(info, capfd, "RAY_ADDRESS")


def test_a_ray_cluster_that_appears_before_a_retry_stops_without_counting_it(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "ok"]}})
    calls: List[int] = []

    def problem() -> Optional[str]:
        calls.append(1)
        return "a Ray cluster is running here" if len(calls) > 2 else None   # step 0 and attempt 1 see none

    monkeypatch.setattr(q, "_ray_problem", problem)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 1 and "Ray cluster" in terminal, terminal
    assert _count(info, "flower", _label()) == 1
    assert len([a for a in _run_json(info)["attempts"] if a["path"] == "flower"]) == 1


def test_the_ray_cluster_file_is_a_problem_live_or_stale(tmp_path, monkeypatch) -> None:
    path = tmp_path / "ray" / "ray_current_cluster"
    monkeypatch.setattr(q, "_ray_cluster_file", lambda: path)
    assert q._ray_problem() is None
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    path.parent.mkdir()
    path.write_text(f"127.0.0.1:{server.getsockname()[1]}\n")
    assert "live" in q._ray_problem()
    server.close()
    assert "stale" in q._ray_problem()
    path.unlink()
    monkeypatch.setenv("RAY_ADDRESS", "auto")
    assert "RAY_ADDRESS" in q._ray_problem()


# ---------------------------------------------------------------------------
# review 2: archive I/O errors
# ---------------------------------------------------------------------------


def test_an_archive_copy_error_is_a_failed_archive_not_a_crash(tmp_path, monkeypatch) -> None:
    sources = _sources(tmp_path)
    content = {p: p.read_bytes() for p, _ in sources}
    real = q._copy_file

    def broken(src: Path, dst: Path) -> None:
        if src.name == "user_2.pt":
            raise OSError(5, "Input/output error")
        real(src, dst)

    monkeypatch.setattr(q, "_copy_file", broken)
    dest = tmp_path / "hdd" / "z"
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)
    assert report["action"] == "archive_failed" and any("OSError" in p for p in report["problems"])
    for path, _ in sources:
        assert not path.is_symlink() and path.read_bytes() == content[path]


def test_an_unreadable_copy_is_a_failed_archive_not_a_crash(tmp_path, monkeypatch) -> None:
    sources = _sources(tmp_path)
    real = q._sha256_file
    copies: List[Path] = []

    def hashing(path: Path) -> str:
        if "hdd" in str(path) and path.name == "user_1.pt":
            copies.append(path)                        # the read-back of the copy fails
            raise OSError(5, "Input/output error")
        return real(path)

    monkeypatch.setattr(q, "_sha256_file", hashing)
    dest = tmp_path / "hdd" / "w"
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)
    assert report["action"] == "archive_failed"
    assert not any(path.is_symlink() for path, _ in sources)


def test_the_archive_needs_room_for_every_file_before_it_copies(tmp_path, monkeypatch) -> None:
    sources = _sources(tmp_path)
    monkeypatch.setattr(q, "_free_bytes", lambda path: 10)
    dest = tmp_path / "hdd" / "v"
    report = q.archive_files(sources, dest, dest / "MANIFEST.sha256", say=lambda m: None)
    assert report["action"] == "archive_failed" and "free space" in report["problems"][0]
    assert not dest.exists() or not [p for p in dest.rglob("*") if p.is_file()]


def test_an_archive_error_lets_the_queue_go_on(info, capfd, monkeypatch) -> None:
    def broken(src: Path, dst: Path) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(q, "_copy_file", broken)
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 0, terminal
    assert _run_json(info)["private_state"]["action"] == "archive_failed"
    assert _run_json(info, "personalized")["classification"] == "a"
    assert "[CHECK]" in terminal


# ---------------------------------------------------------------------------
# review 3: the code and the run environment are checked at every attempt
# ---------------------------------------------------------------------------


def test_an_edit_of_a_bound_path_during_the_queue_stops_before_the_next_attempt(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["touch"]}})
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 1 and "K11" in terminal, terminal
    assert _count(info, "flower", _label("personalized")) == 0
    assert _run_json(info, "personalized")["attempts"] == []


def test_a_commit_of_a_bound_path_after_step_0_is_detected(info) -> None:
    ctx = _context(info)
    ctx.reg_run = info["plan_commit"]
    q._check_code_unchanged(ctx)
    (info["repo"] / "federated-v2/federated_v2/app.py").write_text("# a fix\n")
    _commit_paths(info["repo"], "a fix", "federated-v2/federated_v2/app.py")
    with pytest.raises(q.QueueStop, match="K11"):
        q._check_code_unchanged(ctx)


@pytest.mark.parametrize("mode, word", [("dirty", "dirty"), ("otherhost", "another machine"),
                                        ("oldcommit", "code")])
def test_a_run_from_a_dirty_tree_another_machine_or_other_code_stops_the_queue(info, capfd, monkeypatch,
                                                                                mode, word) -> None:
    monkeypatch.setenv("FAKE_RUN_ENV", mode)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 1 and word in terminal, terminal
    run = _run_json(info)
    assert run["classification"] is None
    assert all("run_environment" in a for a in run["attempts"])
    assert _git(info["repo"], "status", "--porcelain", "--", f"{RUNS_REL}/baseline/seed42/RUN.json") == ""


# ---------------------------------------------------------------------------
# review 4-11
# ---------------------------------------------------------------------------


def test_the_final_commit_holds_the_tables_of_a_superseded_item(info, capfd, monkeypatch) -> None:
    repo = info["repo"]
    _behave(info, monkeypatch, {_label(): {"flower": ["ok", "ok"], "lean": ["differ", "ok"]}})
    assert _run(info, capfd)[0] == 1
    (repo / README_REL).write_text(README_TEXT + "| 2026-12-20 | 1.1 | item 1 stopped at (d): cause ... |\n")
    _commit_paths(repo, "README section 15: cause of the stop of item 1", README_REL)
    code, terminal = _run(info, capfd)
    assert code == 0 and "[DONE] 15/15 classified" in terminal, terminal
    last = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    old = f"{F}/superseded/runs/baseline/seed42.1"
    assert f"{old}/lean/per_user.csv" in last and f"{old}/lean/results.json" in last
    assert any(f.startswith(f"{old}/flower/baseline/") and f.endswith("/results.json") for f in last)
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "--", RUNS_REL, f"{F}/superseded").split()
    assert [f for f in untracked if f.rsplit("/", 1)[-1] in v2_final.TEST_FILES] == []


def test_the_result_directories_ignore_logs_and_state_files() -> None:
    for rel in (RUNS_REL, f"{F}/GATE_WORKSTATION"):
        ignore = _REPO_ROOT / rel / ".gitignore"
        assert ignore.is_file(), ignore
        assert {"*.log", "*.npz", "*.pt"} <= set(ignore.read_text().split())
        for name in ("a/flower.log", "a/x/server_state_round_001.npz", "a/x/global_state_round_001.pt"):
            assert subprocess.run(["git", "check-ignore", "-q", f"{rel}/{name}"], cwd=str(_REPO_ROOT)).returncode == 0
        for name in ("a/x/results.json", "a/x/per_user.csv", "a/RUN.json"):
            assert subprocess.run(["git", "check-ignore", "-q", f"{rel}/{name}"], cwd=str(_REPO_ROOT)).returncode == 1


def test_a_stopped_item_left_uncommitted_is_committed_by_the_queue_itself(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["ok"], "lean": ["differ"]}})
    real = q.commit_files

    def cut(ctx: Any, rels: Sequence[str], message: str, allowed: Any) -> bool:
        if message.endswith("baseline seed 42 classified"):
            raise KeyboardInterrupt("the machine went down between RUN.json and its commit")
        return real(ctx, rels, message, allowed)

    monkeypatch.setattr(q, "commit_files", cut)
    assert _run(info, capfd, "--max-items", "1")[0] == 130
    monkeypatch.setattr(q, "commit_files", real)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 3 and "section 15" in terminal, terminal
    assert "commit RUN.json" not in terminal and "commit it" not in terminal
    for name in ("RUN.json", "CROSSCHECK.json"):
        assert _git(info["repo"], "status", "--porcelain", "--", f"{RUNS_REL}/baseline/seed42/{name}") == ""


def test_a_crash_is_reported_as_a_crash_without_its_message(info, capfd, monkeypatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("a message holding 0.4321")

    monkeypatch.setattr(q, "archive_item", boom)
    code, terminal = _run(info, capfd, "--max-items", "1")
    assert code == 2 and "[CHECK] crashed: RuntimeError" in terminal, terminal
    assert "0.4321" not in terminal
    assert "0.4321" in (info["repo"] / RUNS_REL / "queue_crash.log").read_text()


def test_refuses_while_the_git_index_is_locked(info, capfd) -> None:
    (info["repo"] / ".git" / "index.lock").write_text("")
    _refused(info, capfd, "index.lock")


@pytest.mark.parametrize("mode, word", [("nosave", "save_states"), ("leansave", "save_states")])
def test_the_fourth_gate_must_save_every_round_on_the_flower_side_only(info, capfd, monkeypatch, mode, word) -> None:
    monkeypatch.setenv("FAKE_GATE_MODE", mode)
    monkeypatch.setenv("FAKE_GATE_TARGET", "final_keys")
    _refused(info, capfd, "K4", "final_keys", word)


@pytest.mark.parametrize("key, value", [("host", "another-machine"), ("versions", {"torch": "0.0"})])
def test_refuses_items_of_another_machine_or_library_build(info, capfd, key, value) -> None:
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    path = _item(info) / "RUN.json"
    run = json.loads(path.read_text())
    if key == "versions":
        run["versions"].update(value)
    else:
        run[key] = value
    path.write_text(json.dumps(run))
    code, terminal = _run(info, capfd, "--max-items", "2")
    assert code == 3 and "K10" in terminal, terminal
    assert not (_item(info, "personalized") / "RUN.json").exists()


def test_run_json_is_committed_after_every_attempt(info, capfd, monkeypatch) -> None:
    _behave(info, monkeypatch, {_label(): {"flower": ["abort", "ok"]}})
    assert _run(info, capfd, "--max-items", "1")[0] == 0
    messages = _git(info["repo"], "log", "--format=%s", f"{info['plan_commit']}..HEAD").splitlines()
    assert messages.count("chore(results): protocol v2 final run baseline seed 42 attempt recorded") == 2
    for files in _commits(info["repo"], info["plan_commit"]):
        if any(f.endswith("baseline/seed42/RUN.json") for f in files) and len(files) == 1:
            break
    else:
        raise AssertionError("no commit holds RUN.json alone")


@pytest.mark.parametrize("field, change", [
    ("flower_run_config", lambda e: e["flower_run_config"].replace("message-timeout=1800", "message-timeout=60")),
    ("lean_command", lambda e: e["lean_command"] + " --set dropout=0.2"),
    ("settings", lambda e: {"local_epochs": 2, "lr": 0.01}),
])
def test_the_commands_of_every_item_must_be_the_registered_ones(tmp_path, capfd, monkeypatch, field, change) -> None:
    runs = _plan_runs()
    runs[6][field] = change(runs[6])
    if field == "settings":                          # a lean command built from the other settings, consistently
        runs[6]["lean_command"] = v2_final.lean_command(runs[6]["configuration"], runs[6]["seed"], "mean", runs[6]["settings"])
    info = _make_repo(tmp_path / "q", runs=runs)
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    _refused(info, capfd, "K2", "item 7")


# ---------------------------------------------------------------------------
# the bash wrapper (static: it runs only on the workstation)
# ---------------------------------------------------------------------------


WRAPPER = _REPO_ROOT / ".bug-investigation" / "run_v2_final_runs.sh"


def test_the_wrapper_is_valid_bash_and_strict() -> None:
    text = WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(WRAPPER)], capture_output=True).returncode == 0
    assert "set -uo pipefail" in text
    assert 'cd "$(git rev-parse --show-toplevel)"' in text
    assert "rm -rf" not in text


def test_the_wrapper_is_portable_and_starts_the_registered_queue() -> None:
    text = WRAPPER.read_text()
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    absolute = re.findall(r"(?<![\w$.])(/(?:home|mnt|tmp|usr|opt|srv)/[\w./-]+)", code)
    assert sorted(set(absolute)) == ["/home/bes/miniconda3/bin/python3", "/mnt/nfs-data/vinh_dataset/movie-rec"]
    assert 'exec 9>"$F/runs/.lock"' in text and "flock -n 9" in text
    assert re.search(r'"\$PY" "\$QUEUE" run --archive-root "\$ARCHIVE_ROOT"', text)
    for option in ("--max-items", "--flower-arg", "--tuning-commit", "--gate-command", "--expected-users",
                   "--no-push", "--repo"):
        assert option not in code
    for module in ("flwr", "ray", "torch", "numpy", "pandas", "wandb"):
        assert module in code
    assert "wandb.api.api_key" in code
    assert "load_bundle_v2()" in code
    assert re.search(r"^\s*2\) echo", text, re.M)              # a crash has its own message


# ---------------------------------------------------------------------------
# slow: a real Flower simulation and a real lean run on a synthetic bundle
# ---------------------------------------------------------------------------


def _real_entry(index: int, configuration: str, seed: int, rounds_flower: int, timeout: int) -> Dict[str, Any]:
    settings = {"local_epochs": 1, "lr": 0.01}
    hparams = "local_epochs=1 lr=0.01"
    run_config = v2_final.flower_run_config(configuration, seed, "mean", hparams)
    for old, new in (("num-server-rounds=100", f"num-server-rounds={rounds_flower}"), ("fraction-train=0.1", "fraction-train=1.0"),
                     ("unpinned=false", "unpinned=true"), ("wandb-enabled=true", "wandb-enabled=false"),
                     ("message-timeout=1800", "message-timeout=600")):
        assert old in run_config
        run_config = run_config.replace(old, new)
    lean = v2_final.lean_command(configuration, seed, "mean", settings)
    for old, new in (("--rounds 100", "--rounds 2"), ("--fraction-train 0.1", "--fraction-train 1.0")):
        assert old in lean
        lean = lean.replace(old, new)
    entry = {
        "index": index, "configuration": configuration, "method": METHOD[configuration], "seed": seed,
        "item_aggregation": "mean", "settings": settings, "hparams": hparams, "flags": {},
        "flower_run_config": run_config, "lean_command": lean + " --unpinned",
        "results_dir": f"{RUNS_REL}/{configuration}/seed{seed}", "tuning_wall_clock_seconds": 1.0,
        "expected_minutes": 1.0, "timeout_seconds": timeout, "tuning_point": "p", "difference_to_itempop": None,
        "tuning_hparams": {"local_epochs": "1", "lr": "0.01"},
    }
    return entry


def _real_setup(tmp_path: Path, monkeypatch, rounds_flower: int, timeout: int) -> Dict[str, Any]:
    order = [(c, s) for s in SEEDS for c in CONFIGURATIONS]
    runs = [_real_entry(i + 1, c, s, rounds_flower, timeout) for i, (c, s) in enumerate(order)]
    info = _make_repo(tmp_path / "q", runs=runs)
    monkeypatch.setattr(q, "_check_registered_commands", lambda plan: None)
    publish_synthetic_bundle(tmp_path / "bundle", num_users=40, num_items=60)
    monkeypatch.setenv("FEDREC_FOUNDATION_V2_DATA_DIR", str(tmp_path / "bundle"))
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    monkeypatch.setenv("FAKE_STATE", str(info["state"]))
    flwr = shutil.which("flwr")
    assert flwr is not None, "flwr is not on PATH"
    info["real_args"] = ["run", "--repo", str(info["repo"]), "--archive-root", str(info["hdd"]),
                         "--private-root", str(info["nvme"]), "--flwr", flwr, "--python", sys.executable,
                         "--tuning-commit", info["tuning"], "--gate-command", f"{sys.executable} {info['fake']} gate",
                         "--expected-users", "40", "--flower-arg=--federation-config",
                         "--flower-arg=options.num-supernodes=40", "--poll-seconds", "0.5",
                         "--kill-grace-seconds", "5"]
    return info


@SLOW
def test_slow_two_real_items_flower_lean_crosscheck_and_commits(tmp_path, capfd, monkeypatch) -> None:
    info = _real_setup(tmp_path, monkeypatch, rounds_flower=2, timeout=600)
    code = q.main(info["real_args"] + ["--max-items", "2"])
    terminal = "".join(capfd.readouterr())
    assert code == 0, terminal
    _no_leak(terminal)
    repo = info["repo"]
    for configuration in ("baseline", "personalized"):
        run = _run_json(info, configuration)
        assert run["classification"] == "a" and run["crosscheck_identical"] is True, run
        item = _analyse_accepts(info, configuration)          # compare() again on the files: byte-identical
        assert item.source == "flower"
        result = json.loads((item.run_dir / "results.json").read_text())
        assert result["config"]["targets"] == "both" and result["config"]["save_states"] == "all"
        assert result["environment"]["git_dirty"] is False
        state = run["private_state"]
        assert state["action"] == "archived" and state["private_files_found"] == 40 and state["complete"] is True
        assert "test NDCG@10" in (_item(info, configuration) / "lean.log").read_text()   # lean prints it: to its log
    files = [f for c in _commits(repo, info["plan_commit"]) for f in c]
    assert not [f for f in files if f.endswith((".pt", ".npz", ".log", "per_user.csv"))]
    assert not [f for f in files if f.startswith(RUNS_REL) and not f.endswith(("RUN.json", "CROSSCHECK.json"))]
    assert q.processes_with_marker(q.QUEUE_MARKER, str(repo.resolve())) == []


@SLOW
def test_slow_a_real_flower_run_that_times_out_leaves_no_simulation_process(tmp_path, capfd, monkeypatch) -> None:
    info = _real_setup(tmp_path, monkeypatch, rounds_flower=500, timeout=12)
    code = q.main(info["real_args"] + ["--max-items", "1"])
    terminal = "".join(capfd.readouterr())
    run = _run_json(info)
    flower = [a for a in run["attempts"] if a["path"] == "flower"]
    assert len(flower) == 3
    assert all(a["timed_out"] and a["process_group_killed"] and a["leftover_processes"] == [] for a in flower)
    assert q.processes_with_marker(q.QUEUE_MARKER, str(info["repo"].resolve())) == []
    leftovers = subprocess.run(["pgrep", "-af", "ray::ClientAppActor|flower-simulation"], capture_output=True, text=True)
    assert str(info["repo"]) not in leftovers.stdout
    rounds = {a["highest_saved_round"] for a in flower}
    if all(a["run_dir_created"] for a in flower) and len(rounds) == 1:     # three kills at one round: deterministic
        assert code == 1 and run["classification"] == "d" and run["stopped"] is True, terminal
        return
    assert code == 0, terminal
    assert run["classification"] == "c" and run["lean_substituted"] is True
    _analyse_accepts(info)
