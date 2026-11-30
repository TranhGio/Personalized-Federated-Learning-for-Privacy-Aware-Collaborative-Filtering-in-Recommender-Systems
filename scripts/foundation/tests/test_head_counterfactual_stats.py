"""Tests for scripts/thesis/head_counterfactual_stats.py (Table 5.3, head counterfactuals of run cf72e0).

Regression for: the script took no arguments, resolved paths from the CWD, always
overwrote the committed ``stats_head_counterfactuals.json`` and then wrote a Markdown
summary into the git-ignored ``_workspace/`` (FileNotFoundError on a fresh clone).
"""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, List

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from thesis import head_counterfactual_stats as hcs  # noqa: E402

RUN_DIR = _REPO_ROOT / "results" / "federated" / "pfedrec" / "20260726-083121-cf72e0"
COMMITTED = RUN_DIR / "stats_head_counterfactuals.json"
LEGACY_MD = _REPO_ROOT / "_workspace" / "F-advisor-revision" / "head_counterfactuals_stats.md"
WORKSPACE = _REPO_ROOT / "_workspace"
_INPUTS = [COMMITTED] + [
    RUN_DIR / f"reeval_{v}_best{suffix}"
    for v in ["cached"] + hcs.VARIANTS
    for suffix in ("_per_user.csv", ".json")
]
_MISSING = [p.name for p in _INPUTS if not p.exists()]
GROUPS = ("sparse", "medium", "dense")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stat_or_none(path: Path) -> Any:
    return (path.stat().st_mtime_ns, path.stat().st_size) if path.exists() else None


def _assert_close(expected: Any, actual: Any, where: str = "") -> None:
    """Exact for ints/bools/None/str, 1e-9 relative for floats, recursive for dicts/lists."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and list(expected) == list(actual), f"{where}: keys differ"
        for k in expected:
            _assert_close(expected[k], actual[k], f"{where}/{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), f"{where}: length differs"
        for i, (e, a) in enumerate(zip(expected, actual)):
            _assert_close(e, a, f"{where}[{i}]")
    elif isinstance(expected, float):
        assert isinstance(actual, float), f"{where}: {actual!r} is not a float"
        assert math.isclose(expected, actual, rel_tol=1e-9, abs_tol=0.0), f"{where}: {expected!r} != {actual!r}"
    else:
        assert type(expected) is type(actual) and expected == actual, f"{where}: {expected!r} != {actual!r}"


def _spy_writes(monkeypatch: pytest.MonkeyPatch) -> List[Path]:
    """Record every path opened for writing (builtins.open / io.open, used by Path.write_text)."""
    real_open: Callable[..., Any] = io.open
    written: List[Path] = []

    def spy(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
            written.append(Path(os.fsdecode(file)).resolve())
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    return written


@pytest.mark.skipif(bool(_MISSING), reason=f"committed cf72e0 per-user CSVs / JSONs absent: {_MISSING}")
def test_recompute_matches_committed_without_touching_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    committed = json.loads(COMMITTED.read_text())
    sha_before = _sha256(COMMITTED)
    legacy_before = _stat_or_none(LEGACY_MD)
    hc_ws_before = sorted(WORKSPACE.rglob("*head_counterfactual*")) if WORKSPACE.exists() else []

    monkeypatch.chdir(tmp_path)  # (d) CWD is not the repo root
    out = tmp_path / "s.json"
    written = _spy_writes(monkeypatch)
    rc = hcs.main(["--out", str(out)])
    monkeypatch.undo()

    assert rc == 0
    # (a) same statistics as the committed file
    new = json.loads(out.read_text())
    assert list(new) == ["method", "overall", "groups"]
    _assert_close(committed["overall"], new["overall"], "overall")
    _assert_close(committed["groups"], new["groups"], "groups")
    cm = {k: v for k, v in committed["method"].items() if k not in ("software", "trust_checks")}
    nm = {k: v for k, v in new["method"].items() if k not in ("software", "trust_checks")}
    assert cm == nm  # includes run_dir recorded relative to the repo root
    assert new["method"]["run_dir"] == "results/federated/pfedrec/20260726-083121-cf72e0"
    for name, t in committed["method"]["trust_checks"].items():
        n = new["method"]["trust_checks"][name]
        assert {k: n[k] for k in t if k != "max_abs_diff"} == {k: t[k] for k in t if k != "max_abs_diff"}
        assert n["max_abs_diff"] < 1e-9
    # (b) committed JSON untouched
    assert _sha256(COMMITTED) == sha_before
    # (c) nothing written under _workspace/ (and nothing but --out at all)
    assert set(written) == {out.resolve()}, written
    assert not [p for p in written if WORKSPACE.resolve() in p.parents]
    assert _stat_or_none(LEGACY_MD) == legacy_before
    hc_ws_after = sorted(WORKSPACE.rglob("*head_counterfactual*")) if WORKSPACE.exists() else []
    assert hc_ws_after == hc_ws_before
    assert "| Variant | mean ΔNDCG@10 [95% CI]" in capsys.readouterr().out


def _write_synthetic_run(run_dir: Path, n: int = 30) -> None:
    """Tiny run dir with the files the script reads (aligned pids, every group non-empty)."""
    run_dir.mkdir(parents=True)
    pid = np.arange(n)
    group = np.array([GROUPS[i % 3] for i in range(n)])
    for k, v in enumerate(["cached"] + hcs.VARIANTS):
        ndcg = np.round(np.linspace(0.0, 1.0, n) ** (1 + k), 6)
        hr = (ndcg > 0.3).astype(float)
        df = pd.DataFrame({"pid": pid[::-1], "user_group": group[::-1], "evaluated": 1,
                           hcs.M: ndcg[::-1], hcs.H: hr[::-1]})
        df.to_csv(run_dir / f"reeval_{v}_best_per_user.csv", index=False)
        metrics = {"evaluated_users": n, hcs.M: float(ndcg.mean()), hcs.H: float(hr.mean())}
        metrics.update({f"{hcs.M}/{g}": float(ndcg[group == g].mean()) for g in GROUPS})
        (run_dir / f"reeval_{v}_best.json").write_text(json.dumps({"metrics": metrics}))


def test_md_flag_and_run_dir_outside_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    run_dir = tmp_path / "run"
    _write_synthetic_run(run_dir)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "a" / "s.json"
    md = tmp_path / "b" / "c" / "summary.md"  # parent dirs do not exist yet
    written = _spy_writes(monkeypatch)
    rc = hcs.main(["--run-dir", str(run_dir), "--out", str(out), "--md", str(md)])
    monkeypatch.undo()

    assert rc == 0
    assert set(written) == {out.resolve(), md.resolve()}
    payload = json.loads(out.read_text())
    assert payload["method"]["run_dir"] == str(run_dir.resolve())
    assert set(payload["overall"]) == set(hcs.VARIANTS)
    assert all(set(payload["groups"][v]) == set(GROUPS) for v in hcs.VARIANTS)
    assert payload["method"]["trust_checks"]["cached"]["structure_ok"] is False  # 30 rows, not 6040
    stdout = capsys.readouterr().out
    assert md.read_text() == stdout  # print adds the same trailing newline the file has
