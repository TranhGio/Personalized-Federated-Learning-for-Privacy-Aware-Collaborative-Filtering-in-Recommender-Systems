"""Read-only summary of a saved global state (scale of each tensor)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS = str(_REPO_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from thesis.inspect_global_state import summarise_state  # noqa: E402

_TOOL = _REPO_ROOT / "scripts" / "thesis" / "inspect_global_state.py"


def _xavier(rows: int, cols: int) -> torch.Tensor:
    torch.manual_seed(0)
    weight = torch.empty(rows, cols)
    torch.nn.init.xavier_uniform_(weight)
    return weight


def _by_name(state: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, object]]:
    return {row["name"]: row for row in summarise_state(state)}


def test_freshly_initialised_table_has_ratio_near_one() -> None:
    row = _by_name({"item_embeddings.weight": _xavier(3706, 64)})["item_embeddings.weight"]
    assert row["shape"] == [3706, 64]
    assert 0.95 <= row["ratio_to_xavier"] <= 1.05
    assert row["row_norm_q05"] <= row["row_norm_q50"] <= row["row_norm_q95"]


def test_table_shrunk_forty_times_has_ratio_near_one_fortieth() -> None:
    row = _by_name({"item_embeddings.weight": _xavier(3706, 64) / 40})["item_embeddings.weight"]
    assert 0.02 <= row["ratio_to_xavier"] <= 0.03


def test_only_tables_with_several_columns_get_the_initial_scale_reference() -> None:
    rows = _by_name({
        "global_bias": torch.zeros(1),
        "scalar": torch.tensor(2.0),
        "item_bias.weight": torch.full((5, 1), 0.5),
    })
    for name in ("global_bias", "scalar"):
        assert "row_norm_q50" not in rows[name]
        assert "ratio_to_xavier" not in rows[name]
    assert rows["scalar"]["mean_abs"] == 2.0
    assert rows["item_bias.weight"]["row_norm_q50"] == 0.5
    assert "ratio_to_xavier" not in rows["item_bias.weight"]


def test_cli_prints_every_tensor_and_writes_a_file_only_on_request(tmp_path: Path) -> None:
    state_path = tmp_path / "state.pt"
    torch.save({"item_embeddings.weight": _xavier(10, 4), "global_bias": torch.zeros(1)}, state_path)

    printed = subprocess.run(
        [sys.executable, str(_TOOL), str(state_path)], capture_output=True, text=True,
    )
    assert printed.returncode == 0, printed.stderr
    assert "item_embeddings.weight" in printed.stdout
    assert "global_bias" in printed.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pt"]

    out_json = tmp_path / "summary.json"
    subprocess.run([sys.executable, str(_TOOL), str(state_path), "--json", str(out_json)], check=True)
    saved = json.loads(out_json.read_text())
    assert [row["name"] for row in saved["tensors"]] == ["item_embeddings.weight", "global_bias"]
    assert saved["path"] == str(state_path)
    assert saved["sha256"] == hashlib.sha256(state_path.read_bytes()).hexdigest()
