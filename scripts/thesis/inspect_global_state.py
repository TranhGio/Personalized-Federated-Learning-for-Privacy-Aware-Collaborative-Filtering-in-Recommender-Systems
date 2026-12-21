"""Print the scale of every tensor in a saved global state. Read-only.

Usage::

    python scripts/thesis/inspect_global_state.py <global_state_best.pt> [--json OUT.json]

For each tensor the tool prints its shape and mean absolute value. For a table
(2-D tensor) it adds the 5% / 50% / 95% quantiles of the row norms, and for a
table with several columns the ratio of its mean absolute value to that of a
freshly Xavier-uniform-initialised table of the same shape (the initialisation
of the embedding tables in the BPR modules). A ratio near 1 means the table is
still at its initial scale; a ratio far below 1 means the table was shrunk.

Nothing is written unless ``--json`` is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


def summarise_state(state: Dict[str, torch.Tensor]) -> List[Dict[str, object]]:
    """Summarise the scale of each tensor of a state dict.

    Parameters
    ----------
    state : Dict[str, torch.Tensor]
        Parameter name to tensor, as saved by the server apps
        (``torch.save(arrays.to_torch_state_dict(), path)``).

    Returns
    -------
    List[Dict[str, object]]
        One dict per tensor, in the order of ``state``, with ``name``,
        ``shape`` (list of ints) and ``mean_abs``. 2-D tensors also have
        ``row_norm_q05``, ``row_norm_q50``, ``row_norm_q95``; 2-D tensors with
        more than one column also have ``xavier_mean_abs`` (half the
        Xavier-uniform bound ``sqrt(6 / (rows + cols))``) and
        ``ratio_to_xavier`` (``mean_abs / xavier_mean_abs``).
    """
    rows: List[Dict[str, object]] = []
    for name, tensor in state.items():
        values = tensor.detach().to(torch.float64)
        row: Dict[str, object] = {
            "name": name,
            "shape": [int(n) for n in values.shape],
            "mean_abs": float(values.abs().mean()) if values.numel() > 0 else 0.0,
        }
        if values.dim() == 2 and values.shape[0] > 0:
            norms = values.norm(dim=1)
            q05, q50, q95 = torch.quantile(
                norms, torch.tensor([0.05, 0.50, 0.95], dtype=torch.float64)
            ).tolist()
            row["row_norm_q05"], row["row_norm_q50"], row["row_norm_q95"] = q05, q50, q95
            n_rows, n_cols = int(values.shape[0]), int(values.shape[1])
            if n_cols > 1:
                xavier_mean_abs = 0.5 * math.sqrt(6.0 / (n_rows + n_cols))
                row["xavier_mean_abs"] = xavier_mean_abs
                row["ratio_to_xavier"] = float(row["mean_abs"]) / xavier_mean_abs
        rows.append(row)
    return rows


def _format_row(row: Dict[str, object]) -> str:
    parts = [f"{row['name']}", f"shape={tuple(row['shape'])}", f"mean|w|={row['mean_abs']:.6f}"]
    if "row_norm_q50" in row:
        parts.append(
            "row-norm q05/q50/q95="
            f"{row['row_norm_q05']:.5f}/{row['row_norm_q50']:.5f}/{row['row_norm_q95']:.5f}"
        )
    if "ratio_to_xavier" in row:
        parts.append(
            f"initial-scale mean|w|={row['xavier_mean_abs']:.6f}"
            f" ratio={row['ratio_to_xavier']:.4f}"
        )
    return "  ".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("state_path", type=Path, help="path to a saved state dict (.pt)")
    parser.add_argument("--json", type=Path, default=None, help="also write the summary here")
    args = parser.parse_args(argv)

    digest = hashlib.sha256()
    with open(args.state_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    sha256 = digest.hexdigest()

    state = torch.load(str(args.state_path), map_location="cpu", weights_only=True)
    rows = summarise_state(state)
    print(f"# {args.state_path}  sha256={sha256}")
    for row in rows:
        print(_format_row(row))
    if args.json is not None:
        with open(args.json, "w") as handle:
            json.dump(
                {"path": str(args.state_path), "sha256": sha256, "tensors": rows}, handle, indent=2
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
