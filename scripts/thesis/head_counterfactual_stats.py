"""Paired per-user stats for Table 5.3 (head counterfactuals, run cf72e0). Reuses gate_stats functions.

Usage (writes only ``--out``, and ``--md`` when given; never touches the committed results)::

    python scripts/thesis/head_counterfactual_stats.py --out /tmp/stats_head_check.json

The committed ``<run-dir>/stats_head_counterfactuals.json`` is regenerated only when it is
passed explicitly as ``--out``.
"""
import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

_THESIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_THESIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THESIS_DIR))
from gate_stats import paired_bootstrap_ci, holm_adjust, signed_rank_sums  # noqa: E402

DEFAULT_RUN_DIR = _REPO_ROOT / "results" / "federated" / "pfedrec" / "20260726-083121-cf72e0"
VARIANTS = ["alpha_policy_hc", "global_head", "global_head_weighted", "shuffled", "random", "global_head_cold"]
M = "sampled_ndcg@10"; H = "sampled_hr@10"


def load(R: Path, v: str) -> pd.DataFrame:
    df = pd.read_csv(R / f"reeval_{v}_best_per_user.csv").sort_values("pid").reset_index(drop=True)
    return df


def check(trust: Dict[str, Dict], name: str, df: pd.DataFrame, jpath: Path) -> None:
    ok = len(df) == 6040 and df.pid.nunique() == 6040 and (df.evaluated == 1).all()
    with open(jpath) as f:
        j = json.load(f)["metrics"]
    diffs = {"ndcg": abs(df[M].mean() - j[M]), "hr": abs(df[H].mean() - j[H])}
    for g in ("sparse", "medium", "dense"):
        s = df[df.user_group == g]
        diffs[f"ndcg/{g}"] = abs(s[M].mean() - j[f"{M}/{g}"])
    trust[name] = {"n_rows": len(df), "all_evaluated": bool((df.evaluated == 1).all()),
                   "evaluated_users_json": j["evaluated_users"], "structure_ok": bool(ok),
                   "max_abs_diff": float(max(diffs.values()))}


def block(dn, dh):
    n = dn.size
    ci = paired_bootstrap_ci(dn, dh)
    wp, wm, nnz = signed_rank_sums(dn)
    p = float(wilcoxon(dn, alternative="two-sided", zero_method="pratt", method="approx").pvalue) if nnz else None
    return {"n": int(n), "mean_delta": ci["mean_delta_ndcg"], "ci_lo": ci["ci95_ndcg"][0], "ci_hi": ci["ci95_ndcg"][1],
            "p_two_sided": p, "p_holm": None, "n_pos": int((dn > 0).sum()), "n_neg": int((dn < 0).sum()),
            "n_zero": int((dn == 0).sum()),
            "rank_biserial": (wp - wm) / (wp + wm) if wp + wm > 0 else None,
            "mean_delta_hr": ci["mean_delta_hr"],
            "ci_lo_hr": ci["ci95_hr"][0], "ci_hi_hr": ci["ci95_hr"][1]}


def _display_run_dir(R: Path) -> str:
    """Run dir as recorded in the payload: relative to the repo root when inside it."""
    try:
        return R.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(R.resolve())


def fp(p): return "n/a" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.4f}")


def main(argv: Optional[List[str]] = None) -> int:
    """Recompute the paired head-counterfactual statistics and write them to ``--out``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (``sys.argv[1:]`` when None). ``--run-dir`` (default: the
        cf72e0 run resolved from the repository root), ``--out`` (required, destination
        JSON) and ``--md`` (optional, Markdown summary; parent directories are created).

    Returns
    -------
    int
        0 on success. The Markdown table is always printed to stdout; no file other than
        ``--out`` (and ``--md`` when given) is written.
    """
    parser = argparse.ArgumentParser(prog="head_counterfactual_stats.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help="PFedRec run dir with reeval_*_best.json + per-user CSVs (default: %(default)s)")
    parser.add_argument("--out", type=Path, required=True, help="destination JSON (required)")
    parser.add_argument("--md", type=Path, default=None, help="optional Markdown summary destination")
    args = parser.parse_args(argv)
    R = args.run_dir

    ref = load(R, "cached")
    trust: Dict[str, Dict] = {}
    check(trust, "cached", ref, R / "reeval_cached_best.json")
    out = {"overall": {}, "groups": {}}
    res = {}
    for v in VARIANTS:
        df = load(R, v)
        check(trust, v, df, R / f"reeval_{v}_best.json")
        assert (df.pid.values == ref.pid.values).all() and (df.user_group.values == ref.user_group.values).all()
        dn = (df[M] - ref[M]).values; dh = (df[H] - ref[H]).values
        res[v] = (dn, dh, ref.user_group.values)

    for v in VARIANTS:
        dn, dh, g = res[v]
        out["overall"][v] = block(dn, dh)
        out["groups"][v] = {k: block(dn[g == k], dh[g == k]) for k in ("sparse", "medium", "dense")}
    ph = holm_adjust([out["overall"][v]["p_two_sided"] for v in VARIANTS])
    for v, p in zip(VARIANTS, ph): out["overall"][v]["p_holm"] = p
    payload = {"method": {
        "reference": "reeval_cached_best_per_user.csv (own calibrated head)",
        "delta": "d_u = NDCG@10(variant) - NDCG@10(reference), paired by pid; same for HR@10",
        "ci": "paired percentile bootstrap, 95%, 10000 resamples over users, seed 42 (np.random.default_rng, gate_stats.paired_bootstrap_ci; same resamples for NDCG and HR)",
        "test": "scipy.stats.wilcoxon two-sided, zero_method='pratt', method='approx' (normal approx, tie-corrected)",
        "rank_biserial": "(W+ - W-)/(W+ + W-), average ranks of |d| over non-zero d (gate_stats.signed_rank_sums); positive = variant better",
        "holm": "Holm step-down over the 6 variants, overall test only (per-group p NOT adjusted; p_holm null)",
        "n_pos_neg_zero": "counts of d>0, d<0, d==0 (exact float equality)",
        "variants": VARIANTS, "metric": M, "run_dir": _display_run_dir(R),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "code": "scripts/thesis/head_counterfactual_stats.py + scripts/thesis/gate_stats.py",
        "trust_checks": trust},
        "overall": out["overall"], "groups": out["groups"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))

    L = ["| Variant | mean ΔNDCG@10 [95% CI] | p (Pratt, 2-sided) | p Holm | n+/n−/n0 | r_rb | ΔHR@10 |", "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        o = out["overall"][v]
        L.append(f"| {v} | {o['mean_delta']:+.4f} [{o['ci_lo']:+.4f}, {o['ci_hi']:+.4f}] | {fp(o['p_two_sided'])} | {fp(o['p_holm'])} | {o['n_pos']}/{o['n_neg']}/{o['n_zero']} | {o['rank_biserial']:+.3f} | {o['mean_delta_hr']:+.4f} |")
    L += ["", "By group (ΔNDCG@10 [CI]; p unadjusted; n+/n−/n0; r_rb)", "", "| Variant | Group | n | ΔNDCG@10 [95% CI] | p | n+/n−/n0 | r_rb | ΔHR@10 |", "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        for k in ("sparse", "medium", "dense"):
            o = out["groups"][v][k]
            L.append(f"| {v} | {k} | {o['n']} | {o['mean_delta']:+.4f} [{o['ci_lo']:+.4f}, {o['ci_hi']:+.4f}] | {fp(o['p_two_sided'])} | {o['n_pos']}/{o['n_neg']}/{o['n_zero']} | {o['rank_biserial']:+.3f} | {o['mean_delta_hr']:+.4f} |")
    L += ["", "Trust: " + "; ".join(f"{k}: rows={t['n_rows']}, ok={t['structure_ok']}, maxdiff={t['max_abs_diff']:.2e}" for k, t in trust.items())]
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
