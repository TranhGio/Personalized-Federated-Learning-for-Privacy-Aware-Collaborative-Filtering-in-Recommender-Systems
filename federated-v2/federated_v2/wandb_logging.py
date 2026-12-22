"""W&B logging of the protocol v2 Flower app: live metrics and the end-of-run alert.

Logging never takes part in a result. With ``wandb-enabled = false`` (the
default) the ``wandb`` package is not even imported. Opening the run may raise
(a wrong login should stop a run at its start); every later call is guarded, so
a W&B outage cannot cost a finished run its results.

The alert title starts with ``[OK]`` or ``[CHECK]``: ``[CHECK]`` for a run that
is invalid (non-finite values) or that crashed.

No test-item score is ever sent: W&B and the alert carry validation scores only,
also for a run that scores the test lists. A registered run's test numbers are
read from its result files by the registered analysis, not from a dashboard.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

_SCORES = ("valid_ndcg10", "valid_hr10")     # validation only: a test score never leaves the machine this way


def _import_wandb() -> Any:
    import wandb

    return wandb


def _fmt(value: Any) -> str:
    return f"{float(value):.4f}" if isinstance(value, (int, float)) else "n/a"


def alert_for(results: Dict[str, Any], results_dir: str) -> Tuple[str, str, str]:
    """Build ``(title, text, level)`` of the end-of-run alert from a run's results.

    Parameters
    ----------
    results : Dict[str, Any]
        The content of the run's ``results.json``.
    results_dir : str
        Where the run's files are.

    Returns
    -------
    Tuple[str, str, str]
        Title (``[OK] ...`` or ``[CHECK] ...``), text and level (``INFO`` or ``WARN``).
        Validation scores only; a run that scored the test lists says so without the numbers.
    """
    config = results["config"]
    name = f"v2 {results['method']} seed {config['run_seed']}"
    ok = results["status"] == "ok"
    title = f"[OK] {name}" if ok else f"[CHECK] {name}: {results['status']}"
    lines = [f"run {config['run_id']}, {config['num_rounds']} rounds, status {results['status']}"]
    summary = results.get("summary")
    if summary:
        for label, key in (("all users", "overall"), ("sparse users", "sparse")):
            row = summary.get(key, {})
            parts = [f"valid NDCG@10 {_fmt(row.get('valid_ndcg10'))}", f"valid HR@10 {_fmt(row.get('valid_hr10'))}"]
            lines.append(f"last round, {label}: " + ", ".join(parts))
        if "test_ndcg10" in summary.get("overall", {}):
            lines.append("test lists scored: not shown here (read by the registered analysis only)")
    if results.get("failed_round") is not None:
        lines.append(f"stopped in round {results['failed_round']}: {results.get('failure')}")
    lines.append(
        f"never sampled: {len(results.get('never_sampled_users', []))} users; "
        f"non-finite: {len(results.get('nonfinite_users', []))} users; warnings: {len(results.get('warnings', []))}"
    )
    lines.append(f"wall clock {results.get('wall_clock_seconds')} s; files in {results_dir}")
    return title, "\n".join(lines), "INFO" if ok else "WARN"


class WandbLog:
    """One W&B run for one protocol v2 run; inactive (every call a no-op) when logging is off."""

    def __init__(self, module: Any = None, run: Any = None, name: str = "") -> None:
        self._wandb, self._run, self._name = module, run, name

    @classmethod
    def start(cls, enabled: bool, project: str, entity: str, name: str, config: Dict[str, Any]) -> "WandbLog":
        """Open the W&B run, or return an inactive log if ``enabled`` is false.

        Raises whatever ``wandb.init`` raises: a run that cannot log as asked stops at its start.
        """
        if not enabled:
            return cls()
        module = _import_wandb()
        run = module.init(project=project, entity=entity or None, name=name or None, config=dict(config))
        return cls(module, run, name)

    @property
    def active(self) -> bool:
        """True if a W&B run is open."""
        return self._run is not None

    def _guarded(self, what: str, call: Any) -> None:
        try:
            call()
        except Exception as error:  # logging must never cost a run its results
            print(f"[v2] WARNING: wandb {what} failed: {error}", flush=True)

    def round(self, info: Dict[str, Any]) -> None:
        """Log one round: the training loss and, when the round was scored, the in-loop scores."""
        if not self.active:
            return
        payload: Dict[str, Any] = {"train/loss": info["train_loss"]}
        row = info.get("in_loop")
        if row is not None:
            payload["inloop/n"] = row.get("n")
            payload.update({f"inloop/{key}": row[key] for key in _SCORES if row.get(key) is not None})
        self._guarded("log", lambda: self._wandb.log(payload, step=int(info["round"])))

    def _alert(self, title: str, text: str, level: str) -> None:
        self._guarded("alert", lambda: self._wandb.alert(title=title, text=text,
                                                         level=getattr(self._wandb.AlertLevel, level)))

    def finished(self, results: Dict[str, Any], results_dir: str) -> None:
        """Write the summary, send the ``[OK]`` / ``[CHECK]`` alert and close the W&B run."""
        if not self.active:
            return

        def summarise() -> None:
            summary = self._run.summary
            summary["status"] = results["status"]
            summary["never_sampled_users"] = len(results.get("never_sampled_users", []))
            summary["nonfinite_users"] = len(results.get("nonfinite_users", []))
            summary["test_lists_scored"] = "test_ndcg10" in (results.get("summary") or {}).get("overall", {})
            for group, row in (results.get("summary") or {}).items():
                prefix = "last/" if group == "overall" else f"last/{group}/"
                for key in _SCORES:
                    if key in row:
                        summary[prefix + key] = row[key]

        self._guarded("summary", summarise)
        title, text, level = alert_for(results, results_dir)
        self._alert(title, text, level)
        self._guarded("finish", lambda: self._wandb.finish(exit_code=0 if results["status"] == "ok" else 1))

    def failed(self, error: BaseException) -> None:
        """Send a ``[CHECK]`` alert for a run that crashed and close the W&B run with an error code."""
        if not self.active:
            return
        self._alert(f"[CHECK] v2 run {self._name} crashed", f"{type(error).__name__}: {error}", "WARN")
        self._guarded("finish", lambda: self._wandb.finish(exit_code=1))
