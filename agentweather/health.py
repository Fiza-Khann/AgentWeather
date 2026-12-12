"""Pipeline health checks, run at the start of every agent run.

Each check found a real failure that had only been visible in the logs, days later:
* secrets: ``GROQ_API_KEY`` was missing in GitHub Actions for four days, so every alert and report silently fell
  back to templates;
* materialization: the ``agent_runs`` job hung in INITIALIZING for five days and blocked every scheduled run,
  so no run state was saved;
* run state: as a result every run loaded a five-day-old "previous" state (no retrain cooldown, repeated alerts);
* data freshness: the newest observation must be recent, or the forecasts are stale.

The checks only read; a failed check marks the run "degraded", is shown on the dashboard and alerts the team at
most once a day (a GitHub issue labelled `health`, or a comment on it while it is open). They never stop the
forecast.
"""

from __future__ import annotations

import os

import pandas as pd

from . import config

LOG_GROUPS = [config.RUNS_FG, config.LEDGER_FG, config.CALL_LOG_FG, config.DRIFT_LOG_FG]
MAX_DATA_AGE = pd.Timedelta(hours=3)
MAX_STATE_AGE = pd.Timedelta(hours=6)  # run state is readable ~1 h after a run (hourly materialization)


def check_secrets(in_actions: bool | None = None) -> list[dict]:
    in_actions = bool(os.getenv("GITHUB_ACTIONS")) if in_actions is None else in_actions
    required = {"HOPSWORKS_API_KEY": config.HOPSWORKS_API_KEY,
                "GROQ_API_KEY": config.GROQ_API_KEY}
    if in_actions:
        required["GITHUB_TOKEN"] = config.GITHUB_TOKEN
    return [{"check": f"secret:{k}", "ok": bool(v), "detail": "set" if v else "missing: add it as a secret"}
            for k, v in required.items()]


def check_freshness(context: pd.DataFrame, now: pd.Timestamp) -> dict:
    if context is None or context.empty:
        return {"check": "data_freshness", "ok": False, "detail": "no feature rows"}
    newest = pd.to_datetime(context["timestamp"], utc=True).max()
    age = now - newest
    return {"check": "data_freshness", "ok": age <= MAX_DATA_AGE,
            "detail": f"newest observation {newest:%Y-%m-%d %H:%M} UTC ({age.total_seconds() / 3600:.1f} h old)"}


def check_run_state(previous: dict, now: pd.Timestamp) -> dict:
    run_at = (previous or {}).get("run_at")
    if not run_at:
        return {"check": "run_state", "ok": True, "detail": "no previous run state with a timestamp"}
    age = now - pd.Timestamp(run_at)
    return {"check": "run_state", "ok": age <= MAX_STATE_AGE,
            "detail": f"previous saved state is from {pd.Timestamp(run_at):%Y-%m-%d %H:%M} UTC "
                      f"({age.total_seconds() / 3600:.1f} h old)"}


def run_checks(store, context: pd.DataFrame, previous: dict, now: pd.Timestamp) -> dict:
    checks = check_secrets() + [check_freshness(context, now), check_run_state(previous, now)]
    if hasattr(store, "materialization_status"):
        try:
            checks += store.materialization_status(LOG_GROUPS)
        except Exception as e:  # noqa: BLE001 - a health check must never stop the run
            checks.append({"check": "materialization", "ok": False, "detail": f"status unavailable: {e}"[:200]})
    failed = [c for c in checks if not c["ok"]]
    return {"status": "degraded" if failed else "ok", "checked_at": str(now), "checks": checks,
            "failed": [c["check"] for c in failed]}
