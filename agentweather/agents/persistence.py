"""Loading the previous run's state and writing the agent logs to the feature store."""

from __future__ import annotations

import json
import logging

import pandas as pd

from .. import config
from ..store import prepare_for_store

log = logging.getLogger(__name__)


def _json(o) -> str:
    return json.dumps(o, default=str, ensure_ascii=False)


def load_previous_state(store, now: pd.Timestamp) -> dict:
    """State saved by the most recent run in the last 3 days ({} if none)."""
    try:
        runs = store.read_since(config.RUNS_FG, "run_at", now - pd.Timedelta(days=3))
    except Exception as e:  # noqa: BLE001 - a missing/unreadable log must not stop forecasting
        log.warning("Could not read previous agent state: %s", e)
        return {}
    if runs is None or runs.empty:
        return {}
    latest = runs.sort_values("run_at").iloc[-1]
    try:
        return json.loads(latest["state_json"])
    except (TypeError, ValueError):
        return {}


def ledger_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def calls_frame(calls: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(calls)


def run_record(state: dict, calls: list[dict]) -> pd.DataFrame:
    alerts = state.get("alerts", [])
    report = state.get("report") or {}
    retrain = state.get("retrain") or {}
    previous = state.get("previous") or {}
    persisted = {
        "active_alerts": {a["key"]: a for a in alerts},
        "last_report_at": report.get("written_at") or previous.get("last_report_at"),
        "last_retrain_at": retrain.get("triggered_at") or previous.get("last_retrain_at"),
        "base_time": str(state.get("base_time")),
        "run_at": str(state["run_at"]),
        "health": state.get("health"),
        "last_health_alert_at": (state.get("health") or {}).get("alerted_at") or previous.get("last_health_alert_at"),
    }
    return pd.DataFrame([{
        "run_id": state["run_id"], "run_at": state["run_at"], "city": config.CITY, "mode": state.get("mode", ""),
        "base_time": state.get("base_time"), "n_alerts": len(alerts),
        "new_alerts": _json(state.get("new_alert_keys", [])), "alerts_json": _json(alerts),
        "report_written": bool(report), "report_headline": report.get("headline", ""),
        "report_text": report.get("text", ""), "report_source": report.get("source", ""),
        "drift_json": _json(state.get("drift_rows", [])), "retrain_triggered": bool(retrain.get("triggered")),
        "n_llm_calls": len(calls), "n_llm_failures": sum(c["status"] != "ok" for c in calls),
        "errors": _json(state.get("errors", [])), "state_json": _json(persisted),
    }])


def write_logs(store, state: dict, calls: list[dict], materialize: bool = False) -> None:
    """Forecast ledger, agent call log, drift log and the run record (alerts, report, persisted state)."""
    writes = [
        (config.LEDGER_FG, ledger_frame(state.get("ledger_rows", [])), ["run_id", "metric", "target_unix"],
         "made_at", "Forecast ledger: every 24h-ahead forecast (run, base hour, target hour, metric, value, model)."),
        (config.CALL_LOG_FG, calls_frame(calls), ["call_id"], "called_at",
         "Every LLM call by the agents: prompt, response, latency, status. status != ok is the failure log."),
        (config.DRIFT_LOG_FG, pd.DataFrame(state.get("drift_rows", [])), ["run_id", "metric", "drift_type"],
         "checked_at", "Drift checks: time, metric, drift type, score, threshold, action taken."),
        (config.RUNS_FG, run_record(state, calls), ["run_id"], "run_at",
         "One row per agent-graph run: alerts, weather report and the state passed to the next run."),
    ]
    for name, df, pk, event_time, desc in writes:
        if df.empty:
            continue
        try:
            store.insert(name, prepare_for_store(df), pk, event_time, desc, materialize=materialize)
        except Exception as e:  # noqa: BLE001 - keep writing the other logs
            log.error("Failed to write %s: %s", name, e)
