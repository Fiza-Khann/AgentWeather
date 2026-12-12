"""The one state shared by all agent nodes of the graph."""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class AgentState(TypedDict, total=False):
    # run metadata
    run_id: str
    run_at: pd.Timestamp
    mode: str                     # hourly | daily | manual
    force_report: bool

    # inputs
    context: pd.DataFrame         # latest feature rows (>= 8 days, hourly), the same rows the ingestion just stored
    previous: dict[str, Any]      # state persisted by the previous run (active alerts, last report, last retrain)

    # health check (first node)
    health: dict                  # status ok | degraded, every check with its detail, team alert if sent

    # Forecast Agent
    base_time: pd.Timestamp       # newest observed hour
    forecast: pd.DataFrame        # index: target hour (next 24 h); one column per metric
    ledger_rows: list[dict]
    model_meta: dict[str, dict]   # target -> champion metadata (type, version, test metrics)

    # Alert Agent
    alerts: list[dict]
    new_alert_keys: list[str]

    # Weather Report Agent
    report: dict | None

    # Drift Agent
    drift_rows: list[dict]
    retrain: dict

    errors: list[str]
