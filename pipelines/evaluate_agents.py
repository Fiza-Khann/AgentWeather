"""Agent performance evaluation (alert quality, drift detection, LLM reliability) for the final report.

Writes reports/agent_evaluation.md and reports/agent_evaluation.json.

Run:  python -m pipelines.evaluate_agents [--live-days 30]
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from agentweather import config, evaluation
from agentweather.dashboard_data import MODEL_TARGETS, call_log, drift_log
from agentweather.modeling import time_split
from agentweather.registry import get_registry
from agentweather.store import get_store

from .common import setup_logging
from .training_pipeline import load_labeled

log = logging.getLogger("evaluation")
OUT = config.ROOT / "reports"


def markdown(df: pd.DataFrame, digits: int = 3) -> str:
    if df is None or df.empty:
        return "_no data_\n"

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def run(live_days: int = 30) -> dict:
    store, registry = get_store(), get_registry()
    df = load_labeled()
    test = time_split(df).test
    champions = {t: registry.load_champion(t) for t in MODEL_TARGETS}
    reference, _ = registry.load_champion("drift_reference")

    # Forecast over all rows (statistical models need the history), then keep the test period.
    forecast = evaluation.forecast_frame(df, champions)
    test_idx = evaluation.target_index(test)
    fc_test, obs_test = forecast.loc[test_idx], evaluation.observed_frame(test)
    events, alert_summary = evaluation.alert_backtest(fc_test, obs_test)
    log.info("Alert backtest: %d days", events["window_start"].nunique() if len(events) else 0)

    psi_none = evaluation.drift_rates(evaluation.psi_backtest(test, reference))
    psi_injected = {k: evaluation.drift_rates(evaluation.psi_backtest(test, reference, shift_sd=k)) for k in (0.5, 1.0)}
    md_none = evaluation.model_drift_backtest(test, fc_test, champions)
    md_bias = {k: evaluation.model_drift_backtest(test, fc_test, champions, bias_rmse=k) for k in (1.0, 1.5)}

    calls, drifts = call_log(store, days=live_days), drift_log(store, days=live_days)
    llm = evaluation.llm_stats(calls)
    failures = calls[calls["status"] == "error"][["called_at", "agent", "model", "error"]] if len(calls) else calls
    drift_cols = ["checked_at", "metric", "drift_type", "score", "threshold", "level", "action"]
    drift_events = drifts[drifts["level"].isin(["warn", "retrain"])][drift_cols] if len(drifts) else drifts

    period = f"{test['timestamp'].min():%Y-%m-%d} → {test['timestamp'].max():%Y-%m-%d}"
    sections = [
        "# Agent evaluation\n",
        f"Test period (held out from training): **{period}**, {config.CITY}. Live logs: last {live_days} days.\n",
        "## Alert quality (backtest)\n",
        "Each day at 06:00 local the champions forecast the next 24 h. A hazard day is counted when the Alert Agent's "
        "rules fire on the forecast (alert) or on the observed values (event).\n",
        markdown(alert_summary),
        "## Data drift: PSI on rolling 7-day windows\n",
        "Thresholds are calibrated per metric on the training data (95th / 99th percentile of the PSI of its 7-day "
        f"windows, at least {config.PSI_WARN} / {config.PSI_RETRAIN}). No injected drift (false-alarm rate):\n",
        markdown(psi_none),
        *[f"\nInjected shift of {k} SD (precipitation ×{1 + k}): detection rate\n\n" + markdown(v)
          for k, v in psi_injected.items()],
        f"\n## Model drift: live RMSE / test RMSE ≥ {config.MODEL_DRIFT_RATIO} on rolling 7-day windows\n",
        "No injected drift:\n", markdown(md_none),
        *[f"\nObservations biased by {k}× test RMSE: detection rate\n\n" + markdown(v) for k, v in md_bias.items()],
        "\n## LLM calls (live agent call log)\n", markdown(llm, 1),
        f"\nTotal calls: {len(calls)}, failed calls: {len(failures)}.\n",
        "\n### Failed calls\n", markdown(failures.head(20)),
        "\n## Drift events (live drift log, level warn or retrain)\n", markdown(drift_events.tail(20)),
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "agent_evaluation.md").write_text("\n".join(sections), encoding="utf-8")
    result = {"period": period, "alerts": alert_summary.to_dict("records"), "psi_no_drift": psi_none.to_dict("records"),
              "psi_injected": {str(k): v.to_dict("records") for k, v in psi_injected.items()},
              "model_drift_no_drift": md_none.to_dict("records"),
              "model_drift_bias": {str(k): v.to_dict("records") for k, v in md_bias.items()},
              "llm": llm.to_dict("records"), "n_calls": len(calls), "n_failed_calls": len(failures),
              "n_drift_events": len(drift_events)}
    (OUT / "agent_evaluation.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    log.info("Wrote %s", OUT / "agent_evaluation.md")
    return result


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--live-days", type=int, default=30)
    run(p.parse_args().live_days)
