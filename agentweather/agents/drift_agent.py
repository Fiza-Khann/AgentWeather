"""Drift Agent: data drift + model drift checks; alerts the team and triggers retraining.

* Data drift: PSI of the last 7 days of each observed metric against the same-month training distribution.
* Model drift: RMSE of matured ledger forecasts (last 7 days) / the champion's test RMSE scaled to the season
  (``drift.seasonal_factor``, stored with the drift reference).
* Action: score >= retrain threshold -> alert the team + trigger a training run (at most once per
  RETRAIN_COOLDOWN_HOURS); data PSI >= warn threshold -> logged as a warning.
"""

from __future__ import annotations

import logging

import pandas as pd

from .. import config, notify
from ..drift import data_drift, model_drift, seasonal_factor

log = logging.getLogger(__name__)
DRIFT_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def matured_pairs(ledger: pd.DataFrame, context: pd.DataFrame, metric: str, since: pd.Timestamp) -> pd.DataFrame:
    """Forecasts for ``metric`` whose target hour is observed in ``context`` (latest forecast per hour)."""
    if ledger.empty:
        return pd.DataFrame(columns=["forecast", "actual"])
    led = ledger[ledger["metric"] == metric].copy()
    led["target_time"] = pd.to_datetime(led["target_time"], utc=True)
    led["made_at"] = pd.to_datetime(led["made_at"], utc=True)
    led = led[led["target_time"] >= since].sort_values("made_at").drop_duplicates("target_time", keep="last")
    actual = context.set_index(pd.to_datetime(context["timestamp"], utc=True))[metric].rename("actual")
    return led.set_index("target_time")[["forecast"]].join(actual, how="inner")


def make_drift_node(store, load_reference):
    def drift_agent(state: dict) -> dict:
        ctx = state["context"].sort_values("timestamp")
        now = pd.Timestamp(state["run_at"])
        since = state["base_time"] - pd.Timedelta(hours=config.DRIFT_WINDOW_HOURS)
        window = ctx[pd.to_datetime(ctx["timestamp"], utc=True) > since]
        local_time = pd.to_datetime(window["timestamp"], utc=True).dt.tz_convert(config.LOCAL_TIMEZONE)
        errors = list(state.get("errors", []))

        reference = {}
        try:
            reference = load_reference() or {}
        except Exception as e:  # noqa: BLE001
            errors.append(f"drift: could not load data-drift reference: {e}")

        try:
            ledger = store.read_since(config.LEDGER_FG, "target_time", since)
        except Exception as e:  # noqa: BLE001
            errors.append(f"drift: could not read forecast ledger: {e}")
            ledger = pd.DataFrame()
        ledger = pd.concat([ledger, pd.DataFrame(state.get("ledger_rows", []))], ignore_index=True)

        month = int(local_time.dt.month.mode().iloc[0]) if len(local_time) else int(now.month)
        rows = []
        for metric in DRIFT_METRICS:
            checks = []
            if metric in reference:
                checks.append(("data", data_drift(window[metric], local_time, reference[metric])))
            baseline = ((state.get("model_meta") or {}).get(metric) or {}).get("test_metrics", {}).get("rmse")
            factor = seasonal_factor(reference.get(metric), month)
            checks.append(("model", model_drift(matured_pairs(ledger, ctx, metric, since), baseline, factor)))
            for drift_type, res in checks:
                if res is None:
                    rows.append({"metric": metric, "drift_type": drift_type, "score": float("nan"),
                                 "threshold": float("nan"), "drifted": False, "level": "insufficient_data",
                                 "detail": ""})
                    continue
                level = ("retrain" if res["score"] >= res["threshold"] else
                         "warn" if res["score"] >= res.get("warn_threshold", float("inf")) else "ok")
                rows.append({"metric": metric, "drift_type": drift_type, "score": round(res["score"], 4),
                             "threshold": res["threshold"], "drifted": level == "retrain", "level": level,
                             "detail": str({k: v for k, v in res.items() if k not in ("score", "threshold")})})

        retrain = {"triggered": False}
        drifted = [r for r in rows if r["drifted"]]
        if drifted:
            last = (state.get("previous") or {}).get("last_retrain_at")
            cooling = last not in (None, "None") and now - pd.Timestamp(last) < pd.Timedelta(
                hours=config.RETRAIN_COOLDOWN_HOURS)
            if cooling:
                action = f"retrain_cooldown (last trigger {last})"
            else:
                summary = [f"{r['metric']} {r['drift_type']} drift: score {r['score']} >= {r['threshold']}"
                           for r in drifted]
                ok, msg = notify.trigger_retrain({"run_id": state["run_id"], "drift": summary})
                sent = notify.alert_team(f"[AgentWeather] Drift detected in {config.CITY}: retraining",
                                         "The Drift Agent detected:\n- " + "\n- ".join(summary)
                                         + f"\n\nRun: {state['run_id']} at {now}. Retraining trigger: {msg}.")
                action = f"retrain_triggered ({msg}); team: {', '.join(sent)}" if ok else f"retrain_not_sent ({msg})"
                retrain = {"triggered": ok, "triggered_at": str(now) if ok else None, "message": msg}
            for r in drifted:
                r["action"] = action
        for r in rows:
            r.setdefault("action", "warn_logged" if r["level"] == "warn" else "none")
            r.update({"run_id": state["run_id"], "checked_at": now, "city": config.CITY})

        log.info("Drift Agent: %d checks, %d drifted, retrain=%s", len(rows), len(drifted), retrain["triggered"])
        return {"drift_rows": rows, "retrain": retrain, "errors": errors}

    return drift_agent
