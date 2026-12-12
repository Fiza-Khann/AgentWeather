"""Forecast Agent: latest features + champion models -> next-24h forecast for every metric.

Each champion maps the feature row at hour t to the value at t+24h. Applying it to the newest 24 hours
(t-23 ... t) gives the whole next-24h trajectory (t+1 ... t+24), every point a 24h-ahead forecast.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .. import config
from ..features import to_unix_seconds, wind_direction_from_uv
from ..modeling import CLASSIFICATION_TARGETS, QUANTILE_TARGETS, REGRESSION_TARGETS

log = logging.getLogger(__name__)

OUTPUT_METRICS = ["aqi", "temperature", "precipitation", "rain_probability", "humidity", "humidity_upper",
                  "uv_index", "wind_speed", "wind_direction"]
OPTIONAL_TARGETS = list(QUANTILE_TARGETS)  # used when a champion exists; no error before the first training


def make_forecast_node(load_champions):
    """``load_champions()`` -> {target: (forecaster, meta)}; injected so tests can use local models."""

    def forecast_agent(state: dict) -> dict:
        ctx = state["context"].sort_values("timestamp").reset_index(drop=True)
        champions = load_champions()
        last = ctx.tail(config.HORIZON_HOURS)
        base_time = last["timestamp"].iloc[-1]
        target_times = pd.DatetimeIndex(last["timestamp"] + pd.Timedelta(hours=config.HORIZON_HOURS),
                                        name="target_time")
        out = pd.DataFrame(index=target_times)
        errors, meta_out = list(state.get("errors", [])), {}

        for target in REGRESSION_TARGETS + CLASSIFICATION_TARGETS + OPTIONAL_TARGETS:
            model, meta = champions.get(target, (None, None))
            if model is None:
                if target not in OPTIONAL_TARGETS:
                    errors.append(f"forecast: no champion model for {target}")
                continue
            try:
                out[target] = model.predict(ctx, target)[-config.HORIZON_HOURS:]
                meta_out[target] = {k: meta.get(k) for k in ("model_type", "family", "version", "trained_until",
                                                            "test_metrics", "naive_test_metrics")}
            except Exception as e:  # noqa: BLE001 - one broken model must not stop the others
                log.exception("Forecast failed for %s", target)
                errors.append(f"forecast: {target}: {type(e).__name__}: {e}")

        if {"wind_u", "wind_v"} <= set(out):
            out["wind_direction"] = wind_direction_from_uv(out["wind_u"].to_numpy(), out["wind_v"].to_numpy())
        if "rain" in out:
            out["rain_probability"] = out.pop("rain")
        if {"humidity", "humidity_upper"} <= set(out):  # a quantile below the mean forecast is not an upper bound
            out["humidity_upper"] = np.maximum(out["humidity_upper"], out["humidity"])
        out = out[[m for m in OUTPUT_METRICS if m in out]]

        model_for = {m: m for m in OUTPUT_METRICS}
        model_for.update({"rain_probability": "rain", "wind_direction": "wind_u", "humidity_upper": "humidity_upper"})
        rows = []
        for target_time, row in out.iterrows():
            for metric, value in row.items():
                if np.isnan(value):
                    continue
                meta = meta_out.get(model_for[metric], {})
                rows.append({
                    "run_id": state["run_id"], "made_at": state["run_at"], "city": config.CITY,
                    "base_time": target_time - pd.Timedelta(hours=config.HORIZON_HOURS), "target_time": target_time,
                    "target_unix": int(to_unix_seconds(pd.Series([target_time])).iloc[0]),
                    "horizon_hours": config.HORIZON_HOURS, "metric": metric, "forecast": float(value),
                    "model_type": str(meta.get("model_type")), "model_version": int(meta.get("version") or 0),
                })
        log.info("Forecast Agent: %d forecasts for %s -> %s", len(rows), target_times[0], target_times[-1])
        return {"base_time": base_time, "forecast": out, "ledger_rows": rows, "model_meta": meta_out,
                "errors": errors}

    return forecast_agent
