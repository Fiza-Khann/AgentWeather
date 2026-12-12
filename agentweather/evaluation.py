"""Agent performance evaluation for the final report.

* Alert quality: backtest of the Alert Agent's hazard rules on the held-out test period. Each day the champion models
  forecast the next 24 h (as the Forecast Agent does at 06:00 local), hazards are detected on the forecast and on what
  was observed in the same 24 h, and the two are compared (precision / recall per hazard metric).
* Drift detection: false-alarm rate of the Drift Agent's checks on the test period (no drift injected), and the
  detection rate when a known shift is injected.
* LLM: call outcomes, fallbacks and latency from the agent call log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, hazards
from .drift import data_drift, model_drift, rolling_windows, seasonal_factor
from .features import wind_direction_from_uv

HAZARD_METRICS = ["aqi", "temperature", "heat_index", "uv_index", "wind_speed", "precipitation", "humidity"]
DRIFT_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed"]


def target_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(df["timestamp"] + pd.Timedelta(hours=config.HORIZON_HOURS), name="target_time")


def forecast_frame(df: pd.DataFrame, champions: dict) -> pd.DataFrame:
    """24h-ahead forecasts of every champion over ``df``, indexed by target time (as the Forecast Agent outputs)."""
    out = pd.DataFrame(index=target_index(df))
    for target, (model, _meta) in champions.items():
        if model is not None:
            out[target] = model.predict(df, target)
    if {"wind_u", "wind_v"} <= set(out):
        out["wind_direction"] = wind_direction_from_uv(out["wind_u"].to_numpy(), out["wind_v"].to_numpy())
    if {"humidity", "humidity_upper"} <= set(out):  # same rule as the Forecast Agent
        out["humidity_upper"] = np.maximum(out["humidity_upper"], out["humidity"])
    return out


def observed_frame(df: pd.DataFrame, metrics=("aqi", "temperature", "precipitation", "humidity", "uv_index",
                                              "wind_speed")) -> pd.DataFrame:
    return pd.DataFrame({m: df[f"target_{m}"].to_numpy() for m in metrics}, index=target_index(df))


def daily_windows(index: pd.DatetimeIndex, origin_hour: int = config.REPORT_LOCAL_HOUR) -> list[pd.DatetimeIndex]:
    """Complete 24 h target windows starting the hour after ``origin_hour`` local time each day."""
    local = index.tz_convert(config.LOCAL_TIMEZONE)
    starts = index[local.hour == (origin_hour + 1) % 24]
    windows = []
    for s in starts:
        w = index[(index >= s) & (index < s + pd.Timedelta(hours=config.HORIZON_HOURS))]
        if len(w) == config.HORIZON_HOURS:
            windows.append(w)
    return windows


def alert_backtest(forecast: pd.DataFrame, observed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-window events, per-metric summary).

    A window is positive for a metric when ``hazards.detect`` raises any hazard for it. ``level_match`` is whether the
    forecast reached the same level as the observation, counted on true positives.
    """
    rows = []
    for w in daily_windows(forecast.index.intersection(observed.index)):
        f = {h.metric: h for h in hazards.detect(forecast.loc[w])}
        o = {h.metric: h for h in hazards.detect(observed.loc[w])}
        for metric in HAZARD_METRICS:
            fh, oh = f.get(metric), o.get(metric)
            rows.append({"window_start": w[0], "metric": metric, "forecast": fh is not None, "observed": oh is not None,
                         "forecast_level": fh.level if fh else "", "observed_level": oh.level if oh else "",
                         "level_match": bool(fh and oh and fh.level == oh.level)})
    events = pd.DataFrame(rows)
    if events.empty:
        return events, pd.DataFrame()
    summary = []
    for metric, g in events.groupby("metric", sort=False):
        tp = int((g.forecast & g.observed).sum())
        fp = int((g.forecast & ~g.observed).sum())
        fn = int((~g.forecast & g.observed).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        summary.append({"metric": metric, "days": len(g), "observed hazard days": tp + fn, "alerts": tp + fp,
                        "TP": tp, "FP": fp, "FN": fn, "precision": prec, "recall": rec,
                        "F1": 2 * prec * rec / (prec + rec) if prec + rec else np.nan,
                        "same level": g.loc[g.forecast & g.observed, "level_match"].mean() if tp else np.nan})
    return events, pd.DataFrame(summary)


def psi_backtest(df: pd.DataFrame, reference: dict, shift_sd: float = 0.0,
                 window_hours: int = config.DRIFT_WINDOW_HOURS, step_hours: int = 24) -> pd.DataFrame:
    """PSI of rolling 7-day windows per metric; ``shift_sd`` injects an additive shift of that many standard
    deviations (precipitation: multiplied by ``1 + shift_sd`` instead, as it is mostly zero)."""
    local = df["timestamp"].dt.tz_convert(config.LOCAL_TIMEZONE)
    rows = []
    for metric in DRIFT_METRICS:
        values = df[metric].astype(float)
        if shift_sd:
            values = values * (1 + shift_sd) if metric == "precipitation" else values + shift_sd * values.std()
        for mask in rolling_windows(df["timestamp"], window_hours, step_hours):
            res = data_drift(values[mask], local[mask], reference.get(metric, {}))
            if res:
                rows.append({"metric": metric, "end": df["timestamp"][mask].max(), "psi": res["score"],
                             "warn": res["warn_threshold"], "retrain": res["threshold"]})
    return pd.DataFrame(rows)


def drift_rates(psi_frame: pd.DataFrame) -> pd.DataFrame:
    """Share of windows at or above the warn / retrain thresholds the Drift Agent uses."""
    f = psi_frame.assign(is_warn=psi_frame["psi"] >= psi_frame["warn"],
                         is_retrain=psi_frame["psi"] >= psi_frame["retrain"])
    g = f.groupby("metric", sort=False)
    return pd.DataFrame({"windows": g.size(), "median PSI": g["psi"].median(), "warn at": g["warn"].first(),
                         "retrain at": g["retrain"].first(), "≥ warn": g["is_warn"].mean(),
                         "≥ retrain": g["is_retrain"].mean()}).reset_index()


def model_drift_backtest(df: pd.DataFrame, forecast: pd.DataFrame, champions: dict, bias_rmse: float = 0.0,
                         window_hours: int = config.DRIFT_WINDOW_HOURS, step_hours: int = 24,
                         reference: dict | None = None) -> pd.DataFrame:
    """Share of rolling windows where the Drift Agent would flag model drift; ``bias_rmse`` adds a bias of that many
    test RMSEs to the observations (e.g. a sensor offset or a regime change the model has not seen).
    With ``reference`` (the drift reference) the baseline is scaled by the seasonal factor, as the Drift Agent does."""
    observed = observed_frame(df)
    rows = []
    for metric in DRIFT_METRICS:
        model, meta = champions.get(metric, (None, None))
        if model is None or metric not in forecast:
            continue
        base = (meta.get("test_metrics") or {}).get("rmse")
        pairs = pd.DataFrame({"forecast": forecast[metric], "actual": observed[metric] + bias_rmse * (base or 0)})
        ts = pd.Series(pairs.index, index=pairs.index)
        months = ts.dt.tz_convert(config.LOCAL_TIMEZONE).dt.month
        scores = []
        for m in rolling_windows(ts, window_hours, step_hours):
            factor = seasonal_factor((reference or {}).get(metric), int(months[m].mode().iloc[0])) if reference else 1.0
            if r := model_drift(pairs[m.to_numpy()], base, factor):
                scores.append(r["score"])
        if scores:
            s = np.asarray(scores)
            rows.append({"metric": metric, "windows": len(s), "median ratio": float(np.median(s)),
                         "flagged": float((s >= config.MODEL_DRIFT_RATIO).mean())})
    return pd.DataFrame(rows)


def llm_stats(calls: pd.DataFrame) -> pd.DataFrame:
    """Per agent: LLM attempts, successes, errors, template fallbacks and latency of successful calls."""
    if calls.empty:
        return pd.DataFrame()
    rows = []
    for agent, g in calls.groupby("agent"):
        llm = g[g["status"] != "fallback"]
        ok = llm[llm["status"] == "ok"]
        rows.append({"agent": agent, "LLM attempts": len(llm), "ok": len(ok),
                     "errors": int((llm.status == "error").sum()),
                     "error rate": (llm.status == "error").mean() if len(llm) else np.nan,
                     "answered by fallback model": int((ok["model"] != config.LLM_MODELS[0]).sum()),
                     "template fallbacks": int((g["status"] == "fallback").sum()),
                     "latency p50 ms": ok["latency_ms"].median(), "latency p95 ms": ok["latency_ms"].quantile(0.95)})
    return pd.DataFrame(rows)
