"""Data access for the Streamlit dashboard (kept free of Streamlit so it can be tested)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, sources
from .eda import METRICS

FORECAST_METRICS = ["aqi", "temperature", "precipitation", "rain_probability", "humidity", "uv_index",
                    "wind_speed", "wind_direction"]
MODEL_TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_u",
                 "wind_v", "rain", "humidity_upper"]
EDA_COLUMNS = ["timestamp"] + list(METRICS) + ["wind_direction", "pm2_5", "pm10", "no2", "o3", "co", "so2",
                                                "pressure", "cloud_cover", "dew_point"]

# US EPA AQI categories: (upper bound, name, colour)
AQI_BANDS = [(50, "Good", "#00e400"), (100, "Moderate", "#ffff00"), (150, "Unhealthy for sensitive groups", "#ff7e00"),
             (200, "Unhealthy", "#ff0000"), (300, "Very unhealthy", "#8f3f97"), (10_000, "Hazardous", "#7e0023")]


COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 11.25) // 22.5) % 16]


def aqi_band(aqi: float) -> tuple[str, str]:
    for hi, name, colour in AQI_BANDS:
        if aqi <= hi:
            return name, colour
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def _snapshot(store) -> dict:
    """Newest run, saved every hour (the log tables are materialized only every 12 h)."""
    from .store import load_snapshot  # not agents.persistence: the dashboard has no LangGraph
    return load_snapshot(store) or {}


def recent_runs(store, days: int = 14, snapshot: dict | None = None) -> pd.DataFrame:
    runs = store.read_since(config.RUNS_FG, "run_at", pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days))
    runs = pd.DataFrame() if runs is None else runs
    snap = (snapshot if snapshot is not None else _snapshot(store)).get("run")
    if snap:
        row = pd.DataFrame([snap])
        runs = row if runs.empty else pd.concat([runs, row[[c for c in row if c in runs]]], ignore_index=True)
    if runs.empty:
        return pd.DataFrame()
    runs["run_at"] = _utc(runs["run_at"])
    runs = runs.drop_duplicates("run_id", keep="last")
    return runs.sort_values("run_at").reset_index(drop=True)


def latest_forecast(store, snapshot: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Newest run in the forecast ledger (or the newer hourly snapshot), pivoted to one row per target hour."""
    led = store.read_since(config.LEDGER_FG, "target_time", pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=30))
    led = pd.DataFrame() if led is None else led
    snap = (snapshot if snapshot is not None else _snapshot(store)).get("ledger")
    if snap:
        led = pd.concat([led, pd.DataFrame(snap)], ignore_index=True)
    if led.empty:
        return pd.DataFrame(), {}
    led["made_at"], led["target_time"] = _utc(led["made_at"]), _utc(led["target_time"])
    run = led.sort_values("made_at")["run_id"].iloc[-1]
    cur = led[led["run_id"] == run]
    wide = cur.pivot_table(index="target_time", columns="metric", values="forecast").sort_index()
    models = cur.drop_duplicates("metric").set_index("metric")[["model_type", "model_version"]].to_dict("index")
    return wide, {"run_id": run, "made_at": cur["made_at"].max(), "models": models}


def live_observations(past_days: int = 2) -> pd.DataFrame:
    """Recent observed hours straight from the APIs (fresher than the daily materialized store)."""
    weather, air = sources.fetch_recent(past_days=past_days)
    return sources.fuse(weather, air, until=sources.current_hour())


def eda_frame(store) -> pd.DataFrame:
    df = store.read_columns(config.FEATURES_FG, EDA_COLUMNS)
    df["timestamp"] = _utc(df["timestamp"]).astype("datetime64[ns, UTC]")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["local_time"] = df["timestamp"].dt.tz_convert(config.LOCAL_TIMEZONE)
    return df


def alerts_history(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in runs.iterrows():
        for a in json.loads(r.get("alerts_json") or "[]"):
            rows.append({"run_at": r["run_at"], "key": a["key"], "metric": a["metric"], "level": a["level"],
                         "peak_value": a["peak_value"], "peak_time": a["peak_time"], "is_new": a["is_new"],
                         "source": a.get("source"), "public": a["messages"]["public"],
                         "sensitive_groups": a["messages"]["sensitive_groups"],
                         "outdoor_workers": a["messages"]["outdoor_workers"]})
    return pd.DataFrame(rows)


def call_log(store, days: int = 14) -> pd.DataFrame:
    calls = store.read_since(config.CALL_LOG_FG, "called_at", pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days))
    if calls is None or calls.empty:
        return pd.DataFrame()
    calls["called_at"] = _utc(calls["called_at"])
    return calls.sort_values("called_at", ascending=False).reset_index(drop=True)


def drift_log(store, days: int = 14) -> pd.DataFrame:
    drift = store.read_since(config.DRIFT_LOG_FG, "checked_at", pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days))
    if drift is None or drift.empty:
        return pd.DataFrame()
    drift["checked_at"] = _utc(drift["checked_at"])
    return drift.sort_values("checked_at").reset_index(drop=True)


def model_table(metas: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for target, m in metas.items():
        if not m:
            continue
        t, n = m.get("test_metrics", {}), m.get("naive_test_metrics", {})
        rmse, naive = t.get("rmse"), n.get("rmse")
        rows.append({"target": target, "model": m.get("model_type"), "family": m.get("family"),
                     "version": m.get("version"), "test RMSE": rmse, "test MAE": t.get("mae"), "test R²": t.get("r2"),
                     "naive RMSE": naive,
                     "vs naive": f"{100 * (rmse - naive) / naive:+.1f}%" if rmse and naive else "",
                     "trained until": str(m.get("trained_until", ""))[:16]})
    return pd.DataFrame(rows)


def forecast_skill(store, days: int = 7) -> pd.DataFrame:
    """Matured ledger forecasts vs observations (fetched live) per metric: RMSE, MAE and bias."""
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    led = store.read_since(config.LEDGER_FG, "target_time", since)
    if led is None or led.empty:
        return pd.DataFrame()
    obs = live_observations(past_days=min(days + 1, 92)).set_index("timestamp")
    led["target_time"], led["made_at"] = _utc(led["target_time"]), _utc(led["made_at"])
    led = led.sort_values("made_at").drop_duplicates(["metric", "target_time"], keep="last")
    rows = []
    for metric in ["aqi", "temperature", "humidity", "uv_index", "wind_speed", "precipitation"]:
        m = led[led["metric"] == metric].set_index("target_time")[["forecast"]].join(obs[metric].rename("actual"),
                                                                                    how="inner").dropna()
        if len(m):
            err = m["forecast"] - m["actual"]
            rows.append({"metric": metric, "matured forecasts": len(m), "RMSE": float(np.sqrt((err**2).mean())),
                         "MAE": float(err.abs().mean()), "bias": float(err.mean())})
    return pd.DataFrame(rows)
