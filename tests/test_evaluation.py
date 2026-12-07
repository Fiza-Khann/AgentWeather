import numpy as np
import pandas as pd

from agentweather import config, evaluation
from agentweather.drift import build_reference, calibrate_thresholds, data_drift


def _hourly(days: int, start="2025-06-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=24 * days, freq="h", tz="UTC")


def test_calibrated_thresholds_follow_autocorrelation():
    rng = np.random.default_rng(0)
    idx = _hourly(120)
    local = pd.Series(idx.tz_convert(config.LOCAL_TIMEZONE))
    iid = pd.Series(rng.normal(size=len(idx)))
    walk = pd.Series(np.cumsum(rng.normal(size=len(idx))) * 0.3)  # slow, autocorrelated signal
    th_iid = calibrate_thresholds(iid, local, build_reference(iid, local))
    th_walk = calibrate_thresholds(walk, local, build_reference(walk, local))
    assert th_iid["retrain"] == config.PSI_RETRAIN  # i.i.d. noise keeps the floor
    assert th_walk["retrain"] > th_iid["retrain"] and th_walk["warn"] >= config.PSI_WARN


def test_data_drift_uses_stored_thresholds():
    idx = _hourly(60)
    local = pd.Series(idx.tz_convert(config.LOCAL_TIMEZONE))
    values = pd.Series(np.random.default_rng(1).normal(size=len(idx)))
    ref = build_reference(values, local)
    ref["thresholds"] = {"warn": 1.0, "retrain": 2.0}
    res = data_drift(values[-168:], local[-168:], ref)
    assert res["threshold"] == 2.0 and res["warn_threshold"] == 1.0
    assert data_drift(values[-168:], local[-168:], ref, thresholds={})["threshold"] == config.PSI_RETRAIN


def test_alert_backtest_counts_hits_misses_and_false_alarms():
    idx = _hourly(3)
    observed = pd.DataFrame({"aqi": 60.0, "uv_index": 2.0}, index=idx)
    forecast = observed.copy()
    local = idx.tz_convert(config.LOCAL_TIMEZONE)
    hours = (local - local[0].normalize()) / pd.Timedelta(hours=1)  # local hours since the first midnight
    day1, day2 = (hours >= 7) & (hours < 31), (hours >= 31) & (hours < 55)  # 07:00 -> 07:00 windows
    observed.loc[day1, "aqi"] = 170.0  # unhealthy day, forecast only reaches "sensitive"
    forecast.loc[day1, "aqi"] = 120.0
    forecast.loc[day2, "uv_index"] = 9.0  # false UV alarm
    events, summary = evaluation.alert_backtest(forecast, observed)
    s = summary.set_index("metric")
    assert events["window_start"].nunique() == 2
    assert (s.loc["aqi", "TP"], s.loc["aqi", "same level"]) == (1, 0.0)
    assert (s.loc["uv_index", "FP"], s.loc["uv_index", "precision"]) == (1, 0.0)
