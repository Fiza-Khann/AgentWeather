import numpy as np
import pandas as pd
import pytest

from agentweather import config
from agentweather.features import (
    add_targets,
    build_features,
    feature_columns,
    impute,
    wind_components,
    wind_direction_from_uv,
)
from agentweather.modeling import time_split
from agentweather.sources import fuse


def make_raw(hours=24 * 5, start="2024-01-01"):
    ts = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"timestamp": ts, "city": "Testville"})
    for col in config.OBS_COLUMNS:
        df[col] = rng.uniform(1, 50, hours)
    df["wind_direction"] = rng.uniform(0, 360, hours)
    df["humidity"] = rng.uniform(10, 90, hours)
    return df


def test_impute_fills_gaps_and_flags_them():
    raw = make_raw()
    raw.loc[10:12, "temperature"] = np.nan          # short gap -> interpolation
    raw.loc[40, "precipitation"] = np.nan           # precip -> 0
    raw = raw.drop(index=[50, 51])                  # missing rows -> re-indexed
    out = impute(raw)
    assert len(out) == 24 * 5
    assert out[config.OBS_COLUMNS].notna().all().all()
    assert out.loc[40, "precipitation"] == 0
    assert out.loc[11, "imputed_temperature"] == 1
    assert out.loc[50, "n_imputed"] == len(config.OBS_COLUMNS)


def test_short_gap_is_linear():
    raw = make_raw()
    raw.loc[9, "temperature"], raw.loc[11, "temperature"] = 10.0, 20.0
    raw.loc[10, "temperature"] = np.nan
    assert impute(raw).loc[10, "temperature"] == pytest.approx(15.0)


def test_features_have_no_future_leakage():
    raw = make_raw()
    feats = build_features(raw, drop_warmup=False)
    # lag-1 feature at row i must equal the observation at row i-1
    assert feats["temperature_lag_1h"].iloc[30] == pytest.approx(feats["temperature"].iloc[29])
    # rolling mean of row i only uses rows <= i
    expected = feats["aqi"].iloc[7:10].mean()
    assert feats["aqi_roll_mean_3h"].iloc[9] == pytest.approx(expected)


def test_build_features_drops_warmup_and_is_complete():
    feats = build_features(make_raw())
    cols = feature_columns(feats)
    assert len(feats) == 24 * 5 - 24
    assert feats[cols].notna().all().all()


def test_targets_shift_24h_and_respect_gaps():
    feats = build_features(make_raw(hours=24 * 6))
    feats = feats.drop(index=feats.index[30])  # a missing hour in the store
    t = add_targets(feats)
    row = t.iloc[0]
    future = t[t["timestamp"] == row["timestamp"] + pd.Timedelta(hours=24)].iloc[0]
    assert row["target_temperature"] == pytest.approx(future["temperature"])
    # the newest 24 hours have no target
    assert t["target_temperature"].tail(24).isna().all()
    # the hour whose future was missing must not borrow a neighbour's value
    missing_ts = feats["timestamp"].iloc[0] + pd.Timedelta(hours=30)
    src = t[t["timestamp"] == missing_ts - pd.Timedelta(hours=24)]
    assert src["target_temperature"].isna().all()


def test_wind_roundtrip():
    speed = pd.Series([10.0, 5.0, 3.0, 8.0])
    direction = pd.Series([0.0, 90.0, 225.0, 359.0])
    u, v = wind_components(speed, direction)
    np.testing.assert_allclose(wind_direction_from_uv(u, v), direction, atol=1e-6)


def test_fuse_uses_source_priority_for_uv():
    ts = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    weather = pd.DataFrame({"timestamp": ts, "uv_index_weather": [1.0, np.nan, np.nan]})
    air = pd.DataFrame({"timestamp": ts, "uv_index_cams": [9.0, 2.0, np.nan]})
    out = fuse(weather, air)
    assert out["uv_index"].tolist()[:2] == [1.0, 2.0]
    assert out["uv_source"].tolist() == ["weather", "cams", "missing"]


def test_time_split_is_chronological_with_gap():
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=1000, freq="h", tz="UTC")})
    s = time_split(df)
    assert s.train["timestamp"].max() < s.val["timestamp"].min() - pd.Timedelta(hours=23)
    assert s.val["timestamp"].max() < s.test["timestamp"].min() - pd.Timedelta(hours=23)
