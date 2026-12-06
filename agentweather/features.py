"""Imputation, feature engineering and target creation.

Imputation strategy (documented for the report):
1. Re-index to a complete hourly grid so API gaps become explicit NaNs.
2. Precipitation: missing hours -> 0 mm (rain is rare; interpolating would invent rain).
3. Wind direction (circular): forward-fill, then back-fill (linear interpolation of angles is wrong
   across 0/360 deg).
4. Other continuous variables:
   a. short gaps (<= 6 h) -> time-based linear interpolation,
   b. longer gaps -> value from the same hour on the previous day (diurnal persistence),
   c. anything left (series edges) -> forward-fill then back-fill.
5. ``imputed_<col>`` flags and ``n_imputed`` let models and EDA see what was filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

SHORT_GAP_HOURS = 6

# Columns that get lag / rate-of-change / rolling features.
DYNAMIC_COLS = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index",
                "wind_speed", "pressure", "cloud_cover"]
LAGS = (1, 3, 6, 24)
ROLL_WINDOWS = (3, 6, 24)


def to_unix_seconds(ts: pd.Series) -> pd.Series:
    """Unit-safe epoch seconds (works for datetime64[ns] and Hopsworks' datetime64[us])."""
    return ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")


def to_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    idx = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h", name="timestamp")
    out = df.set_index("timestamp").reindex(idx)
    if "city" in out:
        out["city"] = out["city"].ffill().bfill()
    return out.reset_index()


def impute(df: pd.DataFrame) -> pd.DataFrame:
    df = to_hourly_grid(df)
    ts = df.set_index("timestamp")
    numeric = [c for c in config.OBS_COLUMNS if c in ts]
    missing = ts[numeric].isna()

    for col in numeric:
        s = ts[col]
        if col == "precipitation":
            s = s.fillna(0.0)
        elif col == "wind_direction":
            s = s.ffill().bfill()
        else:
            s = s.interpolate(method="time", limit=SHORT_GAP_HOURS, limit_area="inside")
            s = s.fillna(s.shift(24))
            s = s.ffill().bfill()
        ts[col] = s

    for col in numeric:
        ts[f"imputed_{col}"] = missing[col].astype("int8")
    ts["n_imputed"] = missing.sum(axis=1).astype("int16")
    if "uv_source" in ts:
        ts["uv_source"] = ts["uv_source"].fillna("missing")
    return ts.reset_index()


def wind_components(speed: pd.Series, direction_deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Meteorological convention: direction is where the wind blows FROM."""
    rad = np.deg2rad(direction_deg)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def wind_direction_from_uv(u, v):
    return (np.rad2deg(np.arctan2(-u, -v)) + 360.0) % 360.0


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Time-based + derived features. Input must be imputed and on an hourly grid."""
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    t = df["timestamp"].dt

    # time-based
    df["hour"] = t.hour.astype("int16")
    df["day_of_week"] = t.dayofweek.astype("int16")
    df["day_of_year"] = t.dayofyear.astype("int16")
    df["month"] = t.month.astype("int16")
    df["is_weekend"] = (t.dayofweek >= 5).astype("int8")
    hour_angle = 2 * np.pi * df["hour"] / 24
    doy_angle = 2 * np.pi * df["day_of_year"] / 365.25
    df["hour_sin"], df["hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)
    df["doy_sin"], df["doy_cos"] = np.sin(doy_angle), np.cos(doy_angle)

    # wind as vector components (direction is circular)
    df["wind_u"], df["wind_v"] = wind_components(df["wind_speed"], df["wind_direction"])

    # derived: lags, rate of change, rolling stats
    new = {}
    for col in DYNAMIC_COLS + ["wind_u", "wind_v"]:
        s = df[col]
        for lag in LAGS:
            new[f"{col}_lag_{lag}h"] = s.shift(lag)
        new[f"{col}_diff_1h"] = s.diff(1)
        new[f"{col}_diff_3h"] = s.diff(3)
        new[f"{col}_diff_24h"] = s.diff(24)
        for w in ROLL_WINDOWS:
            new[f"{col}_roll_mean_{w}h"] = s.rolling(w, min_periods=w).mean()
        new[f"{col}_roll_std_24h"] = s.rolling(24, min_periods=24).std()
    new["precipitation_roll_sum_24h"] = df["precipitation"].rolling(24, min_periods=24).sum()
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    df["unix_time"] = to_unix_seconds(df["timestamp"])
    return df


def build_features(raw: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """raw fused observations -> imputed feature table (one row per hour)."""
    feats = add_features(impute(raw))
    if drop_warmup:
        warmup = max(max(LAGS), max(ROLL_WINDOWS))
        feats = feats.iloc[warmup:]
    return feats.reset_index(drop=True)


def add_targets(df: pd.DataFrame, horizon: int = config.HORIZON_HOURS) -> pd.DataFrame:
    """Targets = observations shifted ``horizon`` hours into the future.

    Rows are re-indexed onto a full hourly grid first, so a missing hour in the store can never make
    a shift pair two observations that are not exactly ``horizon`` hours apart. The newest
    ``horizon`` rows get NaN targets and are only used for forecasting.
    """
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    grid = df.set_index("timestamp").asfreq("h")
    for m in ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_u", "wind_v"]:
        grid[f"target_{m}"] = grid[m].shift(-horizon)
    grid["target_wind_direction"] = grid["wind_direction"].shift(-horizon)
    future_precip = grid["precipitation"].shift(-horizon)
    grid["target_rain"] = (future_precip > config.RAIN_THRESHOLD_MM).astype("float").where(future_precip.notna())
    grid = grid[grid["unix_time"].notna()]  # drop rows that only exist because of the re-index
    return grid.reset_index()


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"timestamp", "unix_time", "city", "uv_source"}
    return [c for c in df.columns
            if c not in excluded and not c.startswith("target_") and pd.api.types.is_numeric_dtype(df[c])]
