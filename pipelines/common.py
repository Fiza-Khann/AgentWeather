from __future__ import annotations

import logging

import pandas as pd

from agentweather import config
from agentweather.features import build_features
from agentweather.store import prepare_for_store

PRIMARY_KEY = ["city", "unix_time"]


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def write_raw_and_features(store, raw: pd.DataFrame, keep_last_hours: int | None = None) -> pd.DataFrame:
    """Store raw fused observations and the engineered features. Returns the features written."""
    raw = raw.copy()
    raw["unix_time"] = (raw["timestamp"].astype("int64") // 10**9).astype("int64")

    feats = build_features(raw)
    if keep_last_hours:
        raw = raw.tail(keep_last_hours)
        feats = feats.tail(keep_last_hours)

    store.insert(config.RAW_FG, prepare_for_store(raw), PRIMARY_KEY, "timestamp",
                 "Raw fused hourly observations (Open-Meteo weather + CAMS air quality), before imputation.")
    store.insert(config.FEATURES_FG, prepare_for_store(feats), PRIMARY_KEY, "timestamp",
                 "Imputed hourly observations with time-based and derived features.")
    return feats
