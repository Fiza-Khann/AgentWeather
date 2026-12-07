from __future__ import annotations

import logging

import pandas as pd

from agentweather import config
from agentweather.features import build_features, to_unix_seconds
from agentweather.store import prepare_for_store

PRIMARY_KEY = ["city", "unix_time"]


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def write_raw_and_features(store, raw: pd.DataFrame, keep_last_hours: int | None = None,
                           materialize: bool = True) -> pd.DataFrame:
    """Store raw fused observations and the engineered features (only the newest ``keep_last_hours`` rows).

    Returns all computed feature rows, so the agents can use the full recent window without reading it back.
    """
    raw = raw.copy()
    raw["unix_time"] = to_unix_seconds(raw["timestamp"])

    feats = build_features(raw)
    raw_out, feats_out = (raw.tail(keep_last_hours), feats.tail(keep_last_hours)) if keep_last_hours else (raw, feats)

    store.insert(config.RAW_FG, prepare_for_store(raw_out), PRIMARY_KEY, "timestamp",
                 "Raw fused hourly observations (Open-Meteo weather + CAMS air quality), before imputation.",
                 materialize=materialize)
    store.insert(config.FEATURES_FG, prepare_for_store(feats_out), PRIMARY_KEY, "timestamp",
                 "Imputed hourly observations with time-based and derived features.", materialize=materialize)
    return feats
