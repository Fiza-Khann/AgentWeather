"""Hourly feature pipeline: fetch -> fuse -> impute -> features -> feature store.

Run:  python -m pipelines.feature_pipeline
"""

from __future__ import annotations

import argparse
import logging

from agentweather import sources
from agentweather.store import get_store

from .common import setup_logging, write_raw_and_features

log = logging.getLogger("feature_pipeline")


def run(past_days: int = 4, keep_last_hours: int = 48, store=None, materialize: bool = True):
    # Fetch several days so lags / 24h rolling windows of the newest rows are complete,
    # then only upsert the newest ``keep_last_hours`` (older rows are already stored).
    now = sources.current_hour()
    weather, air = sources.fetch_recent(past_days=past_days)
    raw = sources.fuse(weather, air, until=now)
    log.info("Fetched %d hourly rows up to %s", len(raw), now)

    feats = write_raw_and_features(store or get_store(), raw, keep_last_hours=keep_last_hours,
                                   materialize=materialize)
    latest = feats.iloc[-1]
    log.info("Latest hour %s | AQI %.0f | T %.1f C | RH %.0f%% | wind %.1f km/h | UV %.1f",
             latest["timestamp"], latest["aqi"], latest["temperature"], latest["humidity"],
             latest["wind_speed"], latest["uv_index"])
    return feats


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--past-days", type=int, default=4)
    p.add_argument("--keep-last-hours", type=int, default=48)
    a = p.parse_args()
    run(a.past_days, a.keep_last_hours)
