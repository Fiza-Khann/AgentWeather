"""Backfill historical data with the same feature logic as the hourly pipeline.

Run:  python -m pipelines.backfill --start 2023-01-01
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from agentweather import sources
from agentweather.store import get_store

from .common import setup_logging, write_raw_and_features

log = logging.getLogger("backfill")


def run(start: date, end: date) -> None:
    weather, air = sources.fetch_history(start, end)
    raw = sources.fuse(weather, air, until=sources.current_hour())
    log.info("Backfill fetched %d rows (%s -> %s)", len(raw), raw["timestamp"].min(), raw["timestamp"].max())
    feats = write_raw_and_features(get_store(), raw)
    log.info("Stored %d feature rows", len(feats))


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    # CAMS air-quality history on Open-Meteo starts in Aug 2022.
    p.add_argument("--start", type=date.fromisoformat, default=date(2023, 1, 1))
    p.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    a = p.parse_args()
    run(a.start, a.end)
