"""Hourly job: ingestion (feature pipeline) followed by the agent graph.

Both run in one process: the agents get the freshly computed feature window directly, because Hopsworks
needs a few minutes to make newly inserted rows readable.

Run:  python -m pipelines.hourly [--force-report] [--skip-ingest]
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from agentweather import config, sources
from agentweather.agents import run_agents
from agentweather.features import build_features
from agentweather.registry import get_registry
from agentweather.store import get_store

from . import feature_pipeline
from .common import setup_logging

log = logging.getLogger("hourly")
CONTEXT_DAYS = 9  # 7-day drift window + 24 h warm-up for lags/rolling features + margin


def live_context() -> pd.DataFrame:
    """Recent features computed from the APIs, with the same code as the feature pipeline."""
    weather, air = sources.fetch_recent(past_days=CONTEXT_DAYS)
    return build_features(sources.fuse(weather, air, until=sources.current_hour()))


def run(mode: str = "hourly", force_report: bool = False, skip_ingest: bool = False) -> dict:
    store = get_store()
    if skip_ingest:
        context = live_context()
    else:
        # Store only the newest 48 h (older hours are already stored), keep the whole window for the agents.
        context = feature_pipeline.run(past_days=CONTEXT_DAYS, keep_last_hours=48, store=store,
                                           materialize=False)
    log.info("Agent context: %d hours (%s -> %s) for %s", len(context), context["timestamp"].min(),
             context["timestamp"].max(), config.CITY)
    return run_agents(store, get_registry(), context, mode=mode, force_report=force_report)


if __name__ == "__main__":
    setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="hourly")
    p.add_argument("--force-report", action="store_true")
    p.add_argument("--skip-ingest", action="store_true", help="do not write features; compute them live")
    a = p.parse_args()
    run(a.mode, a.force_report, a.skip_ingest)
