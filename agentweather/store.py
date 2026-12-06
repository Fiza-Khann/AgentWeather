"""Feature-store abstraction.

* ``HopsworksStore`` is used whenever ``HOPSWORKS_API_KEY`` is set (always in GitHub Actions).
* ``LocalStore`` writes Parquet files under ``data/feature_store`` for offline development.

Both upsert on the primary key, so re-running a pipeline for the same hours is idempotent.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger(__name__)


class LocalStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.DATA_DIR / "feature_store")
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, version: int) -> Path:
        return self.root / f"{name}_v{version}.parquet"

    def insert(self, name: str, df: pd.DataFrame, primary_key: list[str], event_time: str | None = None,
               description: str = "", version: int = config.FG_VERSION) -> None:
        path = self._path(name, version)
        if path.exists():
            df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
        df = df.drop_duplicates(primary_key, keep="last")
        if event_time:
            df = df.sort_values(event_time)
        df.to_parquet(path, index=False)
        log.info("LocalStore: %s now has %d rows", path.name, len(df))

    def read(self, name: str, version: int = config.FG_VERSION) -> pd.DataFrame:
        path = self._path(name, version)
        if not path.exists():
            raise FileNotFoundError(f"No local feature group {path}. Run the backfill first.")
        return pd.read_parquet(path)


class HopsworksStore:
    def __init__(self):
        import hopsworks  # heavy import, only when needed

        kwargs = {"api_key_value": config.HOPSWORKS_API_KEY}
        if config.HOPSWORKS_PROJECT:
            kwargs["project"] = config.HOPSWORKS_PROJECT
        self.project = hopsworks.login(**kwargs)
        self.fs = self.project.get_feature_store()

    def _fg(self, name, version, primary_key=None, event_time=None, description=""):
        return self.fs.get_or_create_feature_group(
            name=name, version=version, primary_key=primary_key or [], event_time=event_time,
            description=description, online_enabled=False,
        )

    def insert(self, name: str, df: pd.DataFrame, primary_key: list[str], event_time: str | None = None,
               description: str = "", version: int = config.FG_VERSION) -> None:
        fg = self._fg(name, version, primary_key, event_time, description)
        fg.insert(df, write_options={"wait_for_job": True})
        log.info("Hopsworks: inserted %d rows into %s v%d", len(df), name, version)

    def read(self, name: str, version: int = config.FG_VERSION) -> pd.DataFrame:
        return self.fs.get_feature_group(name, version=version).read()


def get_store():
    if config.HOPSWORKS_API_KEY:
        return HopsworksStore()
    if os.getenv("CI"):
        raise RuntimeError("HOPSWORKS_API_KEY is not set: add it as a GitHub Actions secret.")
    log.warning("HOPSWORKS_API_KEY not set: using the local Parquet store in %s", config.DATA_DIR)
    return LocalStore()


def prepare_for_store(df: pd.DataFrame) -> pd.DataFrame:
    """Hopsworks needs lowercase names and plain dtypes."""
    out = df.copy()
    out.columns = [c.lower() for c in out.columns]
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].astype("float64")
    return out
