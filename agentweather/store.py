"""Feature-store abstraction.

* ``HopsworksStore`` is used whenever ``HOPSWORKS_API_KEY`` is set (always in GitHub Actions).
* ``LocalStore`` writes Parquet files under ``data/feature_store`` for offline development.

Both upsert on the primary key, so re-running a pipeline for the same hours is idempotent.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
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
               description: str = "", version: int = config.FG_VERSION, materialize: bool = True) -> None:
        if df.empty:
            return
        path = self._path(name, version)
        if path.exists():
            df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
        df = df.drop_duplicates(primary_key, keep="last")
        if event_time:
            df = df.sort_values(event_time)
        df.to_parquet(path, index=False)
        log.info("LocalStore: %s now has %d rows", path.name, len(df))

    def put_json(self, key: str, obj) -> None:
        (self.root / f"{key}.json").write_text(json.dumps(obj, default=str), encoding="utf-8")

    def get_json(self, key: str):
        path = self.root / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def read(self, name: str, version: int = config.FG_VERSION) -> pd.DataFrame:
        path = self._path(name, version)
        if not path.exists():
            raise FileNotFoundError(f"No local feature group {path}. Run the backfill first.")
        return pd.read_parquet(path)

    def read_columns(self, name: str, columns: list[str], version: int = config.FG_VERSION) -> pd.DataFrame:
        return self.read(name, version)[columns]

    def read_since(self, name: str, time_col: str, since: pd.Timestamp,
                   version: int = config.FG_VERSION) -> pd.DataFrame:
        """Rows with ``time_col >= since``; empty frame if the group does not exist yet."""
        try:
            df = self.read(name, version)
        except FileNotFoundError:
            return pd.DataFrame()
        return df[pd.to_datetime(df[time_col], utc=True) >= since].reset_index(drop=True)


_project = None


def hopsworks_login():
    """Log in once per process and reuse the project handle."""
    global _project
    if _project is None:
        import hopsworks  # heavy import, only when needed

        kwargs = {
            "api_key_value": config.HOPSWORKS_API_KEY,
            # The default cert folder is "/tmp", which does not exist on Windows.
            "cert_folder": str(Path(tempfile.gettempdir()) / "hopsworks_certs"),
        }
        if config.HOPSWORKS_PROJECT:
            kwargs["project"] = config.HOPSWORKS_PROJECT
        _project = hopsworks.login(**kwargs)
    return _project


STUCK_AFTER = pd.Timedelta(hours=2)  # a materialization run older than this and unfinished is stuck
FAILED_STATES = {"FAILED", "FRAMEWORK_FAILURE"}
SNAPSHOT_DIR = "Resources/agentweather"


class HopsworksStore:
    def __init__(self):
        self.project = hopsworks_login()
        self.fs = self.project.get_feature_store()
        self._scheduled: set[str] = set()

    def _fg(self, name, version, primary_key=None, event_time=None, description=""):
        return self.fs.get_or_create_feature_group(
            name=name, version=version, primary_key=primary_key or [], event_time=event_time,
            description=description, online_enabled=False, statistics_config=False,
            # All groups use Hudi (5.x defaults new groups to Delta, which needs the extra `deltalake` package).
            time_travel_format="HUDI",
        )

    def insert(self, name: str, df: pd.DataFrame, primary_key: list[str], event_time: str | None = None,
               description: str = "", version: int = config.FG_VERSION, materialize: bool = True,
               attempts: int = 3) -> None:
        """Upsert ``df``.

        ``materialize=True``: start the Spark materialization job and wait for it (backfill, one-off writes).
        ``materialize=False``: only queue the rows; the group's scheduled job writes them to offline storage
        (see ``config.MATERIALIZATION_SCHEDULES``). Used by the hourly job to stay within the CPU quota.
        """
        if df.empty:
            return
        options = ({"wait_for_job": True} if materialize
                   else {"start_offline_materialization": False, "wait_for_job": False})
        for attempt in range(1, attempts + 1):
            try:
                fg = self._fg(name, version, primary_key, event_time, description)
                fg.insert(df, write_options=options)
                break
            except Exception as e:  # noqa: BLE001 - Kafka/REST hiccups: retry, then give up loudly
                if attempt == attempts:
                    raise
                log.warning("Insert into %s failed (attempt %d/%d): %s; retrying", name, attempt, attempts, e)
                time.sleep(10 * attempt)
        log.info("Hopsworks: inserted %d rows into %s v%d%s", len(df), name, version,
                 "" if materialize else " (queued for scheduled materialization)")
        if not materialize:
            self.ensure_schedule(fg)

    def ensure_schedule(self, fg) -> None:
        """Attach the staggered materialization schedule to ``fg``'s job once."""
        cron = config.MATERIALIZATION_SCHEDULES.get(fg.name)
        if not cron or fg.name in self._scheduled:
            return
        try:
            job = fg.materialization_job
            current = getattr(job.job_schedule, "cron_expression", None) if job.job_schedule else None
            if current != cron:
                job.schedule(cron_expression=cron, start_time=datetime.now(timezone.utc))
                log.info("Scheduled materialization of %s: %s (UTC)", fg.name, cron)
            if fg.statistics_config is not None and fg.statistics_config.enabled:
                # Statistics run as an extra Spark job after each materialization; nothing here uses them.
                fg.statistics_config = False
                fg.update_statistics_config()
                log.info("Disabled statistics for %s", fg.name)
            self._scheduled.add(fg.name)
        except Exception as e:  # noqa: BLE001 - never fail a pipeline because of scheduling
            log.warning("Could not schedule materialization for %s: %s", fg.name, e)

    def materialization_status(self, names: list[str], stuck_after: pd.Timedelta = STUCK_AFTER,
                               version: int = config.FG_VERSION) -> list[dict]:
        """Read-only check of each group's offline materialization job: is its newest execution stuck (not
        finished long after submission, which blocks every later scheduled run) or failed?"""
        final = {"FINISHED", "FAILED", "KILLED", "KILLED_BY_USER", "FRAMEWORK_FAILURE", "APP_MAYBE_FINISHED"}
        out, now = [], pd.Timestamp.now(tz="UTC")
        for name in names:
            try:
                executions = self.fs.get_feature_group(name, version=version).materialization_job.get_executions()
            except Exception as e:  # noqa: BLE001
                out.append({"check": f"materialization:{name}", "ok": False, "detail": f"cannot read job: {e}"[:200]})
                continue
            if not executions:
                out.append({"check": f"materialization:{name}", "ok": True, "detail": "no executions yet"})
                continue
            executions = sorted(executions, key=lambda e: pd.Timestamp(e.submission_time), reverse=True)
            newest = executions[0]
            submitted = pd.Timestamp(newest.submission_time)
            submitted = submitted.tz_localize("UTC") if submitted.tzinfo is None else submitted.tz_convert("UTC")
            state = str(newest.state).upper()
            # A single failed run is usually recovered by the next one: flag two failures in a row.
            recent = [e for e in executions if str(e.state).upper() in final][:2]
            failed = len(recent) == 2 and all(str(e.final_status).upper() == "FAILED"
                                             or str(e.state).upper() in FAILED_STATES for e in recent)
            if state not in final and now - submitted > stuck_after:
                ok, detail = False, f"stuck in {state} since {submitted:%Y-%m-%d %H:%M} UTC"
            elif failed:
                ok, detail = False, f"last two runs failed (newest {submitted:%Y-%m-%d %H:%M} UTC)"
            else:
                ok, detail = True, f"{state.lower()} ({submitted:%Y-%m-%d %H:%M} UTC)"
            out.append({"check": f"materialization:{name}", "ok": ok, "detail": detail})
        return out

    def put_json(self, key: str, obj) -> None:
        """Small JSON file in the project's Resources dataset: a REST upload, no Spark job."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{key}.json"
            path.write_text(json.dumps(obj, default=str), encoding="utf-8")
            self.project.get_dataset_api().upload(str(path), SNAPSHOT_DIR, overwrite=True)

    def get_json(self, key: str):
        api = self.project.get_dataset_api()
        remote = f"{SNAPSHOT_DIR}/{key}.json"
        if not api.exists(remote):
            return None
        with tempfile.TemporaryDirectory() as tmp:
            local = api.download(remote, tmp, overwrite=True)
            return json.loads(Path(local).read_text(encoding="utf-8"))

    def read(self, name: str, version: int = config.FG_VERSION) -> pd.DataFrame:
        return self.fs.get_feature_group(name, version=version).read()

    def read_columns(self, name: str, columns: list[str], version: int = config.FG_VERSION) -> pd.DataFrame:
        """Only ``columns``: much faster than reading all ~200 feature columns."""
        fg = self.fs.get_feature_group(name, version=version)
        return fg.select(columns).read()

    def read_since(self, name: str, time_col: str, since: pd.Timestamp,
                   version: int = config.FG_VERSION) -> pd.DataFrame:
        """Rows with ``time_col >= since``; empty frame if the group does not exist yet."""
        try:
            fg = self.fs.get_feature_group(name, version=version)
        except Exception:  # noqa: BLE001 - hsfs raises a generic RestAPIError for a missing group
            return pd.DataFrame()
        if fg is None:
            return pd.DataFrame()
        try:
            return fg.filter(fg[time_col] >= since.to_pydatetime()).read()
        except Exception as e:  # noqa: BLE001 - e.g. "No hudi properties": nothing materialized yet
            log.warning("Could not read %s yet: %s", name, str(e)[:200])
            return pd.DataFrame()


def load_snapshot(store) -> dict | None:
    """The newest run as saved by the agents' log node ({"run": run record, "ledger": its forecasts}), or None.

    Lives here, not in ``agents``, so the dashboard can read it without importing LangGraph.
    """
    if not hasattr(store, "get_json"):
        return None
    try:
        return store.get_json(config.RUN_SNAPSHOT)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not read the run snapshot: %s", e)
        return None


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
