"""Data sources.

Two independent sources are used and fused per timestamp:

* Open-Meteo weather (NWP model data) -> temperature, humidity, precipitation, wind, pressure, UV...
  - live:      api.open-meteo.com/v1/forecast with ``past_days``
  - backfill:  historical-forecast-api.open-meteo.com (same models, archived), so training and
               serving data come from the same distribution.
* Open-Meteo air quality (Copernicus CAMS) -> US AQI, pollutants and a second UV estimate.

Both are free and need no API key.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger(__name__)

WEATHER_LIVE_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "dew_point_2m": "dew_point",
    "precipitation": "precipitation",
    "cloud_cover": "cloud_cover",
    "pressure_msl": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "wind_gusts_10m": "wind_gusts",
    "uv_index": "uv_index_weather",
}

AIR_VARS = {
    "us_aqi": "aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "carbon_monoxide": "co",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "sulphur_dioxide": "so2",
    "uv_index": "uv_index_cams",
}

_session: requests.Session | None = None


def _http() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _session = s
    return _session


def _get_hourly(url: str, variables: dict[str, str], **params) -> pd.DataFrame:
    query = {
        "latitude": config.LAT,
        "longitude": config.LON,
        "hourly": ",".join(variables),
        "timezone": "GMT",
        "wind_speed_unit": "kmh",
        **params,
    }
    resp = _http().get(url, params=query, timeout=60)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame(hourly).rename(columns=variables)
    df["timestamp"] = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
    return df


def _date_chunks(start: date, end: date, days: int = 90):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=days - 1), end)
        yield cur, nxt
        cur = nxt + timedelta(days=1)


# --- public API ---------------------------------------------------------------

def fetch_recent(past_days: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last ``past_days`` of hourly data from both sources (live endpoints)."""
    weather = _get_hourly(WEATHER_LIVE_URL, WEATHER_VARS, past_days=past_days, forecast_days=1)
    air = _get_hourly(AIR_QUALITY_URL, AIR_VARS, past_days=past_days, forecast_days=1)
    return weather, air


def fetch_history(start: date, end: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical hourly data from both sources, fetched in 90-day chunks."""
    w_parts, a_parts = [], []
    for s, e in _date_chunks(start, end):
        log.info("Fetching history %s -> %s", s, e)
        rng = {"start_date": s.isoformat(), "end_date": e.isoformat()}
        w_parts.append(_get_hourly(WEATHER_HIST_URL, WEATHER_VARS, **rng))
        a_parts.append(_get_hourly(AIR_QUALITY_URL, AIR_VARS, **rng))
    return pd.concat(w_parts, ignore_index=True), pd.concat(a_parts, ignore_index=True)


def fuse(weather: pd.DataFrame, air: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Time-align both sources into one record per hour.

    Fusion strategy:
    * Each source owns its own variables (no overlap) -> outer join on timestamp.
    * UV index is reported by both: the weather model is the primary source, CAMS fills its gaps
      (source priority). ``uv_source`` records which one was used.
    * Rows after ``until`` (i.e. model forecasts, not observations) are dropped.
    """
    df = pd.merge(weather, air, on="timestamp", how="outer").sort_values("timestamp")
    df = df.drop_duplicates("timestamp", keep="last")

    primary, secondary = df["uv_index_weather"], df["uv_index_cams"]
    df["uv_index"] = primary.combine_first(secondary)
    df["uv_source"] = "weather"
    df.loc[primary.isna() & secondary.notna(), "uv_source"] = "cams"
    df.loc[primary.isna() & secondary.isna(), "uv_source"] = "missing"
    df = df.drop(columns=["uv_index_weather", "uv_index_cams"])

    if until is not None:
        df = df[df["timestamp"] <= until]

    df.insert(0, "city", config.CITY)
    return df.reset_index(drop=True)


def current_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("h")
