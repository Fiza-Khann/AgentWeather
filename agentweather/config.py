"""Central configuration. Everything is overridable through environment variables (.env)."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional at runtime
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("AW_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("AW_MODELS_DIR", ROOT / "models"))

# --- City -------------------------------------------------------------------
# ``or`` (not a getenv default) so empty GitHub Actions variables fall back too.
CITY = os.getenv("CITY_NAME") or "Karachi"
LAT = float(os.getenv("CITY_LAT") or "24.8607")
LON = float(os.getenv("CITY_LON") or "67.0011")

# All timestamps are stored in UTC.
HORIZON_HOURS = 24

# --- Feature store ----------------------------------------------------------
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT")

RAW_FG = "weather_raw"
FEATURES_FG = "weather_features"
FG_VERSION = int(os.getenv("FG_VERSION", "1"))

# Agent logs (also feature groups)
LEDGER_FG = "forecast_ledger"        # every forecast: run, base time, target time, metric, value, model
CALL_LOG_FG = "agent_call_log"       # every LLM call: prompt, response, latency, status (failures = failure log)
DRIFT_LOG_FG = "drift_log"           # every drift check: metric, type, score, threshold, action
RUNS_FG = "agent_runs"               # one row per graph run: alerts, report, persisted state

# Hopsworks writes inserted rows to offline storage with one Spark job per insert. The free tier allows
# 6 CPUs, so several jobs at once fail ("exceeded quota"). Hourly inserts therefore only queue rows (Kafka),
# and each group's materialization job runs on a staggered Hopsworks schedule (Quartz cron, UTC) so jobs
# (~3.5 min each) never overlap. Logs: hourly, before the next agent run. Weather: every 6 h, incl. 01:49
# and 01:55, before the 02:30 training run.
# Each run is a billed Spark job: the free tier's $10/month budget ran out on 14 Dec 2026 with four groups
# materialized hourly (~104 jobs/day). Logs now every 6 h, features and raw data once a day before the 02:30
# training run (18 jobs/day). The hourly agents and the dashboard read the newest run from a small JSON
# snapshot (``RUN_SNAPSHOT``), which needs no Spark job, so they do not wait for these schedules.
MATERIALIZATION_SCHEDULES = {
    RUNS_FG: "0 25 0/6 ? * * *",
    LEDGER_FG: "0 31 0/6 ? * * *",
    CALL_LOG_FG: "0 37 0/6 ? * * *",
    DRIFT_LOG_FG: "0 43 0/6 ? * * *",
    FEATURES_FG: "0 49 1 ? * * *",
    RAW_FG: "0 55 1 ? * * *",
}
RUN_SNAPSHOT = "latest_run"  # JSON file in the project's Resources dataset (LocalStore: data/feature_store)

# --- LLM (Alert + Weather Report agents) ------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODELS = [m for m in (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b",
                          os.getenv("GROQ_FALLBACK_MODEL") or "openai/gpt-oss-20b") if m]
LLM_TIMEOUT_S = 45

# --- Drift agent --------------------------------------------------------------
DRIFT_WINDOW_HOURS = 168             # live window compared with the training reference
PSI_WARN, PSI_RETRAIN = 0.25, 0.5    # population stability index thresholds
MODEL_DRIFT_RATIO = 1.5              # recent RMSE / validation-period RMSE that counts as drift
MODEL_DRIFT_MIN_PAIRS = 48           # need at least this many matured forecasts
RETRAIN_COOLDOWN_HOURS = 24
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY")   # owner/repo, set automatically in Actions
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

REPORT_LOCAL_HOUR = 6                # daily weather report is written in the first run after 06:00 local

# --- Metrics ----------------------------------------------------------------
# Observation columns produced by the ingestion step (after fusion).
OBS_COLUMNS = [
    "aqi", "pm2_5", "pm10", "co", "no2", "o3", "so2",
    "temperature", "humidity", "dew_point", "precipitation", "cloud_cover",
    "pressure", "wind_speed", "wind_direction", "wind_gusts", "uv_index",
]

# The six metrics of the brief. Wind is split into speed + direction and
# precipitation into amount + rain probability at modelling time.
FORECAST_METRICS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_direction"]

RAIN_THRESHOLD_MM = 0.1  # an hour with more than this counts as "rain"

LOCAL_TIMEZONE = os.getenv("CITY_TIMEZONE") or "Asia/Karachi"  # for EDA / dashboard display only

# Hazard levels per metric: (level name, lower bound), checked from most to least severe.
# Sources: US EPA AQI categories; WHO UV index; Beaufort scale (wind); AMS rain-rate classes;
# Pakistan Meteorological Department heatwave criterion (>= 40 C) for temperature.
HAZARD_THRESHOLDS = {
    "aqi": [("hazardous", 301), ("very_unhealthy", 201), ("unhealthy", 151), ("unhealthy_sensitive", 101)],
    "temperature": [("extreme_heat", 45), ("heatwave", 40)],
    "uv_index": [("extreme", 11), ("very_high", 8), ("high", 6)],
    "wind_speed": [("gale", 62), ("strong", 39)],
    "precipitation": [("violent_rain", 50), ("heavy_rain", 7.6)],
    "humidity": [("very_humid", 90)],
}
COLD_THRESHOLD_C = 5.0  # temperature at or below this is a cold hazard
