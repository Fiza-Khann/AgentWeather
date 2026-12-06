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
