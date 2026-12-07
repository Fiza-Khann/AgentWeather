"""Weather Report Agent: one news-style report from the forecasts and alerts.

Runs daily (first run after REPORT_LOCAL_HOUR local time) and after any new alert.
Fallback: primary model -> fallback model -> rule-based template report.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .. import config

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a weather presenter writing for a city news website. Write clearly for the general public. "
    "Use only the facts provided; keep every number, unit and time exactly as given. Do not invent hazards, "
    "places or records. Reply with a JSON object only."
)
COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()


def _local(ts) -> str:
    return pd.Timestamp(ts).tz_convert(config.LOCAL_TIMEZONE).strftime("%a %H:%M")


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 11.25) // 22.5) % 16]


def facts(state: dict) -> dict:
    fc: pd.DataFrame = state["forecast"]
    now = state["context"].sort_values("timestamp").iloc[-1]
    summary = {}
    for m in ["temperature", "humidity", "aqi", "uv_index", "wind_speed", "precipitation"]:
        if m in fc:
            s = fc[m]
            summary[m] = {"min": round(float(s.min()), 1), "max": round(float(s.max()), 1),
                          "max_at_local": _local(s.idxmax()), "min_at_local": _local(s.idxmin())}
    if "precipitation" in fc:
        summary["precipitation"]["total_mm"] = round(float(fc["precipitation"].sum()), 1)
    if "rain_probability" in fc:
        p = fc["rain_probability"]
        summary["rain_probability_pct"] = {"max": round(100 * float(p.max())), "max_at_local": _local(p.idxmax())}
    if "wind_direction" in fc:
        rad = np.deg2rad(fc["wind_direction"])
        mean_dir = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        summary["prevailing_wind_from"] = compass(mean_dir)
    return {
        "city": config.CITY,
        "issued_local": _local(state["run_at"]),
        "period_local": f"{_local(fc.index[0])} to {_local(fc.index[-1])}",
        "now_observed": {"temperature": round(float(now["temperature"]), 1), "humidity": round(float(now["humidity"])),
                         "aqi": round(float(now["aqi"])), "wind_speed": round(float(now["wind_speed"]), 1),
                         "uv_index": round(float(now["uv_index"]), 1)},
        "next_24h": summary,
        "units": {"temperature": "°C", "humidity": "%", "aqi": "US AQI", "wind_speed": "km/h",
                  "precipitation": "mm"},
        "alerts": [{"metric": a["metric"], "level": a["level"], "peak": a["peak_value"],
                    "peak_local": _local(a["peak_time"]), "advice": a["messages"]["public"]}
                   for a in state.get("alerts", [])],
    }


def template_report(f: dict) -> dict:
    n = f["next_24h"]
    t, h, aqi = n.get("temperature", {}), n.get("humidity", {}), n.get("aqi", {})
    rain = f["next_24h"].get("rain_probability_pct", {}).get("max", 0)
    headline = (f"{f['city']}: {t.get('min', '?')}–{t.get('max', '?')}°C, AQI up to {aqi.get('max', '?')}"
                + (f", {len(f['alerts'])} alert(s) in force" if f["alerts"] else ""))
    lines = [
        f"Temperatures over the next 24 hours will range from {t.get('min')}°C to {t.get('max')}°C, peaking around "
        f"{t.get('max_at_local')}. Humidity will vary between {h.get('min')}% and {h.get('max')}%.",
        f"Air quality will reach an AQI of {aqi.get('max')} around {aqi.get('max_at_local')}. Winds will blow mainly "
        f"from the {n.get('prevailing_wind_from', '?')} at up to {n.get('wind_speed', {}).get('max')} km/h, and the "
        f"UV index will peak at {n.get('uv_index', {}).get('max')}. The chance of rain is at most {rain}%.",
    ]
    for a in f["alerts"]:
        lines.append(f"Alert ({a['metric']}, {a['level'].replace('_', ' ')}): {a['advice']}")
    return {"headline": headline, "text": "\n\n".join(lines)}


def make_report_node(llm):
    def weather_report_agent(state: dict) -> dict:
        f = facts(state)
        prompt = (f"Facts (JSON):\n{json.dumps(f, indent=1, ensure_ascii=False)}\n\n"
                  "Write a news-style weather report for the next 24 hours: a headline (max 12 words) and a body "
                  "of 3-4 short paragraphs (150-230 words) covering temperature and humidity, air quality, wind "
                  "and UV, rain, and any alerts with what people should do. Use local times as given.\n"
                  'Return JSON: {"headline": "...", "text": "..."} (paragraphs separated by blank lines).')

        def validate(a):
            if not (isinstance(a.get("headline"), str) and isinstance(a.get("text"), str) and len(a["text"]) > 200):
                raise ValueError("report missing headline/text or too short")

        answer = llm.chat("weather_report", SYSTEM, prompt, json_mode=True, validate=validate, max_tokens=1500)
        if answer is not None:
            report = {"headline": answer["headline"].strip(), "text": answer["text"].strip(), "source": "llm"}
        else:
            report = {**template_report(f), "source": "template"}
            llm.record_fallback("weather_report", prompt, json.dumps(report), "all LLM attempts failed")
        report["written_at"] = str(state["run_at"])
        report["facts"] = f
        log.info("Weather Report Agent (%s): %s", report["source"], report["headline"])
        return {"report": report}

    return weather_report_agent


def report_due(state: dict) -> bool:
    if state.get("force_report") or state.get("new_alert_keys"):
        return True
    now_local = pd.Timestamp(state["run_at"]).tz_convert(config.LOCAL_TIMEZONE)
    last = (state.get("previous") or {}).get("last_report_at")
    if last is None or last == "None":
        return True
    last_local = pd.Timestamp(last).tz_convert(config.LOCAL_TIMEZONE)
    return now_local.hour >= config.REPORT_LOCAL_HOUR and last_local.date() < now_local.date()
