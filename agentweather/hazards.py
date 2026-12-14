"""Fixed hazard rules for the Alert Agent, plus rule-based (template) alert messages.

A hazard is raised when the 24 h forecast trajectory of a metric reaches a level in
``config.HAZARD_THRESHOLDS``. Extra rules: cold (temperature <= COLD_THRESHOLD_C), low humidity, and the
NWS heat index, which combines temperature and humidity (what heat feels like to the body).

Peak hazards that a mean forecast smooths away use an upper-quantile forecast when one is available
(``UPPER_SERIES``: the "very humid" rule tests ``humidity_upper``). Such hazards carry ``basis="upper_quantile"``
so the messages can say the level *may* be reached.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config

SEVERITY = {  # used to sort and to compare levels
    "hazardous": 4, "very_unhealthy": 3, "extreme_heat": 4, "extreme": 3, "gale": 3, "violent_rain": 3,
    "extreme_danger": 4, "danger": 3, "unhealthy": 2, "heatwave": 3, "very_high": 2, "strong": 2,
    "heavy_rain": 2, "cold": 2, "unhealthy_sensitive": 1, "high": 1, "very_humid": 0, "very_dry": 0,
    "extreme_caution": 1,
}
HEAT_INDEX_LEVELS = [("extreme_danger", 54), ("danger", 41), ("extreme_caution", 32)]
LOW_HUMIDITY = 20.0
UPPER_SERIES = {"humidity": "humidity_upper"}  # metric -> column with its upper-quantile forecast
# Decimals shown for a peak: whole numbers for indices and percentages, one decimal otherwise.
PEAK_DECIMALS = {"aqi": 0, "humidity": 0, "low_humidity": 0, "wind_speed": 0}


def round_peak(metric: str, value: float) -> float | int:
    decimals = PEAK_DECIMALS.get(metric, 1)
    return int(round(float(value))) if decimals == 0 else round(float(value), decimals)


@dataclass
class Hazard:
    metric: str
    level: str
    severity: int
    threshold: float
    peak_value: float
    peak_time: str
    start_time: str
    end_time: str
    hours: int
    basis: str = "forecast"  # forecast | upper_quantile

    @property
    def key(self) -> str:
        return f"{self.metric}:{self.level}"

    def to_dict(self) -> dict:
        return {**asdict(self), "key": self.key}


def heat_index_c(temp_c, rh):
    """NWS heat index (Rothfusz regression with the simple-formula fallback), in °C."""
    t = np.asarray(temp_c, dtype=float) * 9 / 5 + 32
    rh = np.asarray(rh, dtype=float)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t**2
            - 5.481717e-2 * rh**2 + 1.22874e-3 * t**2 * rh + 8.5282e-4 * t * rh**2 - 1.99e-6 * t**2 * rh**2)
    hi = np.where((simple + t) / 2 >= 80, full, simple)
    return (hi - 32) * 5 / 9


def _hazard(metric, level, threshold, values: pd.Series, mask: pd.Series, lowest=False,
            basis: str = "forecast") -> Hazard:
    hit = values[mask]
    peak_t = hit.idxmin() if lowest else hit.idxmax()
    return Hazard(metric, level, SEVERITY[level], float(threshold), round_peak(metric, hit.loc[peak_t]),
                  peak_t.isoformat(), hit.index.min().isoformat(), hit.index.max().isoformat(), int(mask.sum()),
                  basis)


def detect(forecast: pd.DataFrame) -> list[Hazard]:
    """``forecast``: one row per target hour (DatetimeIndex) with a column per metric.

    Returns at most one hazard per metric: the most severe level reached in the window.
    """
    found: list[Hazard] = []
    for metric, levels in config.HAZARD_THRESHOLDS.items():
        upper = UPPER_SERIES.get(metric)
        column, basis = (upper, "upper_quantile") if upper in forecast else (metric, "forecast")
        if column not in forecast:
            continue
        series = forecast[column].dropna()
        for level, lo in levels:  # ordered most -> least severe
            mask = series >= lo
            if mask.any():
                found.append(_hazard(metric, level, lo, series, mask, basis=basis))
                break
    if "temperature" in forecast:
        cold = forecast["temperature"] <= config.COLD_THRESHOLD_C
        if cold.any():
            found.append(_hazard("temperature", "cold", config.COLD_THRESHOLD_C, forecast["temperature"], cold, True))
    if "humidity" in forecast:
        dry = forecast["humidity"] <= LOW_HUMIDITY
        if dry.any() and not any(h.metric == "humidity" for h in found):
            found.append(_hazard("humidity", "very_dry", LOW_HUMIDITY, forecast["humidity"], dry, True))
    if {"temperature", "humidity"} <= set(forecast):
        hi = pd.Series(heat_index_c(forecast["temperature"], forecast["humidity"]), index=forecast.index)
        for level, lo in HEAT_INDEX_LEVELS:
            mask = hi >= lo
            if mask.any():
                found.append(_hazard("heat_index", level, lo, hi, mask))
                break
    return sorted(found, key=lambda h: -h.severity)


# --- rule-based messages (fallback when no LLM is available) -------------------------------------

_ADVICE = {
    "aqi": ("Air quality will be poor.",
            "People with asthma, heart or lung disease, children and older adults should avoid outdoor exertion "
            "and keep medication at hand.",
            "Wear an N95 mask, take regular breaks indoors and reduce heavy outdoor work."),
    "temperature": ("Very high temperatures are expected. Stay hydrated and avoid the midday sun.",
                    "Older adults, infants and people with chronic illness should stay in cool places.",
                    "Shift heavy work to early morning or evening, drink water every 20 minutes and rest in shade."),
    "heat_index": ("It will feel much hotter than the temperature because of the humidity.",
                   "Heat stress risk is high for older adults, children and people with heart conditions.",
                   "Take frequent shaded breaks and drink water often; watch co-workers for heat exhaustion."),
    "uv_index": ("UV radiation will be strong around midday. Use sunscreen, a hat and sunglasses.",
                 "Fair-skinned people and children should avoid direct sun between 11:00 and 15:00.",
                 "Cover skin, wear a wide-brimmed hat and reapply sunscreen every two hours."),
    "wind_speed": ("Strong winds are expected. Secure loose objects and take care on the roads.",
                   "Dust may affect people with respiratory conditions; keep windows closed.",
                   "Avoid work at height and with cranes; secure scaffolding and materials."),
    "precipitation": ("Heavy rain is expected. Avoid low-lying roads and underpasses.",
                      "Plan journeys in advance; flooding can delay medical appointments and services.",
                      "Stop electrical and excavation work during heavy rain; watch for flooding."),
    "humidity": ("Unusual humidity is expected.",
                 "People with respiratory conditions may feel discomfort; keep indoor air comfortable.",
                 "Drink water regularly and take breaks."),
}


def template_messages(h: Hazard) -> dict[str, str]:
    public, sensitive, workers = _ADVICE.get(h.metric, _ADVICE["humidity"])
    peak = pd.Timestamp(h.peak_time).tz_convert(config.LOCAL_TIMEZONE).strftime("%a %H:%M")
    verb = "may reach" if h.basis == "upper_quantile" else "peak"
    head = f"{h.level.replace('_', ' ').title()} {h.metric.replace('_', ' ')}: {verb} {h.peak_value:g} around {peak}."
    return {"public": f"{head} {public}", "sensitive_groups": f"{head} {sensitive}",
            "outdoor_workers": f"{head} {workers}"}
