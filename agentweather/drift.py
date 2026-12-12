"""Drift detection.

* Data drift: Population Stability Index (PSI) between the live window (last 7 days) and the training data
  **of the same calendar month**. Comparing December with July would always look like drift, so the
  reference is seasonal. References (bin edges + expected proportions per month) are computed at training time
  and stored in the registry as ``drift_reference``.
  Weather is strongly autocorrelated, so even a normal week covers only part of its month's distribution and the
  PSI of a 7-day window is often far above the textbook 0.25 / 0.5. Each metric therefore gets thresholds
  calibrated on the training data: the 95th (warn) and 99th (retrain) percentile of the PSI of every 7-day
  window against its own month, never below 0.25 / 0.5.
* Model drift: RMSE of matured forecasts (target time has passed) over the last 7 days, divided by the
  model's RMSE on its held-out test period **scaled to the season**. 24 h-ahead error depends strongly on the
  month (naive temperature RMSE in Karachi: 0.6 °C in August, 1.6 °C in February), and the test period is
  mostly summer, so an unscaled baseline flags every winter week. The seasonal factor of a month is the naive
  (persistence) RMSE in that month over all years, divided by the naive RMSE of the test period's month mix.
  It uses no fitted model, so it is unbiased, and it is never below 1: easy months keep the plain test RMSE,
  so the check does not become more sensitive there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

N_BINS = 10
EPS = 1e-4


def build_reference(values: pd.Series, local_time: pd.Series) -> dict:
    """Per-month decile edges and the share of training rows in each bin."""
    ref = {}
    for month, s in values.groupby(local_time.dt.month):
        s = s.dropna()
        if len(s) < 100:
            continue
        edges = np.unique(np.quantile(s, np.linspace(0, 1, N_BINS + 1)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, s, side="right"), minlength=len(edges) + 1)
        ref[int(month)] = {"edges": edges.round(6).tolist(), "expected": (counts / counts.sum()).round(6).tolist()}
    return ref


def rolling_windows(timestamps: pd.Series, window_hours: int = config.DRIFT_WINDOW_HOURS, step_hours: int = 24):
    """Boolean masks of consecutive ``window_hours`` windows, one every ``step_hours``."""
    t0, t1 = timestamps.min(), timestamps.max()
    end = t0 + pd.Timedelta(hours=window_hours)
    while end <= t1:
        yield (timestamps > end - pd.Timedelta(hours=window_hours)) & (timestamps <= end)
        end += pd.Timedelta(hours=step_hours)


def calibrate_thresholds(values: pd.Series, local_time: pd.Series, reference: dict) -> dict:
    """Warn / retrain PSI thresholds from the PSI distribution of the training data's own 7-day windows."""
    timestamps = local_time.dt.tz_convert("UTC")
    scores = [r["score"] for m in rolling_windows(timestamps)
              if (r := data_drift(values[m], local_time[m], reference, thresholds={}))]
    if len(scores) < 20:
        return {"warn": config.PSI_WARN, "retrain": config.PSI_RETRAIN, "n_windows": len(scores)}
    return {"warn": round(max(config.PSI_WARN, float(np.quantile(scores, 0.95))), 4),
            "retrain": round(max(config.PSI_RETRAIN, float(np.quantile(scores, 0.99))), 4), "n_windows": len(scores)}


def psi(live: np.ndarray, edges: list[float], expected: list[float]) -> float:
    live = np.asarray(live, dtype=float)
    live = live[~np.isnan(live)]
    counts = np.bincount(np.searchsorted(edges, live, side="right"), minlength=len(edges) + 1)
    actual = counts / max(counts.sum(), 1)
    e, a = np.clip(np.asarray(expected), EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def data_drift(live: pd.Series, local_time: pd.Series, reference: dict, thresholds: dict | None = None) -> dict | None:
    """PSI of the live window against the reference of the month most of the window falls in.

    Thresholds: ``thresholds`` if given, else the calibrated ones stored in ``reference["thresholds"]``, else
    the config defaults.
    """
    month = int(local_time.dt.month.mode().iloc[0])
    ref = reference.get(month) or reference.get(str(month))
    if not ref or live.notna().sum() < 24:
        return None
    score = psi(live.to_numpy(), ref["edges"], ref["expected"])
    th = reference.get("thresholds", {}) if thresholds is None else thresholds
    return {"score": score, "threshold": th.get("retrain", config.PSI_RETRAIN),
            "warn_threshold": th.get("warn", config.PSI_WARN),
            "reference_month": month, "n": int(live.notna().sum())}


SEASONAL_FACTOR_MAX = 3.0


def seasonal_factors(naive_error: pd.Series, target_month: pd.Series, eval_mask) -> dict[int, float]:
    """Month -> factor (>= 1) that scales a test-period RMSE to that month's forecast difficulty.

    ``naive_error``: persistence forecast minus observation for every row; ``target_month``: local month of each
    row's target hour; ``eval_mask``: the rows the model's test RMSE was measured on.
    """
    sq = naive_error.astype(float) ** 2
    by_month = np.sqrt(sq.groupby(target_month).mean())
    mix = float(np.sqrt((by_month.reindex(target_month[eval_mask]).to_numpy() ** 2).mean()))
    if not mix or np.isnan(mix):
        return {}
    return {int(m): round(float(np.clip(v / mix, 1.0, SEASONAL_FACTOR_MAX)), 4) for m, v in by_month.items()}


def seasonal_factor(reference: dict | None, month: int) -> float:
    factors = (reference or {}).get("seasonal_factor") or {}
    return float(factors.get(month) or factors.get(str(month)) or 1.0)


def model_drift(pairs: pd.DataFrame, baseline_rmse: float, factor: float = 1.0) -> dict | None:
    """``pairs``: columns forecast, actual (matured forecasts in the window); ``factor``: seasonal factor."""
    pairs = pairs.dropna(subset=["forecast", "actual"])
    if len(pairs) < config.MODEL_DRIFT_MIN_PAIRS or not baseline_rmse:
        return None
    rmse = float(np.sqrt(np.mean((pairs["forecast"] - pairs["actual"]) ** 2)))
    baseline = float(baseline_rmse) * factor
    return {"score": rmse / baseline, "threshold": config.MODEL_DRIFT_RATIO, "recent_rmse": rmse,
            "baseline_rmse": baseline, "test_rmse": float(baseline_rmse), "seasonal_factor": factor, "n": len(pairs)}
