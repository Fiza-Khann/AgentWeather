"""Drift detection.

* Data drift: Population Stability Index (PSI) between the live window (last 7 days) and the training data
  **of the same calendar month**. Comparing December with July would always look like drift, so the
  reference is seasonal. References (bin edges + expected proportions per month) are computed at training time
  and stored in each model's metadata.
* Model drift: RMSE of matured forecasts (target time has passed) over the last 7 days, divided by the
  model's RMSE on its held-out test period.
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


def psi(live: np.ndarray, edges: list[float], expected: list[float]) -> float:
    live = np.asarray(live, dtype=float)
    live = live[~np.isnan(live)]
    counts = np.bincount(np.searchsorted(edges, live, side="right"), minlength=len(edges) + 1)
    actual = counts / max(counts.sum(), 1)
    e, a = np.clip(np.asarray(expected), EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def data_drift(live: pd.Series, local_time: pd.Series, reference: dict) -> dict | None:
    """PSI of the live window against the reference of the month most of the window falls in."""
    month = int(local_time.dt.month.mode().iloc[0])
    ref = reference.get(month) or reference.get(str(month))
    if not ref or live.notna().sum() < 24:
        return None
    score = psi(live.to_numpy(), ref["edges"], ref["expected"])
    return {"score": score, "threshold": config.PSI_RETRAIN, "warn_threshold": config.PSI_WARN,
            "reference_month": month, "n": int(live.notna().sum())}


def model_drift(pairs: pd.DataFrame, baseline_rmse: float) -> dict | None:
    """``pairs``: columns forecast, actual (matured forecasts in the window)."""
    pairs = pairs.dropna(subset=["forecast", "actual"])
    if len(pairs) < config.MODEL_DRIFT_MIN_PAIRS or not baseline_rmse:
        return None
    rmse = float(np.sqrt(np.mean((pairs["forecast"] - pairs["actual"]) ** 2)))
    return {"score": rmse / baseline_rmse, "threshold": config.MODEL_DRIFT_RATIO, "recent_rmse": rmse,
            "baseline_rmse": float(baseline_rmse), "n": len(pairs)}
