"""Model zoo, time-based splitting and evaluation.

Families (the brief needs at least three):
* baseline      - naive persistence: the forecast for t+24h is the value at t (= 24 h before target)
* linear        - Ridge regression / logistic regression
* tree ensemble - Random Forest, HistGradientBoosting
* TODO          - statistical (SARIMAX / Prophet) and deep learning (LSTM) are added in milestone 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

# Regression targets. Wind direction is predicted through its u/v components.
REGRESSION_TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_u", "wind_v"]
CLASSIFICATION_TARGETS = ["rain"]

NON_NEGATIVE = {"aqi", "precipitation", "uv_index", "wind_speed", "humidity"}


def regressors() -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=10,
                                               max_features=0.3, n_jobs=-1, random_state=42),
        "hist_gbm": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42),
    }


def classifiers() -> dict:
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10,
                                                max_features=0.3, n_jobs=-1, random_state=42),
        "hist_gbm": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42),
    }


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
               gap: int = config.HORIZON_HOURS) -> Split:
    """Chronological split with a ``gap``-hour purge between parts.

    Without the purge the last training targets (t+24h) would be the first validation inputs.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    test = df.iloc[n - n_test:]
    val = df.iloc[n - n_test - n_val: n - n_test - gap]
    train = df.iloc[: n - n_test - n_val - gap]
    return Split(train, val, test)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def circular_mae(true_deg, pred_deg) -> float:
    diff = np.abs((np.asarray(pred_deg) - np.asarray(true_deg) + 180) % 360 - 180)
    return float(diff.mean())


def naive_prediction(df: pd.DataFrame, target: str) -> np.ndarray:
    if target == "rain":
        return (df["precipitation"] > config.RAIN_THRESHOLD_MM).astype(float).to_numpy()
    return df[target].to_numpy()


def predict(model, X: pd.DataFrame, target: str) -> np.ndarray:
    if target in CLASSIFICATION_TARGETS:
        return model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    if target in NON_NEGATIVE:
        pred = np.clip(pred, 0, 100 if target == "humidity" else None)
    return pred
