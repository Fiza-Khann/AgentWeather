"""Forecasters, time-based splitting and evaluation.

Every candidate implements the same interface so the training pipeline, the registry and the
Forecast Agent can treat them alike:

    forecaster.fit(frame, features, target)   # frame: contiguous hourly rows with target_<target>
    forecaster.predict(frame, target) -> array # one 24h-ahead forecast per row, using rows <= t only

Families (the brief needs at least three, plus a naive baseline):
* baseline      - persistence: the forecast for t+24h is the value at t (= 24 h before the target)
* statistical   - SARIMA-style regression with ARMA errors (Fourier daily/yearly seasonality)
* classical ML  - Ridge / Logistic, Random Forest, HistGradientBoosting (+ Poisson loss for rain amount)
* deep learning - LSTM over the previous 48 hours, one network for all regression targets
"""

from __future__ import annotations

import logging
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

log = logging.getLogger(__name__)

# Regression targets. Wind direction is predicted through its u/v components.
REGRESSION_TARGETS = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "wind_u", "wind_v"]
CLASSIFICATION_TARGETS = ["rain"]
# Upper-quantile models: target name -> metric they forecast. Used by the Alert Agent for peak hazards that a
# mean regressor smooths away (short humid spells); the quantile is chosen on validation alert F1.
QUANTILE_TARGETS = {"humidity_upper": "humidity"}
QUANTILE_GRID = (0.75, 0.8, 0.85, 0.9)
NON_NEGATIVE = {"aqi", "precipitation", "uv_index", "wind_speed", "humidity"}
MODEL_FORMAT = 2  # bump when the saved forecaster interface changes


def postprocess(pred: np.ndarray, target: str) -> np.ndarray:
    if target in NON_NEGATIVE:
        pred = np.clip(pred, 0, 100 if target == "humidity" else None)
    return pred


def _hourly_grid(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Re-index ``frame`` onto a full hourly grid; also return each frame row's grid position."""
    ts = pd.DatetimeIndex(frame["timestamp"])
    grid = frame.set_index(ts).sort_index()
    grid = grid[~grid.index.duplicated(keep="last")].asfreq("h")
    return grid, grid.index.get_indexer(ts)


# --- classical ML -------------------------------------------------------------------------------

class TabularForecaster:
    """Wraps a scikit-learn estimator that maps the feature row at t to the value at t+24h."""

    family = "classical_ml"

    def __init__(self, estimator, classification: bool = False):
        self.estimator = estimator
        self.classification = classification
        self.features: list[str] = []

    def fit(self, frame, features, target):
        self.features = list(features)
        self.estimator.fit(frame[self.features], frame[f"target_{target}"])
        return self

    def predict(self, frame, target):
        X = frame[self.features]
        if self.classification:
            return self.estimator.predict_proba(X)[:, 1]
        return postprocess(self.estimator.predict(X), target)


class QuantileForecaster(TabularForecaster):
    """Gradient boosting with pinball loss: the ``quantile``-th percentile of ``metric`` 24 h ahead.

    A mean model under-forecasts short peaks; the upper quantile is what the Alert Agent should test against a
    hazard threshold when missing a hazard is worse than a false alarm.
    """

    def __init__(self, metric: str, quantile: float):
        super().__init__(HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=300,
                                                       learning_rate=0.05, random_state=42))
        self.metric, self.quantile = metric, quantile

    def fit(self, frame, features, target):
        self.features = list(features)
        self.estimator.fit(frame[self.features], frame[f"target_{self.metric}"])
        return self

    def predict(self, frame, target):
        return postprocess(self.estimator.predict(frame[self.features]), self.metric)


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


# --- statistical ---------------------------------------------------------------------------------

class SarimaxForecaster:
    """Regression with ARMA errors: y_t = Fourier(t)·beta + e_t,  e_t ~ ARMA(p, q).

    * Fourier terms (daily + yearly) carry the deterministic seasonality and are known for t+24h.
    * The ARMA(p, q) part is a SARIMAX state-space model fitted on the last ``fit_hours`` of residuals.
    * The 24-step forecast from every origin t is computed in one pass from the Kalman-filtered
      states:  e_{t+24|t} = Z · T^24 · a_{t|t}. This is exactly what ``results.forecast(24)``
      returns at that origin, but it does not need one refit/forecast call per row.
    """

    family = "statistical"

    def __init__(self, order=(2, 0, 1), fit_hours=24 * 120, daily_k=3, yearly_k=2):
        self.order, self.fit_hours, self.daily_k, self.yearly_k = order, fit_hours, daily_k, yearly_k
        self.beta = None
        self.params = None
        self.features: list[str] = []

    def _exog(self, index: pd.DatetimeIndex) -> np.ndarray:
        # hours since epoch; unit-safe (Hopsworks returns datetime64[us], pandas defaults to [ns])
        hours = ((index - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(hours=1)).to_numpy(dtype=float)
        cols = [np.ones(len(index))]
        for k in range(1, self.daily_k + 1):
            cols += [np.sin(2 * np.pi * k * hours / 24), np.cos(2 * np.pi * k * hours / 24)]
        for k in range(1, self.yearly_k + 1):
            cols += [np.sin(2 * np.pi * k * hours / 8766), np.cos(2 * np.pi * k * hours / 8766)]
        return np.column_stack(cols)

    def _model(self, resid: np.ndarray):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(resid, order=self.order, trend="n", enforce_stationarity=True, enforce_invertibility=True)

    def fit(self, frame, features, target):
        grid, _ = _hourly_grid(frame)
        y = grid[target].to_numpy(dtype=float)
        X = self._exog(grid.index)
        ok = ~np.isnan(y)
        self.beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        resid = (y - X @ self.beta)[-self.fit_hours:]
        self.params = self._model(resid).fit(disp=False, maxiter=200).params
        return self

    def forecast_residuals(self, resid: np.ndarray, horizon: int = config.HORIZON_HOURS) -> np.ndarray:
        res = self._model(resid).filter(self.params)
        fr = res.filter_results
        Z, T = fr.design[:, :, 0], fr.transition[:, :, 0]
        return (Z @ np.linalg.matrix_power(T, horizon) @ fr.filtered_state).ravel()

    def predict(self, frame, target):
        grid, pos = _hourly_grid(frame)
        y = grid[target].to_numpy(dtype=float)
        resid = y - self._exog(grid.index) @ self.beta  # NaN hours are skipped by the Kalman filter
        horizon = pd.Timedelta(hours=config.HORIZON_HOURS)
        pred = self._exog(grid.index + horizon) @ self.beta + self.forecast_residuals(resid)
        return postprocess(pred[pos], target)


# --- deep learning -------------------------------------------------------------------------------

SEQ_INPUTS = ["aqi", "pm2_5", "temperature", "humidity", "precipitation", "uv_index", "wind_speed",
              "wind_u", "wind_v", "pressure", "cloud_cover", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]


class LSTMNetwork:
    """One LSTM for all regression targets, trained once per training slice and shared."""

    def __init__(self, window=48, hidden=64, epochs=12, batch_size=256, lr=1e-3, seed=42):
        self.window, self.hidden, self.epochs, self.batch_size, self.lr, self.seed = \
            window, hidden, epochs, batch_size, lr, seed
        self.state_dict = None

    def _net(self):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self, n_in, hidden, n_out):
                super().__init__()
                self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1])

        torch.manual_seed(self.seed)
        return Net(len(SEQ_INPUTS), self.hidden, len(REGRESSION_TARGETS))

    def _windows(self, grid: pd.DataFrame) -> np.ndarray:
        x = grid[SEQ_INPUTS].ffill().bfill().to_numpy(dtype=np.float32)
        x = (x - self.x_mean) / self.x_std
        pad = np.repeat(x[:1], self.window - 1, axis=0)  # first rows: repeat the first hour
        x = np.vstack([pad, x])
        return np.lib.stride_tricks.sliding_window_view(x, self.window, axis=0).transpose(0, 2, 1)

    def fit(self, frame: pd.DataFrame):
        import torch

        grid, _ = _hourly_grid(frame)
        x_all = grid[SEQ_INPUTS].to_numpy(dtype=np.float32)
        self.x_mean, self.x_std = np.nanmean(x_all, 0), np.nanstd(x_all, 0) + 1e-6
        y = grid[[f"target_{t}" for t in REGRESSION_TARGETS]].to_numpy(dtype=np.float32)
        self.y_mean, self.y_std = np.nanmean(y, 0), np.nanstd(y, 0) + 1e-6
        y = (y - self.y_mean) / self.y_std

        X = self._windows(grid)
        ok = ~np.isnan(y).any(axis=1)
        ok[: self.window - 1] = False
        X, y = torch.from_numpy(np.ascontiguousarray(X[ok])), torch.from_numpy(y[ok])

        # chronological early-stopping hold-out: the last 10 % of the training slice
        n_val = max(1, len(X) // 10)
        Xt, yt, Xv, yv = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        net = self._net()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, patience = float("inf"), None, 0
        for epoch in range(self.epochs):
            net.train()
            for idx in torch.randperm(len(Xt), generator=gen).split(self.batch_size):
                opt.zero_grad()
                loss = loss_fn(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(Xv), yv).item()
            log.info("LSTM epoch %d/%d  val MSE (scaled) %.4f", epoch + 1, self.epochs, val)
            if val < best - 1e-4:
                best, best_state, patience = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 3:
                    break
        self.state_dict = best_state
        return self

    def predict_all(self, frame: pd.DataFrame) -> np.ndarray:
        import torch

        grid, pos = _hourly_grid(frame)
        net = self._net()
        net.load_state_dict(self.state_dict)
        net.eval()
        X = torch.from_numpy(np.ascontiguousarray(self._windows(grid)))
        with torch.no_grad():
            out = torch.cat([net(b) for b in X.split(4096)]).numpy()
        return (out * self.y_std + self.y_mean)[pos]


_LSTM_CACHE: dict[tuple, LSTMNetwork] = {}


class LSTMForecaster:
    family = "deep_learning"

    def __init__(self, **network_kwargs):
        self.network_kwargs = network_kwargs
        self.network: LSTMNetwork | None = None
        self.features: list[str] = []

    def fit(self, frame, features, target):
        ts = frame["timestamp"]
        key = (len(frame), ts.min(), ts.max(), tuple(sorted(self.network_kwargs.items())))
        if key not in _LSTM_CACHE:  # the joint network is trained once per slice, shared by all targets
            _LSTM_CACHE[key] = LSTMNetwork(**self.network_kwargs).fit(frame)
        self.network = _LSTM_CACHE[key]
        return self

    def predict(self, frame, target):
        out = self.network.predict_all(frame)[:, REGRESSION_TARGETS.index(target)]
        return postprocess(out, target)


# --- candidate sets -----------------------------------------------------------------------------

def candidates(target: str) -> dict:
    """name -> zero-argument factory returning a fresh, unfitted forecaster."""
    if target in CLASSIFICATION_TARGETS:
        return {
            "logistic": lambda: TabularForecaster(
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)), classification=True),
            "random_forest": lambda: TabularForecaster(RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_leaf=10, max_features=0.3, n_jobs=-1, random_state=42),
                classification=True),
            "hist_gbm": lambda: TabularForecaster(
                HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42), classification=True),
        }
    c = {
        "ridge": lambda: TabularForecaster(make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "random_forest": lambda: TabularForecaster(RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_leaf=10, max_features=0.3, n_jobs=-1, random_state=42)),
        "hist_gbm": lambda: TabularForecaster(
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)),
        "sarimax": lambda: SarimaxForecaster(),
        "lstm": lambda: LSTMForecaster(),
    }
    if target == "precipitation":  # zero-inflated, non-negative -> Poisson loss
        c["hist_gbm_poisson"] = lambda: TabularForecaster(
            HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=42))
    return c


# --- splitting & metrics ------------------------------------------------------------------------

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
