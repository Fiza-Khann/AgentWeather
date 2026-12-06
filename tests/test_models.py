import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agentweather import config
from agentweather.explain import global_importance, local_explanation
from agentweather.features import add_targets, build_features, feature_columns
from agentweather.modeling import (
    REGRESSION_TARGETS,
    LSTMForecaster,
    SarimaxForecaster,
    TabularForecaster,
    candidates,
)


@pytest.fixture(scope="module")
def frame():
    hours = 24 * 40
    ts = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    t = np.arange(hours)
    raw = pd.DataFrame({"timestamp": ts, "city": "Testville"})
    for col in config.OBS_COLUMNS:
        raw[col] = 20 + 5 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, hours)
    raw["humidity"] = raw["humidity"].clip(0, 100)
    raw["precipitation"] = rng.exponential(0.2, hours) * (rng.random(hours) < 0.1)
    raw["wind_direction"] = rng.uniform(0, 360, hours)
    df = add_targets(build_features(raw))
    return df.dropna(subset=[c for c in df if c.startswith("target_")]).reset_index(drop=True)


def test_sarimax_vectorised_forecast_matches_statsmodels(frame):
    m = SarimaxForecaster(fit_hours=500).fit(frame, [], "temperature")
    pred = m.predict(frame, "temperature")
    assert pred.shape == (len(frame),)

    # reference: statsmodels' own 24-step forecast from the last origin
    grid = frame.set_index("timestamp")
    resid = grid["temperature"].to_numpy() - m._exog(grid.index) @ m.beta
    res = m._model(resid).filter(m.params)
    ref_resid = res.forecast(config.HORIZON_HOURS)[-1]
    ref = m._exog(grid.index[-1:] + pd.Timedelta(hours=24)) @ m.beta + ref_resid
    assert pred[-1] == pytest.approx(ref[0], rel=1e-6)


def test_sarimax_learns_daily_cycle(frame):
    m = SarimaxForecaster(fit_hours=500).fit(frame, [], "temperature")
    pred = m.predict(frame, "temperature")
    err = np.sqrt(np.mean((pred - frame["target_temperature"]) ** 2))
    assert err < 1.5  # noise sd is 1, the 5-degree daily cycle must be captured


def test_sarimax_is_independent_of_timestamp_unit(frame):
    # Hopsworks returns datetime64[us]; an ns-only conversion made SARIMAX explode (RMSE ~1e8).
    us = frame.copy()
    us["timestamp"] = us["timestamp"].astype("datetime64[us, UTC]")
    a = SarimaxForecaster(fit_hours=500).fit(frame, [], "temperature").predict(frame, "temperature")
    b = SarimaxForecaster(fit_hours=500).fit(us, [], "temperature").predict(us, "temperature")
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_sarimax_predictions_do_not_use_the_future(frame):
    m = SarimaxForecaster(fit_hours=500).fit(frame, [], "aqi")
    full = m.predict(frame, "aqi")
    cut = m.predict(frame.iloc[:600], "aqi")
    np.testing.assert_allclose(full[:600], cut, rtol=1e-8)


def test_lstm_shares_one_network_and_is_causal(frame):
    a = LSTMForecaster(epochs=1, hidden=8).fit(frame, [], "aqi")
    b = LSTMForecaster(epochs=1, hidden=8).fit(frame, [], "temperature")
    assert a.network is b.network
    full = a.predict(frame, "aqi")
    cut = a.predict(frame.iloc[:500], "aqi")
    assert full.shape == (len(frame),)
    np.testing.assert_allclose(full[100:500], cut[100:], rtol=1e-5)
    assert (full >= 0).all()  # AQI is clipped at 0


def test_every_regression_target_has_all_families():
    for t in REGRESSION_TARGETS:
        fams = {f().family for f in candidates(t).values()}
        assert {"statistical", "classical_ml", "deep_learning"} <= fams


def test_linear_shap_is_exact(frame):
    feats = feature_columns(frame)
    m = TabularForecaster(make_pipeline(StandardScaler(), Ridge())).fit(frame, feats, "aqi")
    bg = frame[feats].iloc[:200]
    row = frame.iloc[[300]]
    contrib = local_explanation(m, row, bg, top=len(feats))
    expected = m.predict(row, "aqi")[0] - m.estimator.predict(bg).mean()
    assert sum(contrib.values()) == pytest.approx(expected, rel=1e-6)
    assert len(global_importance(m, frame[feats].iloc[300:400], bg, top=5)) == 5
