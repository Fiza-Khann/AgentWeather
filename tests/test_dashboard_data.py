import json

import pandas as pd

from agentweather import dashboard_data as dd


def test_aqi_band_uses_epa_categories():
    assert dd.aqi_band(42)[0] == "Good"
    assert dd.aqi_band(100)[0] == "Moderate"
    assert dd.aqi_band(101)[0] == "Unhealthy for sensitive groups"
    assert dd.aqi_band(450)[0] == "Hazardous"


def test_compass_points():
    assert [dd.compass(d) for d in (0, 11, 12, 90, 225, 350)] == ["N", "N", "NNE", "E", "SW", "N"]


def test_model_table_compares_with_naive():
    metas = {"aqi": {"model_type": "hist_gbm", "family": "classical_ml", "version": 3,
                     "test_metrics": {"rmse": 9.0, "mae": 6.0, "r2": 0.7}, "naive_test_metrics": {"rmse": 12.0},
                     "trained_until": "2026-05-05T07:00:00+00:00"}, "rain": None}
    t = dd.model_table(metas)
    assert len(t) == 1 and t.loc[0, "vs naive"] == "-25.0%"


def test_alerts_history_flattens_runs():
    alert = {"key": "aqi:unhealthy", "metric": "aqi", "level": "unhealthy", "peak_value": 160, "is_new": True,
             "peak_time": "2026-12-07T10:00:00+00:00", "source": "llm",
             "messages": {"public": "p", "sensitive_groups": "s", "outdoor_workers": "w"}}
    runs = pd.DataFrame({"run_at": pd.to_datetime(["2026-12-07 05:00", "2026-12-07 06:00"], utc=True),
                         "alerts_json": [json.dumps([alert]), "[]"]})
    h = dd.alerts_history(runs)
    assert len(h) == 1 and h.loc[0, "public"] == "p" and h.loc[0, "level"] == "unhealthy"
