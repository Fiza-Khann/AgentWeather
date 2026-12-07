import json
import json as jsonlib

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from agentweather import config
from agentweather.agents import run_agents
from agentweather.agents.report import report_due
from agentweather.drift import build_reference, data_drift, model_drift, psi
from agentweather.features import add_targets, build_features, feature_columns
from agentweather.hazards import detect, heat_index_c
from agentweather.llm import LLMClient
from agentweather.modeling import MODEL_FORMAT, REGRESSION_TARGETS, TabularForecaster
from agentweather.registry import LocalRegistry
from agentweather.store import LocalStore

# --- hazard rules ---------------------------------------------------------------------------------

def _forecast(**cols):
    idx = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC", name="target_time")
    base = {"aqi": 60.0, "temperature": 25.0, "humidity": 50.0, "uv_index": 2.0, "wind_speed": 10.0,
            "precipitation": 0.0}
    base.update(cols)
    return pd.DataFrame({k: np.full(24, v, dtype=float) if np.isscalar(v) else v for k, v in base.items()}, index=idx)


def test_no_hazards_on_a_calm_day():
    assert detect(_forecast()) == []


def test_most_severe_level_wins_and_peak_is_reported():
    aqi = np.full(24, 90.0)
    aqi[10:14] = [120, 180, 230, 160]
    hz = detect(_forecast(aqi=aqi))
    assert [h.key for h in hz] == ["aqi:very_unhealthy"]
    h = hz[0]
    assert h.peak_value == 230 and h.hours == 1 and h.threshold == 201


def test_heat_index_rule_and_cold_rule():
    assert heat_index_c(35, 70) > 41
    hz = {h.key for h in detect(_forecast(temperature=35.0, humidity=70.0))}
    assert "heat_index:danger" in hz
    assert "temperature:cold" in {h.key for h in detect(_forecast(temperature=3.0))}


# --- drift ---------------------------------------------------------------------------------------

def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ts = pd.Series(pd.date_range("2024-01-01", periods=24 * 31 * 3, freq="h", tz="UTC"))
    ts = ts[ts.dt.month == 1].reset_index(drop=True)
    ref = build_reference(pd.Series(rng.normal(0, 1, len(ts))), ts)[1]
    assert psi(rng.normal(0, 1, 5000), ref["edges"], ref["expected"]) < 0.02
    assert psi(rng.normal(1.5, 1, 5000), ref["edges"], ref["expected"]) > config.PSI_RETRAIN
    live_t = pd.Series(pd.date_range("2026-01-05", periods=168, freq="h", tz="UTC"))
    assert data_drift(pd.Series(rng.normal(3, 1, 168)), live_t, {1: ref})["score"] > config.PSI_RETRAIN


def test_model_drift_ratio_and_minimum_sample():
    pairs = pd.DataFrame({"forecast": np.zeros(100), "actual": np.full(100, 3.0)})
    assert model_drift(pairs, baseline_rmse=1.0)["score"] == pytest.approx(3.0)
    assert model_drift(pairs.head(10), baseline_rmse=1.0) is None


# --- LLM client ----------------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status, content):
        self.status_code, self._content = status, content
        self.text = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class FakeSession:
    """Answers like Groq. ``fail_models``: model ids that return HTTP 500."""

    def __init__(self, fail_models=()):
        self.fail_models, self.models_called = set(fail_models), []

    def post(self, url, json=None, **kw):  # noqa: A002 - mirrors requests
        self.models_called.append(json["model"])
        if json["model"] in self.fail_models:
            return FakeResponse(500, "server error")
        user = json["messages"][1]["content"]
        if '"key"' in user:  # alert request: answer for every hazard key in the prompt
            keys = [line.split('"key": "')[1].split('"')[0] for line in user.splitlines() if '"key": "' in line]
            body = {k: {"public": f"P {k}", "sensitive_groups": f"S {k}", "outdoor_workers": f"W {k}"} for k in keys}
        else:
            body = {"headline": "Hazy, warm day ahead", "text": "Report body. " * 40}
        return FakeResponse(200, jsonlib.dumps(body))


def test_llm_falls_back_to_second_model_and_logs_both_calls():
    session = FakeSession(fail_models={config.LLM_MODELS[0]})
    llm = LLMClient("run1", api_key="test", session=session)
    out = llm.chat("weather_report", "sys", "write", json_mode=True)
    assert out["headline"]
    assert [c["status"] for c in llm.calls] == ["error", "ok"]
    assert [c["model"] for c in llm.calls] == config.LLM_MODELS[:2]
    assert llm.calls[1]["latency_ms"] >= 0 and llm.calls[1]["prompt"]


def test_llm_without_key_returns_none_and_logs_failure():
    llm = LLMClient("run1", api_key="")
    assert llm.chat("alert", "s", "u") is None
    assert llm.calls[0]["status"] == "error"


# --- whole graph ---------------------------------------------------------------------------------

@pytest.fixture()
def setup(tmp_path):
    hours = 24 * 30
    ts = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=hours - 1),
                       periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(3)
    t = np.arange(hours)
    raw = pd.DataFrame({"timestamp": ts, "city": "Testville"})
    for col in config.OBS_COLUMNS:
        raw[col] = 20 + 3 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, hours)
    raw["aqi"] = 170 + rng.normal(0, 3, hours)          # persistently unhealthy air -> an AQI alert
    raw["humidity"] = 50 + rng.normal(0, 3, hours)
    raw["uv_index"] = np.clip(3 * np.sin(2 * np.pi * t / 24), 0, None)
    raw["precipitation"] = 0.0
    raw["wind_direction"] = rng.uniform(0, 360, hours)
    context = build_features(raw)

    labeled = add_targets(context).dropna(subset=["target_aqi", "target_rain"])
    feats = feature_columns(labeled)
    registry = LocalRegistry(tmp_path / "models")
    for target in REGRESSION_TARGETS + ["rain"]:
        if target == "rain":
            labeled = labeled.assign(target_rain=(rng.random(len(labeled)) < 0.2).astype(float))
            model = TabularForecaster(LogisticRegression(max_iter=500), classification=True)
        else:
            model = TabularForecaster(Ridge())
        model.fit(labeled, feats, target)
        registry.save(target, model, {"model_type": "ridge", "family": "classical_ml", "features": feats,
                                      "format": MODEL_FORMAT, "trained_until": str(ts[-1]),
                                      "test_metrics": {"rmse": 1.0}})
    local = context["timestamp"].dt.tz_convert(config.LOCAL_TIMEZONE)
    registry.save("drift_reference", {"aqi": build_reference(context["aqi"] - 100, local)},
                  {"model_type": "drift_reference", "test_metrics": {}})
    return LocalStore(tmp_path / "fs"), registry, context


def test_graph_end_to_end_with_llm(setup, monkeypatch):
    store, registry, context = setup
    monkeypatch.setattr("agentweather.notify.config.GITHUB_TOKEN", None)
    llm = LLMClient("x", api_key="test", session=FakeSession())
    state = run_agents(store, registry, context, force_report=True, llm=llm)

    # Forecast Agent: 24 hours x 8 metrics in the ledger, all 24 h ahead
    assert state["forecast"].shape == (24, 8)
    ledger = store.read(config.LEDGER_FG)
    assert len(ledger) == 24 * 8
    assert (pd.to_datetime(ledger["target_time"]) - pd.to_datetime(ledger["base_time"]) == pd.Timedelta(hours=24)).all()

    # Alert Agent: AQI ~170 -> unhealthy, messages from the LLM for all three audiences
    aqi = [a for a in state["alerts"] if a["metric"] == "aqi"][0]
    assert aqi["level"] == "unhealthy" and aqi["source"] == "llm" and aqi["is_new"]
    assert set(aqi["messages"]) == {"public", "sensitive_groups", "outdoor_workers"}

    # Weather Report Agent ran (new alert) with the LLM
    assert state["report"]["source"] == "llm" and state["report"]["headline"]

    # Drift Agent: AQI shifted by +100 vs its reference -> data drift; retrain not sent without a token
    drift = store.read(config.DRIFT_LOG_FG)
    row = drift[(drift.metric == "aqi") & (drift.drift_type == "data")].iloc[0]
    assert row["drifted"] and row["action"].startswith("retrain_not_sent")
    assert (drift[drift.drift_type == "model"]["level"] == "insufficient_data").all()

    # Logs: every LLM call, and the run record with the persisted state
    calls = store.read(config.CALL_LOG_FG)
    assert set(calls["agent"]) == {"alert", "weather_report"} and (calls["status"] == "ok").all()
    run = store.read(config.RUNS_FG).iloc[-1]
    assert json.loads(run["state_json"])["active_alerts"]


def test_second_run_reuses_alerts_and_skips_report(setup):
    store, registry, context = setup
    session = FakeSession()
    run_agents(store, registry, context, llm=LLMClient("x", api_key="test", session=session))
    n_calls = len(session.models_called)
    state = run_agents(store, registry, context, llm=LLMClient("y", api_key="test", session=session))
    assert state["new_alert_keys"] == []
    assert all(not a["is_new"] and a["source"] == "llm" for a in state["alerts"])
    assert state.get("report") is None                  # no new alert and today's report already written
    assert len(session.models_called) == n_calls        # no LLM calls at all on the second run


def test_graph_uses_templates_when_llm_is_down(setup):
    store, registry, context = setup
    llm = LLMClient("x", api_key="test", session=FakeSession(fail_models=set(config.LLM_MODELS)))
    state = run_agents(store, registry, context, force_report=True, llm=llm)
    assert all(a["source"] == "template" for a in state["alerts"])
    assert state["report"]["source"] == "template" and "AQI" in state["report"]["headline"]
    statuses = store.read(config.CALL_LOG_FG)["status"].value_counts().to_dict()
    assert statuses == {"error": 4, "fallback": 2}      # 2 agents x 2 models failed, then 2 template fallbacks


def test_report_schedule():
    run_at = pd.Timestamp("2026-03-10 03:00", tz="UTC")  # 08:00 in Karachi
    base = {"run_at": run_at, "new_alert_keys": []}
    assert report_due({**base, "previous": {"last_report_at": "2026-03-09 03:00:00+00:00"}})
    assert not report_due({**base, "previous": {"last_report_at": "2026-03-10 01:30:00+00:00"}})
    assert report_due({**base, "new_alert_keys": ["aqi:unhealthy"],
                       "previous": {"last_report_at": "2026-03-10 01:30:00+00:00"}})
