"""Tests for the upper-quantile humidity model, the seasonal model-drift baseline, LIME and the health checks."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from test_agents import FakeSession, _forecast, setup  # noqa: F401 - fixtures
from test_models import frame  # noqa: F401 - fixture

from agentweather import config, health
from agentweather.agents import run_agents
from agentweather.drift import model_drift, seasonal_factor, seasonal_factors
from agentweather.explain import compare_local, lime_explanation, local_explanation
from agentweather.hazards import detect, template_messages
from agentweather.llm import LLMClient
from agentweather.modeling import QuantileForecaster, TabularForecaster, pinball_loss
from agentweather.store import LocalStore

# --- upper-quantile humidity -----------------------------------------------------------------------


def test_quantile_forecaster_covers_its_quantile(frame):  # noqa: F811
    feats = [c for c in frame.columns if not c.startswith("target_") and c not in ("timestamp", "city")]
    q90 = QuantileForecaster("humidity", 0.9).fit(frame, feats, "humidity_upper")
    q50 = QuantileForecaster("humidity", 0.5).fit(frame, feats, "humidity_upper")
    y = frame["target_humidity"].to_numpy()
    upper, mid = q90.predict(frame, "humidity_upper"), q50.predict(frame, "humidity_upper")
    assert 0.8 <= (y <= upper).mean() <= 0.98       # in-sample coverage close to 90 %
    assert (upper >= mid).mean() > 0.9
    assert ((upper >= 0) & (upper <= 100)).all()      # clipped like humidity
    assert pinball_loss(y, upper, 0.9) < pinball_loss(y, mid, 0.9)


def test_humid_rule_uses_upper_quantile_and_says_may_reach():
    hum = np.full(24, 80.0)
    upper = np.full(24, 85.0)
    upper[5] = 93.0
    assert not [h for h in detect(_forecast(humidity=hum)) if h.level == "very_humid"]
    hz = [h for h in detect(_forecast(humidity=hum, humidity_upper=upper)) if h.metric == "humidity"]
    assert hz[0].level == "very_humid" and hz[0].basis == "upper_quantile" and hz[0].peak_value == 93
    assert "may reach 93" in template_messages(hz[0])["public"]
    # the dry rule and the heat index still use the mean forecast
    dry = [h for h in detect(_forecast(humidity=15.0, humidity_upper=30.0)) if h.metric == "humidity"]
    assert dry[0].level == "very_dry" and dry[0].basis == "forecast"


def test_graph_forecasts_humidity_upper_when_a_champion_exists(setup, monkeypatch):  # noqa: F811
    store, registry, context = setup
    monkeypatch.setattr("agentweather.notify.config.GITHUB_TOKEN", None)
    _, meta = registry.load_champion("humidity")
    model = QuantileForecaster("humidity", 0.9).fit(
        context.assign(target_humidity=context["humidity"].shift(-24)).dropna(subset=["target_humidity"]),
        meta["features"], "humidity_upper")
    registry.save("humidity_upper", model, {**meta, "model_type": "hist_gbm_q90", "quantile": 0.9})
    state = run_agents(store, registry, context, llm=LLMClient("x", api_key="test", session=FakeSession()))
    fc = state["forecast"]
    assert "humidity_upper" in fc and (fc["humidity_upper"] >= fc["humidity"]).all()
    assert "humidity_upper" in set(store.read(config.LEDGER_FG)["metric"])
    assert not [e for e in state["errors"] if "humidity_upper" in e]


# --- seasonal model-drift baseline ------------------------------------------------------------------


def test_seasonal_factors_scale_hard_months_and_never_lower_the_bar():
    months = pd.Series(np.repeat([1, 7], 1000))
    rng = np.random.default_rng(0)
    err = pd.Series(np.where(months == 1, rng.normal(0, 2, 2000), rng.normal(0, 1, 2000)))
    eval_mask = (months == 7).to_numpy()           # model tested in summer only
    f = seasonal_factors(err, months, eval_mask)
    assert f[7] == 1.0 and 1.8 < f[1] < 2.2
    assert seasonal_factors(err, months, (months == 1).to_numpy())[7] == 1.0   # an easier month is floored at 1
    assert seasonal_factor({"seasonal_factor": f}, 1) == f[1]
    assert seasonal_factor({"seasonal_factor": {"1": 1.5}}, 1) == 1.5            # JSON keys
    assert seasonal_factor(None, 1) == 1.0


def test_model_drift_uses_the_seasonal_baseline():
    pairs = pd.DataFrame({"forecast": np.zeros(100), "actual": np.full(100, 2.0)})
    plain, winter = model_drift(pairs, 1.0), model_drift(pairs, 1.0, factor=2.0)
    assert plain["score"] == pytest.approx(2.0) and winter["score"] == pytest.approx(1.0)
    assert winter["baseline_rmse"] == 2.0 and winter["test_rmse"] == 1.0 and winter["seasonal_factor"] == 2.0


# --- LIME ----------------------------------------------------------------------------------------


def test_lime_finds_the_driving_feature_and_agrees_with_shap():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 5)), columns=list("abcde"))
    X["target_y"] = 3 * X["a"] - 2 * X["c"] + rng.normal(0, 0.1, 600)
    model = TabularForecaster(make_pipeline(StandardScaler(), Ridge())).fit(X, list("abcde"), "y")
    row = X.tail(1)
    lime = lime_explanation(model, row, X, "y", top=2, num_samples=1000)
    assert set(lime["features"]) == {"a", "c"} and lime["surrogate_r2"] > 0.9
    weights = dict(lime["rules"])
    assert weights["a"] > 0 > weights["c"]
    shap_local = local_explanation(model, row, X)
    agree = compare_local(shap_local, lime["features"])
    assert agree["jaccard"] == 1.0 and agree["top1_match"]


# --- health checks -------------------------------------------------------------------------------


def test_health_checks_secrets_freshness_and_run_state(monkeypatch):
    now = pd.Timestamp("2026-12-12 12:00", tz="UTC")
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    monkeypatch.setattr(config, "HOPSWORKS_API_KEY", "x")
    secrets = {c["check"]: c["ok"] for c in health.check_secrets(in_actions=False)}
    assert secrets == {"secret:HOPSWORKS_API_KEY": True, "secret:GROQ_API_KEY": False}
    ctx = pd.DataFrame({"timestamp": pd.date_range(end=now - pd.Timedelta(hours=1), periods=5, freq="h")})
    assert health.check_freshness(ctx, now)["ok"]
    assert not health.check_freshness(ctx, now + pd.Timedelta(hours=5))["ok"]
    assert health.check_run_state({"run_at": str(now - pd.Timedelta(hours=2))}, now)["ok"]
    stale = health.check_run_state({"run_at": "2026-12-06 11:59:00+00:00"}, now)   # the stuck agent_runs job
    assert not stale["ok"] and "144.0 h old" in stale["detail"]
    assert health.check_run_state({}, now)["ok"]                                     # first run


class StuckJobStore(LocalStore):
    def materialization_status(self, names):
        return [{"check": f"materialization:{n}", "ok": n != config.RUNS_FG,
                 "detail": "stuck in INITIALIZING" if n == config.RUNS_FG else "finished"} for n in names]


def test_graph_records_degraded_health_and_alerts_once(setup, monkeypatch, tmp_path):  # noqa: F811
    _, registry, context = setup
    store = StuckJobStore(tmp_path / "fs2")
    sent = []
    monkeypatch.setattr("agentweather.notify.alert_team", lambda title, body, label="drift": sent.append(label) or [])
    monkeypatch.setattr("agentweather.notify.config.GITHUB_TOKEN", None)
    state = run_agents(store, registry, context, llm=LLMClient("x", api_key="test", session=FakeSession()))
    h = state["health"]
    assert h["status"] == "degraded" and f"materialization:{config.RUNS_FG}" in h["failed"]
    assert state["forecast"].shape[0] == 24                       # the forecast still ran
    assert sent.count("health") == 1
    saved = json.loads(store.read(config.RUNS_FG).iloc[-1]["state_json"])
    assert saved["health"]["status"] == "degraded" and saved["last_health_alert_at"] and saved["run_at"]
    run_agents(store, registry, context, llm=LLMClient("y", api_key="test", session=FakeSession()))
    assert sent.count("health") == 1                              # 24 h cooldown: no second issue


# --- team alerts: one open issue per label ---------------------------------------------------------


class FakeGitHub:
    def __init__(self, open_issues):
        self.open_issues, self.posts = open_issues, []

    def get(self, url, params=None, **kw):
        found = [{"number": n} for n, label in self.open_issues if label == params["labels"]]
        return type("R", (), {"status_code": 200, "json": lambda self: found})()

    def post(self, url, json=None, **kw):
        self.posts.append((url.split("/repos/owner/repo/")[1], json))
        return type("R", (), {"status_code": 201})()


@pytest.mark.parametrize("open_issues, expected_path, expected_sent", [
    ([], "issues", "github_issue:ok"),                                    # nothing open: new issue
    ([(8, "drift")], "issues/8/comments", "github_comment:#8:ok"),         # open drift issue: comment on it
    ([(9, "health")], "issues", "github_issue:ok"),                       # another label does not count
])
def test_alert_team_comments_on_the_open_issue(monkeypatch, open_issues, expected_path, expected_sent):
    from agentweather import notify

    gh = FakeGitHub(open_issues)
    monkeypatch.setattr(notify.requests, "get", gh.get)
    monkeypatch.setattr(notify.requests, "post", gh.post)
    monkeypatch.setattr(notify.config, "GITHUB_TOKEN", "t")
    monkeypatch.setattr(notify.config, "GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setattr(notify.config, "DISCORD_WEBHOOK_URL", None)
    sent = notify.alert_team("Drift", "details", label="drift")
    assert sent == [expected_sent]
    path, payload = gh.posts[0]
    assert path == expected_path
    assert ("labels" in payload) == (expected_path == "issues")


# --- run snapshot and fewer materialization jobs ---------------------------------------------------


def test_run_snapshot_keeps_state_and_dashboard_current_without_materialization(setup):  # noqa: F811
    from agentweather import dashboard_data as dd
    from agentweather.agents.persistence import load_previous_state

    store, registry, context = setup
    state = run_agents(store, registry, context, llm=LLMClient("t", api_key=None))
    snap = store.get_json(config.RUN_SNAPSHOT)
    assert snap["run"]["run_id"] == state["run_id"] and len(snap["ledger"]) == len(state["ledger_rows"])

    class SnapshotOnly(LocalStore):  # the tables are not materialized yet
        def read_since(self, *a, **k):
            return pd.DataFrame()

    lagging = SnapshotOnly(store.root)
    previous = load_previous_state(lagging, state["run_at"] + pd.Timedelta(hours=1))
    assert previous["run_at"] == str(state["run_at"])
    wide, meta = dd.latest_forecast(lagging)
    assert meta["run_id"] == state["run_id"] and len(wide) == config.HORIZON_HOURS
    assert dd.recent_runs(lagging)["run_id"].tolist() == [state["run_id"]]


class _Execution:
    def __init__(self, hours_ago, status):
        self.submission_time = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours_ago)
        self.state, self.final_status = ("FINISHED", status) if status else ("RUNNING", "UNDEFINED")


def _status(executions):
    from types import SimpleNamespace

    from agentweather.store import HopsworksStore

    job = SimpleNamespace(get_executions=lambda: executions)
    store = HopsworksStore.__new__(HopsworksStore)
    store.fs = SimpleNamespace(get_feature_group=lambda name, version: SimpleNamespace(materialization_job=job))
    return store.materialization_status(["agent_runs"])[0]


def test_materialization_flags_two_failures_in_a_row_or_a_stuck_run():
    assert _status([_Execution(1, "FAILED"), _Execution(7, "SUCCEEDED")])["ok"]          # one transient failure
    assert not _status([_Execution(1, "FAILED"), _Execution(7, "FAILED")])["ok"]
    assert not _status([_Execution(3, None), _Execution(9, "SUCCEEDED")])["ok"]          # stuck > 2 h
    assert _status([_Execution(0.5, None), _Execution(6, "SUCCEEDED")])["ok"]            # still running, recent
