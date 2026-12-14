"""AgentWeather dashboard, presented as a weather report.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file app/streamlit_app.py, secrets HOPSWORKS_API_KEY and
               HOPSWORKS_PROJECT (see app/README section in the main README).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Streamlit Cloud secrets -> environment, before the package reads its configuration.
try:
    for _k in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "CITY_NAME", "CITY_LAT", "CITY_LON", "CITY_TIMEZONE"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except FileNotFoundError:  # no secrets.toml locally: .env is used instead
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from agentweather import config, eda  # noqa: E402
from agentweather import dashboard_data as dd  # noqa: E402
from agentweather.hazards import round_peak  # noqa: E402

st.set_page_config(page_title=f"AgentWeather · {config.CITY}", page_icon="🌤️", layout="wide")

LEVEL_COLOUR = {0: "#5b8def", 1: "#f5a623", 2: "#f76b1c", 3: "#d0021b", 4: "#7e0023"}
LABELS = {
    "aqi": "AQI (US)",
    "temperature": "Temperature (°C)",
    "precipitation": "Precipitation (mm/h)",
    "rain_probability": "Chance of rain (%)",
    "humidity": "Humidity (%)",
    "humidity_upper": "Humidity, likely max (%)",
    "uv_index": "UV index",
    "wind_speed": "Wind speed (km/h)",
    "wind_direction": "Wind direction (°)",
}


# --- cached loaders ------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Connecting to the feature store…")
def store():
    from agentweather.store import get_store

    return get_store()


@st.cache_resource(show_spinner=False)
def registry():
    from agentweather.registry import HopsworksRegistry, LocalRegistry

    s = store()
    return HopsworksRegistry(s.project) if hasattr(s, "project") else LocalRegistry()


@st.cache_data(ttl=600, show_spinner="Loading the latest forecast…")
def load_forecast():
    return dd.latest_forecast(store())


@st.cache_data(ttl=600, show_spinner="Loading agent runs…")
def load_runs():
    return dd.recent_runs(store())


@st.cache_data(ttl=900, show_spinner="Loading observations…")
def load_observations():
    return dd.live_observations(past_days=2)


@st.cache_data(ttl=600, show_spinner="Loading agent logs…")
def load_logs():
    return dd.call_log(store()), dd.drift_log(store())


@st.cache_data(ttl=6 * 3600, show_spinner="Loading model metadata…")
def load_metas():
    return {t: registry().load_champion_meta(t) for t in dd.MODEL_TARGETS}


@st.cache_data(ttl=6 * 3600, show_spinner="Loading explanations…")
def load_artifact(name: str):
    """Training artifacts saved in the registry: ``explanations`` (SHAP + LIME) and ``drift_reference``."""
    try:
        model, _ = registry().load_champion(name)
        return model
    except Exception:  # noqa: BLE001 - older deployments have no such artifact yet
        return None


@st.cache_data(ttl=6 * 3600, show_spinner="Loading the history for EDA (first load takes a minute)…")
def load_eda():
    return dd.eda_frame(store())


@st.cache_data(ttl=3600, show_spinner="Scoring past forecasts…")
def load_skill():
    return dd.forecast_skill(store())


def local(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(config.LOCAL_TIMEZONE)


# --- page ----------------------------------------------------------------------------------------

forecast, fmeta = load_forecast()
runs = load_runs()
obs = load_observations()

st.title(f"🌤️ {config.CITY} weather & air quality")
issued = local(fmeta["made_at"]).strftime("%A %d %B %Y, %H:%M") if fmeta else "n/a"
st.caption(
    f"Next 24 hours · forecast issued {issued} ({config.LOCAL_TIMEZONE}) · "
    "by the AgentWeather agents (LangGraph) · data: Open-Meteo, Copernicus CAMS"
)

tab_report, tab_agents, tab_models, tab_eda = st.tabs(
    ["📰 Weather report", "🤖 Agent activity", "🧠 Models & explanations", "📊 Data exploration"]
)

# ===== Weather report =============================================================================
with tab_report:
    if obs is not None and not obs.empty:
        now = obs.iloc[-1]
        band, colour = dd.aqi_band(now["aqi"])
        c = st.columns(6)
        c[0].metric("Temperature", f"{now['temperature']:.1f} °C")
        c[1].metric("Air quality (AQI)", f"{now['aqi']:.0f}", band, delta_color="off")
        c[2].metric("Humidity", f"{now['humidity']:.0f} %")
        c[3].metric(
            "Wind", f"{now['wind_speed']:.0f} km/h", f"from {dd.compass(now['wind_direction'])}", delta_color="off"
        )
        c[4].metric("UV index", f"{now['uv_index']:.1f}")
        c[5].metric("Rain (last hour)", f"{now['precipitation']:.1f} mm")
        st.caption(f"Observed at {local(now['timestamp']):%H:%M}.")

    latest_run = runs.iloc[-1] if not runs.empty else None
    alerts = json.loads(latest_run["alerts_json"]) if latest_run is not None else []
    if latest_run is not None:
        age_h = (pd.Timestamp.now(tz="UTC") - latest_run["run_at"]).total_seconds() / 3600
        msg = f"Alerts and report from the agent run at {local(latest_run['run_at']):%a %d %b %H:%M}"
        if age_h > 2:
            st.warning(f"{msg}, {age_h:.0f} h ago. Newer runs appear after Hopsworks materializes the run log "
                       "(hourly at :25 UTC).")
        else:
            st.caption(f"{msg}.")
    if alerts:
        st.subheader("⚠️ Active alerts")
        for a in alerts:
            sev = LEVEL_COLOUR.get(a["severity"], "#888")
            peak = local(a["peak_time"]).strftime("%a %H:%M")
            verb = "may reach" if a.get("basis") == "upper_quantile" else "peak"
            title = (
                f"{a['metric'].replace('_', ' ').upper()} · {a['level'].replace('_', ' ')} · "
                f"{verb} {round_peak(a['metric'], a['peak_value']):g} at {peak}"
            )
            st.markdown(
                f"<div style='border-left:6px solid {sev};padding:6px 12px;background:rgba(0,0,0,0.03);"
                f"margin-bottom:4px'><b>{title}</b></div>",
                unsafe_allow_html=True,
            )
            t1, t2, t3 = st.tabs(["General public", "Sensitive groups", "Outdoor workers"])
            t1.write(a["messages"]["public"])
            t2.write(a["messages"]["sensitive_groups"])
            t3.write(a["messages"]["outdoor_workers"])
    else:
        st.success("No weather or air-quality hazards expected in the next 24 hours.")

    reports = runs[runs["report_written"].astype(bool)] if not runs.empty else runs
    if not reports.empty:
        r = reports.iloc[-1]
        st.subheader(f"📰 {r['report_headline']}")
        st.caption(
            f"Written {local(r['run_at']):%A %H:%M} by the Weather Report Agent "
            f"({'LLM' if r['report_source'] == 'llm' else 'rule-based fallback'})"
        )
        st.write(r["report_text"])

    st.subheader("Next 24 hours")
    if forecast.empty:
        st.info("No forecast in the ledger yet: the hourly job has not run or its logs are not materialized yet.")
    else:
        fc = forecast.copy()
        fc.index = fc.index.tz_convert(config.LOCAL_TIMEZONE)
        hist = obs.set_index("timestamp").tz_convert(config.LOCAL_TIMEZONE) if not obs.empty else pd.DataFrame()
        cols = st.columns(2)
        thresholds = {m: lv for m, lv in config.HAZARD_THRESHOLDS.items()}
        for i, m in enumerate(["temperature", "aqi", "humidity", "uv_index", "wind_speed", "rain_probability"]):
            if m not in fc:
                continue
            fig = go.Figure()
            y = fc[m] * (100 if m == "rain_probability" else 1)
            if m in hist and not hist.empty:
                fig.add_scatter(
                    x=hist.index[-24:], y=hist[m].iloc[-24:], name="observed", mode="lines", line={"color": "#9aa5b1"}
                )
            if m == "rain_probability":
                fig.add_bar(x=fc.index, y=y, name="forecast", marker_color="#3b6fb6")
                if "precipitation" in fc:
                    fig.add_scatter(
                        x=fc.index,
                        y=fc["precipitation"],
                        name="rain (mm/h)",
                        yaxis="y2",
                        mode="lines",
                        line={"color": "#1d3f72", "dash": "dot"},
                    )
                    fig.update_layout(
                        yaxis2={"overlaying": "y", "side": "right", "title": "mm/h", "rangemode": "tozero"}
                    )
            else:
                fig.add_scatter(x=fc.index, y=y, name="forecast", mode="lines+markers", line={"color": "#1d3f72"})
            peak = y
            if m == "humidity" and "humidity_upper" in fc:
                fig.add_scatter(x=fc.index, y=fc["humidity_upper"], name="likely max (upper quantile)",
                                mode="lines", line={"color": "#3b6fb6", "dash": "dot"})
                peak = fc["humidity_upper"]
            lowest = min((lo for _, lo in thresholds.get(m, [])), default=None)
            if lowest is not None and peak.max() >= 0.7 * lowest:
                fig.add_hline(
                    y=lowest,
                    line_dash="dash",
                    line_color="#d0021b",
                    annotation_text="hazard threshold",
                    annotation_position="top left",
                )
            fig.update_layout(
                title=LABELS[m] + (" · dotted: likely max" if m == "humidity" and "humidity_upper" in fc else ""),
                height=260, margin={"l": 10, "r": 10, "t": 40, "b": 10}, showlegend=False,
            )
            cols[i % 2].plotly_chart(fig, width="stretch")

        if "wind_direction" in fc:
            w = fc[["wind_speed", "wind_direction"]].iloc[::3]
            fig = go.Figure(
                go.Barpolar(
                    r=w["wind_speed"],
                    theta=w["wind_direction"],
                    text=[f"{t:%a %H:%M}" for t in w.index],
                    marker_color=w["wind_speed"],
                    marker_colorscale="Blues",
                )
            )
            fig.update_layout(
                title="Wind: direction it blows from (every 3 h), length = speed",
                polar={"angularaxis": {"direction": "clockwise", "rotation": 90}},
                height=330,
                margin={"l": 10, "r": 10, "t": 40, "b": 10},
            )
            cols[0].plotly_chart(fig, width="stretch")
        table = fc.copy()
        table["rain_probability"] = table.get("rain_probability", np.nan) * 100
        table["wind_from"] = table["wind_direction"].map(dd.compass) if "wind_direction" in table else ""
        table.index = table.index.strftime("%a %H:%M")
        cols[1].dataframe(
            table.drop(columns=["wind_direction"], errors="ignore").round(1).rename(columns=LABELS), height=330
        )
        st.caption(
            "Models: " + ", ".join(f"{k}: {v['model_type']} v{v['model_version']}" for k, v in fmeta["models"].items())
        )

# ===== Agent activity =============================================================================
with tab_agents:
    calls, drift = load_logs()
    k = st.columns(4)
    k[0].metric("Agent runs (14 days)", len(runs))
    k[1].metric("LLM calls", len(calls))
    failed = calls[calls["status"] != "ok"] if not calls.empty else calls
    k[2].metric(
        "Failed / fallback calls",
        len(failed),
        f"{100 * len(failed) / max(len(calls), 1):.0f}% of calls",
        delta_color="inverse",
    )
    k[3].metric("Drift events (retrain level)", int(drift["drifted"].sum()) if not drift.empty else 0)

    st.subheader("System health")
    state = json.loads(runs.iloc[-1]["state_json"]) if not runs.empty else {}
    health = state.get("health")
    if not health:
        st.info("No health check recorded yet (added on 12 Dec 2026; shown after the next run is materialized).")
    else:
        checked = local(health["checked_at"]).strftime("%a %d %b %H:%M")
        if health["status"] == "ok":
            st.success(f"All {len(health['checks'])} checks passed at {checked}.")
        else:
            st.error(f"Degraded at {checked}: {', '.join(health['failed'])}. The forecast still ran.")
        st.dataframe(
            pd.DataFrame(health["checks"]).assign(ok=lambda d: d["ok"].map({True: "✅", False: "❌"})),
            width="stretch", hide_index=True,
        )
        st.caption("Checked at the start of every run: secrets, data freshness, saved run state and the Hopsworks "
                   "materialization jobs. A failure alerts the team on GitHub (label `health`; one issue, "
                   "later failures as comments).")

    st.subheader("Alerts issued")
    hist = dd.alerts_history(runs) if not runs.empty else pd.DataFrame()
    if hist.empty:
        st.info("No alerts in the last 14 days.")
    else:
        new = hist[hist["is_new"]]
        st.dataframe(
            new.assign(run_at=new["run_at"].dt.tz_convert(config.LOCAL_TIMEZONE).dt.strftime("%d %b %H:%M"))[
                ["run_at", "metric", "level", "peak_value", "source", "public"]
            ],
            width="stretch",
        )
        per_run = hist.groupby("run_at").size().rename("active alerts").reset_index()
        st.plotly_chart(
            px.bar(per_run, x="run_at", y="active alerts", height=220, title="Active alerts per hourly run"),
            width="stretch",
        )

    st.subheader("LLM calls (Alert + Weather Report agents)")
    if calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        c1, c2 = st.columns(2)
        c1.plotly_chart(
            px.histogram(
                calls,
                x="called_at",
                color="status",
                height=260,
                title="Calls by status",
                color_discrete_map={"ok": "#2e7d32", "error": "#d0021b", "fallback": "#f5a623"},
            ),
            width="stretch",
        )
        ok = calls[calls["status"] == "ok"]
        c2.plotly_chart(
            px.box(ok, x="agent", y="latency_ms", color="model", height=260, title="Latency of successful calls (ms)"),
            width="stretch",
        )
        st.markdown("**Failure log** (errors and template fallbacks)")
        if failed.empty:
            st.success("No failed LLM calls.")
        else:
            st.dataframe(
                failed[["called_at", "agent", "model", "status", "error", "latency_ms"]], width="stretch"
            )

    st.subheader("Drift monitoring")
    if drift.empty:
        st.info("No drift checks logged yet.")
    else:
        d = drift.dropna(subset=["score"])
        if not d.empty:
            fig = px.line(
                d,
                x="checked_at",
                y="score",
                color="metric",
                facet_row="drift_type",
                height=420,
                title="Drift scores (data: PSI vs same-month training data; model: recent RMSE / test RMSE)",
            )
            fig.update_yaxes(matches=None)
            st.plotly_chart(fig, width="stretch")
        st.dataframe(
            drift.sort_values("checked_at", ascending=False)[
                ["checked_at", "metric", "drift_type", "score", "threshold", "level", "action"]
            ].head(60),
            width="stretch",
        )
    reference = load_artifact("drift_reference") or {}
    factors = {m: r.get("seasonal_factor") for m, r in reference.items()
               if isinstance(r, dict) and r.get("seasonal_factor")}
    if factors:
        st.markdown("**Seasonal model-drift baseline**: test RMSE × factor for the month. 24 h-ahead error is larger "
                    "in winter, so the same live error is less alarming in February than in August.")
        tbl = pd.DataFrame(factors).sort_index()
        tbl.index = [pd.Timestamp(2026, int(m), 1).strftime("%b") for m in tbl.index]
        st.dataframe(tbl.T.round(2), width="stretch")

    st.subheader("Forecast skill in production (last 7 days)")
    skill = load_skill()
    st.dataframe(
        skill.round(3) if not skill.empty else pd.DataFrame({"info": ["no matured forecasts yet"]}),
        width="stretch",
    )

# ===== Models & SHAP ==============================================================================
with tab_models:
    metas = load_metas()
    st.subheader("Champion models (test period, 24 h ahead)")
    st.dataframe(
        dd.model_table({t: m for t, m in metas.items()
                        if m and m.get("family") != "reference" and t != "humidity_upper"}),
        width="stretch",
    )
    st.caption(
        "Each model is compared with the naive forecast (the value 24 hours earlier). "
        "Candidates: SARIMAX (statistical), Ridge / Random Forest / gradient boosting (classical ML), LSTM."
    )
    st.subheader("What drives each forecast (SHAP)")
    cols = st.columns(2)
    shown = [t for t in dd.MODEL_TARGETS if metas.get(t) and metas[t].get("shap_importance")]
    for i, t in enumerate(shown):
        imp = pd.Series(metas[t]["shap_importance"]).sort_values().tail(10)
        fig = px.bar(
            x=imp.values,
            y=imp.index,
            orientation="h",
            height=320,
            title=f"{t}: {metas[t].get('shap_model')} (mean |SHAP|)",
        )
        fig.update_layout(margin={"l": 10, "r": 10, "t": 40, "b": 10}, xaxis_title="", yaxis_title="")
        cols[i % 2].plotly_chart(fig, width="stretch")

    q = metas.get("humidity_upper")
    if q and q.get("test_metrics"):
        tm = q["test_metrics"]
        st.subheader("Humidity peaks: upper-quantile model for the Alert Agent")
        st.markdown(
            f"A mean forecast smooths short humid spells away, so the *very humid* alert (≥ 90 %) is tested against "
            f"the **{int(round(100 * q['quantile']))}th percentile** forecast instead ({q['model_type']}, "
            f"quantile chosen on validation alert F1)."
        )
        c = st.columns(4)
        gain = tm["alert_f1"] - tm["mean_model_alert_f1"]
        c[0].metric("Alert F1 (test)", f"{tm['alert_f1']:.2f}", f"{gain:+.2f} vs mean model")
        c[1].metric("Recall", f"{tm['alert_recall']:.0%}")
        c[2].metric("Precision", f"{tm['alert_precision']:.0%}")
        c[3].metric("Coverage", f"{tm['coverage']:.0%}", "share of hours at or below it", delta_color="off")

    exp = load_artifact("explanations")
    if exp and exp.get("targets"):
        st.subheader("One forecast, two explanations: SHAP vs LIME")
        st.caption(
            f"Newest test hour ({local(exp['row_time']):%d %b %Y %H:%M}). SHAP: exact contribution of each feature "
            "(TreeExplainer / linear SHAP). LIME: a linear surrogate fitted to the model around this hour, weight per "
            "1 SD change of the feature. Agreement = overlap of their top-8 features."
        )
        names = list(exp["targets"])
        t = st.selectbox("Target", names, format_func=lambda n: LABELS.get(n, n))
        e = exp["targets"][t]
        c = st.columns(3)
        c[0].metric("Model", e["model"], "deployed champion" if e.get("deployed") else "best tabular model",
                    delta_color="off")
        c[1].metric("Top-8 overlap (Jaccard)", f"{e['agreement']['jaccard']:.2f}",
                    "same top feature" if e["agreement"]["top1_match"] else "different top feature", delta_color="off")
        c[2].metric("LIME surrogate fit (R²)", f"{e['lime_surrogate_r2']:.2f}")
        c1, c2 = st.columns(2)
        for col, title, items in [(c1, "SHAP (contribution)", list(e["shap_local"].items())),
                                  (c2, "LIME (weight per 1 SD)", [tuple(r) for r in e["lime_rules"]])]:
            s = pd.Series(dict(items)).iloc[::-1]
            fig = px.bar(x=s.values, y=s.index, orientation="h", height=330, title=title,
                         color=s.values > 0, color_discrete_map={True: "#d0021b", False: "#3b6fb6"})
            fig.update_layout(margin={"l": 10, "r": 10, "t": 40, "b": 10}, xaxis_title="", yaxis_title="",
                              showlegend=False)
            col.plotly_chart(fig, width="stretch")
        agree = pd.DataFrame([{"target": LABELS.get(n, n), "model": v["model"],
                               "top-8 overlap": v["agreement"]["jaccard"],
                               "same top feature": v["agreement"]["top1_match"],
                               "LIME R²": v["lime_surrogate_r2"]} for n, v in exp["targets"].items()])
        st.dataframe(agree.round(2), width="stretch", hide_index=True)

# ===== EDA ========================================================================================
with tab_eda:
    if st.toggle("Load the full history (Jan 2023 to today)", value=False):
        df = load_eda()
        st.markdown(
            f"**{len(df):,} hourly records** from {df['local_time'].min():%d %b %Y} to "
            f"{df['local_time'].max():%d %b %Y}. Full analysis: `notebooks/01_eda.ipynb`."
        )
        st.dataframe(eda.summary(df), width="stretch")
        metric = st.selectbox("Metric", list(eda.METRICS), format_func=lambda m: eda.METRICS[m])
        c1, c2 = st.columns(2)
        daily = df.set_index("local_time")[metric].resample("D").agg(["mean", "min", "max"]).reset_index()
        fig = go.Figure(
            [
                go.Scatter(x=daily["local_time"], y=daily["max"], line={"width": 0}, showlegend=False),
                go.Scatter(
                    x=daily["local_time"], y=daily["min"], fill="tonexty", line={"width": 0}, name="daily range"
                ),
                go.Scatter(x=daily["local_time"], y=daily["mean"], name="daily mean", line={"color": "#1d3f72"}),
            ]
        )
        fig.update_layout(title=f"{eda.METRICS[metric]} over time", height=300)
        c1.plotly_chart(fig, width="stretch")
        c2.plotly_chart(
            px.histogram(df, x=metric, nbins=60, height=300, title="Distribution"), width="stretch"
        )
        hour = df.groupby(df["local_time"].dt.hour)[metric].median()
        month = df.groupby(df["local_time"].dt.month)[metric].median()
        c1.plotly_chart(
            px.line(
                x=hour.index,
                y=hour.values,
                markers=True,
                height=260,
                title="Median by local hour",
                labels={"x": "hour", "y": metric},
            ),
            width="stretch",
        )
        c2.plotly_chart(
            px.line(
                x=month.index,
                y=month.values,
                markers=True,
                height=260,
                title="Median by month",
                labels={"x": "month", "y": metric},
            ),
            width="stretch",
        )
        st.markdown("**24-hour predictability** (how close tomorrow is to today at the same hour)")
        st.dataframe(eda.persistence_table(df), width="stretch")
        st.markdown("**How often each hazard level was reached**")
        st.dataframe(eda.hazard_counts(df), width="stretch")
        corr = df[list(eda.METRICS) + ["pm2_5", "pm10", "dew_point", "pressure"]].corr().round(2)
        st.plotly_chart(
            px.imshow(
                corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, height=520, title="Correlations"
            ),
            width="stretch",
        )
    else:
        st.info("Exploratory analysis of the full 4-year history. Switch the toggle on to load it.")
