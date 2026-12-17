# AgentWeather

Agentic multi-metric weather & AQI forecasting: 10Pearls SHINE Internship, Cohort 10 (Data Science track).

**Live dashboard: <https://agentweatherbyfiza.streamlit.app/>** · Final report: [docs/report.md](docs/report.md)

AgentWeather forecasts **AQI, temperature, precipitation (mm + rain probability), humidity, UV index and wind
(speed + direction)** 24 hours ahead for one city (default **Karachi**). It runs on a serverless stack:
GitHub Actions, the Hopsworks Feature Store & Model Registry, a LangGraph agent layer and a Streamlit dashboard.

```
Open-Meteo weather ─┐                                   ┌─> Forecast Agent ─> Alert Agent ─> Weather Report Agent ─> Dashboard
Open-Meteo CAMS AQ ─┴─> Feature pipeline (hourly) ─> Hopsworks Feature Store & Model Registry
                                                        ├─> Training pipeline (daily) <── retrain trigger ── Drift Agent
```

## Roadmap

- [x] **M1 · Data & features**: ingestion, source fusion, imputation, features, backfill, local/Hopsworks store
- [x] **M1 · Training v1**: naive baseline, Ridge/Logistic, Random Forest, HistGBM; time split; champion/challenger registry
- [x] **M1 · CI/CD**: hourly feature job, daily + on-drift training job, tests + lint on every push
- [x] **M2 · EDA notebook** for every metric ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb))
- [x] **M2 · Statistical (Fourier-seasonal SARIMAX) and deep-learning (LSTM) models**, plus Poisson loss for rain amount
- [x] **M2 · Explainability** with SHAP (global importance per target, saved with every registered model)
- [x] **M3 · LangGraph agents**: Forecast, Alert, Weather Report, Drift (Groq LLM + rule-based fallbacks)
- [x] **M3 · Logs in the feature store**: forecast ledger, agent call/failure log, drift log
- [x] **M4 · Streamlit dashboard** ([app/streamlit_app.py](app/streamlit_app.py), Streamlit Community Cloud)
- [x] **M5 · Final report** ([docs/report.md](docs/report.md)) and agent evaluation ([docs/agent_evaluation.md](docs/agent_evaluation.md))
- [x] **M6 · Extensions**
  - upper-quantile humidity model for alerts: alert F1 0.25 → 0.64 on the test period
  - seasonal model-drift baseline: winter false alarms, e.g. humidity 65% → 0%
  - LIME next to SHAP, with their agreement measured
  - health check at the start of every agent run

## Project layout

```
agentweather/        library code
  config.py          city, metrics, feature-store names (env-overridable)
  sources.py         Open-Meteo weather + air-quality clients and source fusion
  features.py        imputation, time/derived features, 24h targets
  store.py           Hopsworks feature store, local Parquet fallback
  modeling.py        forecasters (SARIMAX, Ridge/RF/HistGBM, LSTM), time split, metrics
  explain.py         SHAP (tree + exact linear) and LIME explanations, SHAP/LIME agreement
  health.py          pipeline health checks (secrets, freshness, run state, materialization jobs)
  eda.py             EDA tables and plots (notebook + dashboard)
  registry.py        Hopsworks model registry, local fallback
  hazards.py         hazard thresholds (EPA AQI, WHO UV, PMD heat, Beaufort wind, AMS rain) and detection
  llm.py             Groq client: model fallback chain, JSON validation, every call logged
  drift.py           data drift (PSI vs. same-month reference) and model drift (live vs. test RMSE)
  notify.py          retrain trigger (repository_dispatch + issue) and team alerts
  dashboard_data.py  data loaders and helpers for the dashboard
  evaluation.py      agent evaluation: alert backtest, drift false-alarm/detection rates, LLM stats
  agents/            LangGraph graph: state, Forecast, Alert, Weather Report, Drift agents, log persistence
app/
  streamlit_app.py   dashboard (Streamlit Community Cloud)
notebooks/
  01_eda.ipynb       EDA of all six metrics, with findings
pipelines/
  feature_pipeline.py  feature ingestion
  hourly.py            hourly job: ingestion + agent graph
  backfill.py          historical backfill
  training_pipeline.py daily / on-drift job
  evaluate_agents.py   agent performance report (docs/agent_evaluation.md)
docs/
  report.md            final report
tests/               pytest unit tests (no network needed)
.github/workflows/   CI, hourly features, daily training
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, ~200 MB
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env        # add HOPSWORKS_API_KEY, or leave empty to use a local Parquet store

python -m pipelines.backfill --start 2023-01-01   # ~34k hourly rows
python -m pipelines.feature_pipeline              # newest hours
python -m pipelines.training_pipeline             # train, evaluate, register
pytest -q
```

## GitHub Actions setup

| Kind | Name | Value |
|---|---|---|
| Secret | `HOPSWORKS_API_KEY` | API key from app.hopsworks.ai |
| Variable | `HOPSWORKS_PROJECT` | your Hopsworks project name |
| Secret | `GROQ_API_KEY` | Groq API key (agents fall back to templates without it) |
| Secret (optional) | `DISCORD_WEBHOOK_URL` | team alerts for drift and failures |
| Variable (optional) | `CITY_NAME`, `CITY_LAT`, `CITY_LON` | change the city |

`GITHUB_TOKEN` is provided by Actions. The hourly workflow uses it to send the `drift-detected` repository_dispatch
that starts a retrain and to alert the team: a GitHub issue per label (`drift`, `health`), with later events added
as comments while it is open.

Run the backfill once (locally, with the key in `.env`) before the scheduled jobs start.

**Hourly trigger.** GitHub's built-in cron is best effort and ran the hourly job only about twice a day, so the
hourly workflow has no `schedule:`. An external scheduler (cron-job.org, free) starts it at :05 every hour with:

```
POST https://api.github.com/repos/<owner>/AgentWeather/actions/workflows/hourly.yml/dispatches
Authorization: Bearer <fine-grained token: this repo only, Actions read & write>
Accept: application/vnd.github+json
Body: {"ref":"main"}
```

A `204 No Content` response means the run was queued. The daily training workflow keeps its GitHub cron; a delay of
a few hours does not matter there.

## Data & design decisions

**Sources.** Open-Meteo weather models (forecast API live, historical-forecast API for the backfill, so training and serving
data match) and Copernicus CAMS air quality via Open-Meteo (US AQI and pollutants). Neither needs an API key.

**Fusion.** Outer join on the UTC hour. UV index is reported by both sources: the weather model has priority and CAMS fills
its gaps (`uv_source` records which was used). Hours after "now" (model forecasts) are discarded.

**Imputation.** Hourly re-index → precipitation gaps = 0 mm → wind direction forward/back-fill (circular) → other
variables: linear interpolation for gaps ≤ 6 h, else the same hour of the previous day, else ffill/bfill. Every filled
value is flagged (`imputed_<col>`, `n_imputed`).

**Features.** Hour/day/month (+ cyclical sin/cos), weekend flag, wind u/v components, lags (1, 3, 6, 24 h), rate of
change (1, 3, 24 h), rolling mean (3, 6, 24 h) and 24 h rolling std/sum.

**Targets.** Each observation shifted 24 h ahead on a strict hourly grid. Wind direction is predicted via u/v
components. Rain probability is a classifier on `precip > 0.1 mm`. The newest 24 h have no target and are only used for forecasting.

**Models.** Every candidate has the same `fit(frame) / predict(frame)` interface, and the forecast for t+24 h uses rows ≤ t only:

* *baseline*: persistence (value at t).
* *statistical*: regression with ARMA(2,1) errors. Fourier daily and yearly terms carry the seasonality, and the
  24-step forecast from every origin is computed in one pass from the Kalman-filtered states (Z·T²⁴·a<sub>t|t</sub>).
  A unit test checks this against statsmodels' own `forecast()`.
* *classical ML*: Ridge / Logistic, Random Forest, HistGradientBoosting (+ Poisson loss for rain amount).
* *deep learning*: one LSTM over the previous 48 h, predicting all regression targets jointly.

**Explainability.** SHAP values (TreeExplainer for trees, exact linear SHAP for Ridge/Logistic) on 500 test rows.
The top features are stored in each registered model's metadata, and charts go to `reports/shap/`.
Each training run also explains the deployed models' newest test forecast with SHAP **and** LIME (sampled around
the forecast hour) and stores both, with their top-feature overlap, as the `explanations` registry artifact.

**Evaluation.** Chronological train/val/test (70/15/15) with a 24 h purge between parts. RMSE, MAE and R² against
a naive persistence baseline (value 24 h before the target time).

**Promotion.** The best validation model is refit on train+val and scored on test. It replaces the registry champion
only if it beats it on test rows the champion never saw.

## Results (Karachi, train 2023-01 → 2025-06, test 2026-05 → 2026-12)

Test RMSE per model family (lower is better; **bold** = best):

| Metric | Naive | SARIMAX | Ridge | Random Forest | HistGBM | LSTM |
|---|---|---|---|---|---|---|
| AQI | 12.43 | 11.26 | 9.69 | 9.85 | **9.58** | 10.32 |
| Temperature (°C) | 0.881 | 1.573 | 0.831 | **0.814** | 0.831 | 0.905 |
| Precipitation (mm/h) ¹ | 0.066 | 0.068 | 0.071 | 0.053 | 0.064 | 0.071 |
| Humidity (%) | 9.77 | 11.38 | 8.81 | **8.53** | 8.68 | 9.13 |
| UV index | 0.518 | 0.559 | 0.457 | **0.429** | 0.443 | 0.502 |
| Wind speed (km/h) | 3.02 | 3.26 | 2.82 | **2.76** | 2.89 | 3.93 |
| Rain probability (√Brier) | 0.195 | – | 0.145 (logistic) | **0.141** | **0.141** | – |
| Wind direction (circular MAE) | 18.3° | | | | | deployed u/v models: **16.5°** |

¹ HistGBM with Poisson loss reaches **0.052**, the best on test. Validation picks a different model for
precipitation because the validation window has few rain events, so precipitation-amount scores are noisy.

**Takeaways.** Tree ensembles and Ridge beat persistence on every metric. The gain is largest for AQI (−23% RMSE)
and wind direction, and smallest for temperature and UV, where persistence is already strong (r ≈ 0.97 at 24 h, see the
EDA). SARIMAX only captures seasonality plus short memory, so it beats persistence on AQI but not on the near-periodic
metrics. SHAP shows the drivers: PM2.5 and its rolling means for AQI, current value and 24 h lag for temperature, UV and
humidity, and pressure tendency for wind and rain.

## Agent layer (LangGraph)

`pipelines/hourly.py` ingests the newest hours and runs one LangGraph `StateGraph`. All nodes read and write one shared
`AgentState`, and the previous run's state is reloaded from the `agent_runs` feature group, so alerts are not repeated:

```
forecast ─> alert ─> weather_report (daily, 06:00 local) ─> drift ─> log
```

* **Forecast Agent** loads the champion model for each target, forecasts the next 24 hours and writes them to the
  **forecast ledger**. Once the target hour has passed, each forecast is paired with the observed value.
* **Alert Agent** checks the forecast against hazard thresholds (EPA AQI bands, WHO UV, PMD heatwave ≥ 40 °C,
  heat index, Beaufort wind ≥ 39 km/h, heavy rain ≥ 7.6 mm/h, humidity extremes, cold ≤ 5 °C). New hazards get messages
  for the public, sensitive groups and outdoor workers from the LLM. If the LLM fails, rule-based templates are used.
* **Weather Report Agent** writes a short daily news-style report from the forecast and alerts.
* **Drift Agent** checks *data drift* (PSI of the last 7 days against the same month in the training data, with
  per-metric thresholds calibrated on the training data's own 7-day windows: 95th / 99th percentile, at least
  0.25 / 0.5) and *model drift* (live RMSE from the ledger ≥ 1.5× test RMSE, at least 48 pairs).
  On drift it triggers the training workflow and opens an issue, with a 24-hour cooldown.

**LLM.** Groq `openai/gpt-oss-120b`, falling back to `openai/gpt-oss-20b`, in JSON mode with schema validation.
Every call, including failed ones, is written to `agent_call_log` with agent, model, latency, tokens and error.
Failed calls are the failure log.

**Logs (Hopsworks feature groups).** `forecast_ledger`, `agent_call_log`, `drift_log`, `agent_runs`. Rows are queued
hourly and materialized by staggered Hopsworks schedules: the logs every 12 h, the raw and feature data once a day
before training. Each run is a billed Spark job, and the free tier's $10/month budget does not cover hourly
materialization. Feature-group statistics are off for the same reason. Each run also saves a small JSON snapshot
(its run record and forecasts) to the project's `Resources/agentweather` folder, which needs no Spark job, so the
next run's agents and the dashboard always see the newest run.

## Dashboard

Live at **<https://agentweatherbyfiza.streamlit.app/>**. [app/streamlit_app.py](app/streamlit_app.py), laid out
like a weather report:

* **Weather report**: current conditions, active alerts with audience-specific messages, the daily news report and
  24-hour forecast charts for every metric (AQI colored by EPA band, wind direction as compass points).
* **Agent activity**: alert history, LLM calls (latency, fallbacks, failures), drift events, and forecast skill
  (live RMSE from the ledger).
* **Models & explanations**: champion per target versus naive, SHAP feature importance, SHAP vs LIME for one
  forecast, and the upper-quantile humidity model's alert scores.
* **System health** (in Agent activity): the checks of the latest run, and the seasonal model-drift factors.
* **Data exploration**: EDA charts over the feature store.

Run locally with `pip install -r app/requirements.txt && streamlit run app/streamlit_app.py`.

**Deploy on Streamlit Community Cloud:** *New app* → repository `Fiza-Khann/AgentWeather`, branch `main`,
main file `app/streamlit_app.py`. Under *Advanced settings → Secrets* add:

```toml
HOPSWORKS_API_KEY = "..."
HOPSWORKS_PROJECT = "<your project name>"
```
