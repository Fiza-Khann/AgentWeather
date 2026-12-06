# AgentWeather

Agentic multi-metric weather & AQI forecasting: 10Pearls SHINE Internship, Cohort 10 (Data Science track).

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
- [ ] **M2 · EDA notebook** for every metric
- [ ] **M2 · Statistical (SARIMAX/Prophet) and deep-learning (LSTM) models**
- [ ] **M2 · Explainability** with SHAP
- [ ] **M3 · LangGraph agents**: Forecast, Alert, Weather Report, Drift (Groq LLM + rule-based fallbacks)
- [ ] **M3 · Logs in the feature store**: forecast ledger, agent call/failure log, drift log
- [ ] **M4 · Streamlit dashboard** (Streamlit Community Cloud)
- [ ] **M5 · Final report**

## Project layout

```
agentweather/        library code
  config.py          city, metrics, feature-store names (env-overridable)
  sources.py         Open-Meteo weather + air-quality clients and source fusion
  features.py        imputation, time/derived features, 24h targets
  store.py           Hopsworks feature store, local Parquet fallback
  modeling.py        model zoo, time split, metrics
  registry.py        Hopsworks model registry, local fallback
pipelines/
  feature_pipeline.py  hourly job
  backfill.py          historical backfill
  training_pipeline.py daily / on-drift job
tests/               pytest unit tests (no network needed)
.github/workflows/   CI, hourly features, daily training
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env        # add HOPSWORKS_API_KEY, or leave empty to use a local Parquet store

python -m pipelines.backfill --start 2023-01-01   # ~34k hourly rows
python -m pipelines.feature_pipeline              # newest hours
python -m pipelines.training_pipeline             # train, evaluate, register
pytest -q
```

**Windows note.** `hopsworks` depends on `pyjks` → `twofish`, which needs a C compiler on Windows. Install
everything except `twofish` instead (Hopsworks does not use it):

```powershell
pip install --dry-run --report rep.json "hopsworks[python]>=4.1,<5"
python -c "import json;r=json.load(open('rep.json',encoding='utf-8'));open('pkgs.txt','w').write('\n'.join(i['metadata']['name']+'=='+i['metadata']['version'] for i in r['install'] if i['metadata']['name'].lower()!='twofish'))"
pip install --no-deps -r pkgs.txt
```

## GitHub Actions setup

| Kind | Name | Value |
|---|---|---|
| Secret | `HOPSWORKS_API_KEY` | API key from app.hopsworks.ai |
| Variable | `HOPSWORKS_PROJECT` | your Hopsworks project name |
| Variable (optional) | `CITY_NAME`, `CITY_LAT`, `CITY_LON` | change the city |

Run the backfill once (locally, with the key in `.env`) before the scheduled jobs start.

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

**Evaluation.** Chronological train/val/test (70/15/15) with a 24 h purge between parts. RMSE, MAE and R² against
a naive persistence baseline (value 24 h before the target time).

**Promotion.** The best validation model is refit on train+val and scored on test. It replaces the registry champion
only if it beats it on test rows the champion never saw.

## First results (Karachi, 2023-01 → 2026-12, test = last ~7 months)

| Metric | Best model | Test RMSE | Naive RMSE |
|---|---|---|---|
| AQI | HistGBM | 9.66 | 12.40 |
| Temperature (°C) | Ridge | 0.85 | 0.89 |
| Precipitation (mm) | Ridge | 0.068 | 0.066 |
| Humidity (%) | Random Forest | 8.42 | 9.80 |
| UV index | Random Forest | 0.43 | 0.52 |
| Wind speed (km/h) | Ridge | 2.78 | 3.02 |
| Rain probability (√Brier) | Logistic | 0.145 | 0.195 |

Precipitation amount does not beat persistence yet: rain is rare in Karachi. This is planned work for M2.
