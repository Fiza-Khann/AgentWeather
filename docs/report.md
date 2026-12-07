# AgentWeather: final report

10Pearls SHINE Internship, Cohort 10, Data Science track. City: Karachi (24.86 N, 67.00 E). Report date: 7 Dec 2026.

AgentWeather forecasts six metrics 24 hours ahead: AQI, temperature, precipitation (amount and rain probability),
humidity, UV index, and wind speed and direction. An hourly job ingests data into the Hopsworks feature store
and runs a LangGraph agent layer that forecasts, issues alerts, writes a daily weather report and watches for drift.
A daily job, which drift can also trigger, retrains the models and promotes a new one only if it beats the current
model. A Streamlit dashboard presents all of it as a weather report.

Code: <https://github.com/Fiza-Khann/AgentWeather>. Detailed agent metrics: [agent_evaluation.md](agent_evaluation.md).

## 1. Data sources

| Source | Variables | Access |
|---|---|---|
| Open-Meteo weather (forecast API with `past_days` for live data, historical-forecast API for the backfill) | temperature, humidity, dew point, precipitation, cloud cover, pressure, wind speed, direction and gusts, UV index | free, no key |
| Open-Meteo air quality (Copernicus CAMS) | US AQI, PM2.5, PM10, NO₂, O₃, CO, SO₂, UV index | free, no key |

The backfill uses the *historical-forecast* archive rather than reanalysis, so training data comes from the same
kind of model output the live job reads. The feature store holds **34,454 hourly rows (2 Jan 2023 → 7 Dec 2026)**
with 172 columns.

**Fusion.** The two sources are outer-joined on the UTC hour. UV comes from both: the weather model has priority
and CAMS fills its gaps, and `uv_source` records which one was used. Hours after the current hour (model forecasts)
are dropped, so only observed or analysed hours are stored.

## 2. Imputation

Order of steps:
1. Re-index to a complete hourly grid.
2. Precipitation gaps → 0 mm. A missing hour of a mostly-zero variable is most likely dry.
3. Wind direction → forward/back fill. Interpolating an angle across 0°/360° gives nonsense.
4. Every other variable → linear interpolation for gaps of up to 6 h. Longer gaps take the same hour of the
   previous day, which keeps the daily cycle. Anything still missing is forward/back filled.

Every filled value is flagged (`imputed_<column>` and `n_imputed`), so models and analysts can tell it apart.
In practice Open-Meteo returned complete series: **0% of the stored values were imputed**, and UV always came from
the weather model. The imputation path is covered by unit tests and exists for live outages.

## 3. Features and targets

Calendar features:
* hour, weekday and month, plus sin/cos encodings
* a weekend flag

Derived values:
* wind u/v components
* lags (1, 3, 6, 24 h)
* differences (1, 3, 24 h)
* rolling means (3, 6, 24 h)
* 24 h rolling standard deviation and sum

Targets are each metric shifted 24 h ahead on a strict hourly grid. Wind direction is predicted through its u/v
components. Rain probability is a classifier for precipitation above 0.1 mm/h. The EDA notebook
([notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)) motivated most of these choices: strong daily cycles in
temperature, humidity and UV; a winter AQI peak driven by PM2.5; and 24 h persistence correlations of about 0.97
for temperature and UV, which makes the naive baseline hard to beat for those.

## 4. Models

Every model has the same `fit / predict` interface, and the forecast for t+24 h uses rows up to t only.

| Family | Model |
|---|---|
| Baseline | persistence: the value 24 h earlier |
| Statistical | regression on Fourier daily/yearly terms with ARMA(2,1) errors (SARIMAX); 24-step forecasts from every origin computed in one pass from the Kalman states |
| Classical ML | Ridge / Logistic, Random Forest, HistGradientBoosting (Poisson loss for rain amount) |
| Deep learning | one LSTM over the previous 48 h, predicting all regression targets jointly |

**Evaluation.**
* Chronological train / validation / test split (70/15/15), with a 24 h purge between parts so no target leaks
  into the next part.
* Metrics: RMSE, MAE and R².
* The best validation model is refit on train+val and scored on test (5 May → 6 Dec 2026).

**Promotion.** A model replaces the champion in the Hopsworks model registry only if it has lower RMSE on test rows
the champion never saw.

Current champions (test period, 5,164 hours):

| Target | Champion | RMSE | MAE | R² | Naive RMSE | vs naive |
|---|---|---|---|---|---|---|
| AQI | HistGBM | 9.60 | 6.63 | 0.71 | 12.64 | −24% |
| Temperature (°C) | HistGBM | 0.83 | 0.57 | 0.92 | 0.88 | −6% |
| Precipitation (mm/h) | LSTM | 0.061 | 0.029 | −0.36 | 0.066 | −7% |
| Humidity (%) | Random Forest | 8.22 | 5.25 | 0.79 | 9.46 | −13% |
| UV index | Random Forest | 0.42 | 0.16 | 0.97 | 0.52 | −18% |
| Wind speed (km/h) | Ridge | 2.78 | 2.17 | 0.60 | 3.02 | −8% |
| Rain probability (√Brier) | Logistic | 0.145 | – | – | 0.195 | −26% |
| Wind direction (circular MAE) | Ridge u/v | 16.5° | | | 18.3° | −10% |

Comparison of all families on test: README, *Results*.

Findings:
* Tree ensembles and Ridge beat persistence on every metric.
* SARIMAX beats persistence only on AQI: Fourier seasonality plus short memory cannot use the cross-variable
  signals.
* The LSTM is competitive but rarely the best.
* Precipitation has negative R² despite beating persistence. Rain is rare in Karachi outside the monsoon, so
  every model predicts close to zero and misses the timing of showers.

**Explainability.** SHAP values (TreeExplainer for trees, exact linear SHAP for Ridge/Logistic) are stored with
every registered model and shown on the dashboard:
* AQI is driven by PM2.5 and its rolling means.
* Temperature, UV and humidity are driven by their current value and 24 h lag.
* Wind and rain are driven by pressure tendency.

## 5. Pipelines and infrastructure

| Job | Schedule | What it does |
|---|---|---|
| `hourly.yml` | `5 * * * *` | ingest the last 9 days, fuse, impute, build features, queue the inserts into Hopsworks; then run the agent graph |
| `training_pipeline.yml` | 02:30 UTC daily + `repository_dispatch: drift-detected` | train all families, SHAP, promotion, drift reference |
| `ci.yml` | every push | ruff + 33 pytest tests (no network) |

Hopsworks feature groups:
* `weather_aq_raw`, `weather_aq_features` (data)
* `forecast_ledger`, `agent_call_log`, `drift_log`, `agent_runs` (agent logs)

The hourly job only queues rows. Materialization runs on staggered Hopsworks schedules, because the free tier
allows 6 CPUs and two materialization jobs at once exceed it (see §8).

## 6. Agent layer

One LangGraph `StateGraph` and one shared `AgentState`:
`forecast → alert → weather_report (daily) → drift → log`. The previous run's state is read back from
`agent_runs`, so an alert that is still active is not announced again.

| Agent | Role | LLM use | Fallback |
|---|---|---|---|
| Forecast | champion models → next 24 h for all metrics; writes the forecast ledger | none | a metric with a broken model is skipped and logged; the others continue |
| Alert | hazard rules on the forecast; messages for the public, sensitive groups and outdoor workers | Groq, JSON schema-validated | rule-based templates |
| Weather Report | daily news-style report at the first run after 06:00 local | Groq | template report |
| Drift | data drift (PSI) and model drift (ledger RMSE / test RMSE); on drift: `repository_dispatch` retrain + GitHub issue (24 h cooldown) | none | – |

Hazard thresholds use published scales:
* AQI: US EPA AQI bands
* UV: WHO UV index
* Heat: PMD heatwave (≥ 40 °C) and NWS heat index
* Wind: Beaufort (≥ 39 km/h)
* Rain: AMS heavy rain (≥ 7.6 mm/h)
* Humidity ≥ 90% or ≤ 20%, cold ≤ 5 °C

**LLM.** Groq `openai/gpt-oss-120b`, falling back to `openai/gpt-oss-20b`, in JSON mode with low reasoning effort.
Responses are validated against a schema. Every attempt, failed ones included, is logged with model, latency,
prompt, response and error. The failed calls are the failure log.

## 7. Agent performance

The agents went live on 6 Dec 2026, so the live logs are still small. Alert quality and drift detection were
therefore also measured by **backtest over the 214-day test period**, using the same code the agents run
(`python -m pipelines.evaluate_agents`).

### 7.1 Alert quality

Backtest setup: each day at 06:00 local the champions forecast the next 24 h. The Alert Agent's rules run on the
forecast and on the observed values for the same 24 h. A *hit* is a day both flag for that metric.

| Hazard | Observed hazard days | Alerts | Precision | Recall | F1 | Same level |
|---|---|---|---|---|---|---|
| AQI (≥ 101) | 48 | 69 | 0.65 | 0.94 | 0.77 | 0.91 |
| Heat index (≥ 32 °C feels-like) | 188 | 187 | 0.99 | 0.98 | 0.99 | 0.89 |
| UV (≥ 6) | 155 | 155 | 0.91 | 0.91 | 0.91 | 1.00 |
| Humidity (≥ 90%) | 98 | 16 | 1.00 | 0.16 | 0.28 | 1.00 |
| Heat ≥ 40 °C, wind ≥ 39 km/h, rain ≥ 7.6 mm/h | 0 | 0 | – | – | – | – |

* **Heat index and UV** alerts are reliable. When the forecast and the observation both raise an alert, they
  agree on its severity level 89–100% of the time.
* **AQI** alerts catch 94% of bad-air days. One in three AQI alerts is a false alarm, most of them at the
  "unhealthy for sensitive groups" boundary (AQI ≈ 100). For a health warning, high recall at the cost of
  precision is the right trade-off.
* **Humidity ≥ 90%** is missed on most days. Regression models predict the conditional mean, so short humid peaks
  are smoothed away. This is the lowest-severity hazard. A fix would be to alert on a lower forecast threshold
  calibrated for recall, or to use quantile models.
* There were no heatwave, gale or heavy-rain hours in the test period, so those rules are untested on real events.
  Their logic is covered by unit tests.

### 7.2 Drift detection

**Data drift.** Data drift compares the PSI of the last 7 days with the training data of the same calendar month.
The first version used the textbook thresholds (warn 0.25, retrain 0.5). The backtest showed those would have
requested a retrain in **96% of normal weeks for AQI and 99% for wind speed**. Two causes:
1. Weather is strongly autocorrelated. A normal week covers only part of its month's distribution, so its PSI is
   large even without drift.
2. Wind speed has a real source change. Median wind in Open-Meteo's archive drops by about 40% from 2024 to 2025
   in the same months, which looks like an upstream model change, so recent weeks really do differ from the
   2023–24 data.

Fix: per-metric thresholds calibrated on the training data. Warn is set at the 95th percentile and retrain at the
99th percentile of the PSI of every training 7-day window, never below 0.25 and 0.5. The thresholds are stored
with the drift reference in the model registry.

Results on the held-out period:

| Metric | Retrain at | False alarms (no drift) | Detected, +0.5 SD shift | Detected, +1 SD shift |
|---|---|---|---|---|
| AQI | 6.87 | 0% | 2% | 18% |
| Temperature | 2.69 | 0% | 32% | 81% |
| Humidity | 3.10 | 0% | 1% | 54% |
| UV index | 0.50 | 0% | 100% | 100% |
| Wind speed | 4.05 | 5% | 1% | 1% |
| Precipitation (×1.5 / ×2) | 0.75 | 3% | 3% | 17% |

Notes:
* False alarms dropped to at most 5%.
* The trade-off is sensitivity. Shifts are caught reliably for temperature, UV and, at 1 SD, humidity, but poorly
  for AQI, wind and precipitation.
* The wind row is distorted by the regime change: the test period is already below the reference, so an upward
  shift moves it back toward the reference.

**Model drift.** Model drift fires when the 7-day ledger RMSE is at least 1.5× the test RMSE, with at least 48
forecasts.

| | AQI | Temp. | Precip. | Humidity | UV | Wind |
|---|---|---|---|---|---|---|
| Flagged, no drift | 10% | 7% | 13% | 17% | 18% | 0% |
| Flagged, observations biased by 1.5× RMSE | 70% | 66% | 46% | 87% | 84% | 68% |

Model drift catches the shifts data drift misses, for example a sensor offset or a regime the model has not seen.
It also fires during ordinary bad weeks. Its cost is low: a retrain promotes a new model only if it is better, and
the 24 h cooldown limits issues to one a day. Two ways to reduce the noise would be per-metric calibration, as done
for PSI, or requiring two consecutive flagged days.

**Live.** The drift reference with calibrated thresholds went live on 7 Dec 2026, so data-drift checks only start
now. Model-drift checks report `insufficient_data` until 48 forecasts have matured per metric. No drift events or
retrain triggers so far.

### 7.3 LLM reliability

Live (6–7 Dec 2026):

| Agent | LLM attempts | Failures | Answered by the fallback model | Template fallbacks | Latency (p50) |
|---|---|---|---|---|---|
| Weather report | 1 | 0 | 0 | 0 | 2.7 s |

The one alert raised so far (AQI, unhealthy for sensitive groups, 6 Dec) was LLM-written, and its call predates
the current call log. No failed calls so far. Each fallback step is covered by a unit test:
* no API key
* the primary model failing, so the fallback model answers
* the LLM being unavailable, so the agents use their rule-based templates

### 7.4 Live forecast skill

The first matured forecasts come from a single run (6 Dec, 21 target hours). Temperature was 2.5 °C too warm and
humidity 13 points too high: the day turned out cooler and drier than the 24 h-ahead models forecast. One forecast
is not enough to judge skill. The dashboard's *forecast skill* panel and the model-drift check track this as the
ledger grows.

## 8. Issues and fixes

| Issue | Cause | Fix |
|---|---|---|
| Hopsworks client failed to install on Windows (`twofish` C build) | pyjks dependency of hopsworks 4.x | moved to hopsworks 5.2 (matching the 5.2.5 backend), which has no pyjks |
| Certificate download failed on Windows | client defaulted to `/tmp` | pass `cert_folder` in the system temp directory |
| New feature groups failed with "delta library is not installed" | hopsworks 5.2 defaults to DELTA | create feature groups with `time_travel_format="HUDI"` |
| SARIMAX test RMSE ≈ 10⁸ | Hopsworks returns `datetime64[us]`; the code assumed ns when converting to hours | unit-safe time conversion, timestamps normalised to ns on load; regression test added |
| Hourly job took 16 min and materialization jobs failed ("exceeded quota … cpu=6") | every insert started a Spark job; several ran at once on the 6-CPU free tier | inserts only queue rows; materialization runs on staggered Hopsworks schedules (one every 6 min); inserts retry |
| `drift_log` writes failed with Kafka "Broker transport failure" | feature group left in a broken state after a failed first write | deleted and recreated the feature group |
| Streamlit install broke hopsworks (protobuf 7) | dependency conflict with hopsworks 4.8 | the hopsworks 5.2 upgrade above (protobuf 6) |
| Dashboard showed yesterday's alert as current | agent-run rows become readable only after the hourly materialization | dashboard states when the agents last ran and warns when that is more than 2 h ago |
| Data-drift check would have retrained almost daily | textbook PSI thresholds on autocorrelated weather + wind source change | per-metric calibrated thresholds (§7.2) |
| Scheduled GitHub runs fire irregularly (gaps of several hours) | GitHub cron is best effort and is delayed under load | the hourly job ingests the last 9 days on every run, so missed hours are back-filled; the agents use whatever data is newest |
| Node 20 deprecation warnings in Actions | old action versions | upgraded to `actions/checkout@v7`, `setup-python@v7` |

## 9. Limitations and next steps

* **Live history is short.** Alert and drift quality are measured by backtest. The ledger, call log and drift log
  will give live numbers as they grow, and `pipelines.evaluate_agents` regenerates the report.
* **Humidity peaks and rain timing** are poorly forecast by mean regressors. Quantile or probabilistic models would
  improve both alerting and rain forecasts.
* **Drift sensitivity:** PSI on one week cannot reliably detect a 1 SD shift in slowly varying metrics such as AQI.
  A longer window, or a change-point test on the forecast residuals, would detect earlier. Model drift needs
  calibration to reduce noise.
* **Upstream changes:** the 2024 → 2025 wind change shows that the provider's model updates are a drift source of
  their own. Training only on data after the change, or adding a regime indicator, would remove the bias.
* **Scheduling:** GitHub cron is best effort. For strict hourly runs, trigger the workflow from Hopsworks jobs or an
  external scheduler.
