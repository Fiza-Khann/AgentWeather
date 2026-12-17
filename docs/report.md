# AgentWeather: final report

10Pearls SHINE Internship, Cohort 10, Data Science track. City: Karachi (24.86 N, 67.00 E). Report date: 14 Dec 2026.

AgentWeather forecasts six metrics 24 hours ahead: AQI, temperature, precipitation (amount and rain probability),
humidity, UV index, and wind speed and direction. An hourly job ingests data into the Hopsworks feature store
and runs a LangGraph agent layer that forecasts, issues alerts, writes a daily weather report and watches for drift.
A daily job, which drift can also trigger, retrains the models and promotes a new one only if it beats the current
model. A Streamlit dashboard presents all of it as a weather report.

Dashboard: <https://agentweatherbyfiza.streamlit.app/>. Code: <https://github.com/Fiza-Khann/AgentWeather>.
Detailed agent metrics: [agent_evaluation.md](agent_evaluation.md).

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
* The best validation model is refit on train+val and scored on test (10 May → 12 Dec 2026).

**Promotion.** A model replaces the champion in the Hopsworks model registry only if it has lower RMSE on test rows
the champion never saw.

Current champions (test period, 5,187 hours), from the retraining on 14 Dec 2026 in the new Hopsworks project
(§8). The first project's champions, trained on data to 6 Dec, scored within 4% of these on every target except wind direction (16.5°, on a test period 5 days earlier); the
evaluation in §7 used those first models.

| Target | Champion | RMSE | MAE | R² | Naive RMSE | vs naive |
|---|---|---|---|---|---|---|
| AQI | HistGBM | 9.92 | 6.82 | 0.69 | 13.05 | −24% |
| Temperature (°C) | Random Forest | 0.86 | 0.58 | 0.92 | 0.91 | −5% |
| Precipitation (mm/h) | LSTM | 0.063 | 0.033 | −0.43 | 0.066 | −5% |
| Humidity (%) | Random Forest | 8.41 | 5.44 | 0.78 | 9.63 | −13% |
| UV index | Random Forest | 0.43 | 0.16 | 0.97 | 0.52 | −17% |
| Wind speed (km/h) | Ridge | 2.79 | 2.18 | 0.62 | 3.03 | −8% |
| Rain probability (√Brier) | Logistic | 0.146 | – | – | 0.196 | −26% |
| Wind direction (circular MAE) | LSTM u/v | 18.4° | | | 19.5° | −6% |

Comparison of all families on test: README, *Results*.

Findings:
* Tree ensembles and Ridge beat persistence on every metric.
* SARIMAX beats persistence only on AQI: Fourier seasonality plus short memory cannot use the cross-variable
  signals.
* The LSTM is competitive and wins three targets (precipitation, wind u and v), each by a small margin.
* Precipitation has negative R² despite beating persistence. Rain is rare in Karachi outside the monsoon, so
  every model predicts close to zero and misses the timing of showers.

**Explainability.** SHAP values (TreeExplainer for trees, exact linear SHAP for Ridge/Logistic) are stored with
every registered model and shown on the dashboard:
* AQI is driven by PM2.5 and its rolling means.
* Temperature, UV and humidity are driven by their current value and 24 h lag.
* Wind and rain are driven by pressure tendency.

**LIME, and how far a single explanation can be trusted.** Each training run explains the deployed model's newest
test-hour forecast (12 Dec 2026, 23:00 UTC) twice: with SHAP and with LIME, a linear surrogate fitted to the model
around that hour. The dashboard shows both side by side, and the overlap of their top-8 features.
* LIME's default settings did not work here: the surrogate's R² was 0.01–0.2 for the tree models. It samples every
  feature independently over the whole training range, and the 180 features are strongly correlated (lags and
  rolling means of the same variable), so most samples are unrealistic weather.
* Sampling around the forecast hour instead (continuous features, `sample_around_instance`) raised the R² to
  0.53–0.83 for the deployed tabular models (first project: 0.43–0.95 on 10 Dec 12:00 UTC).

| Target (model explained) | LIME R² | SHAP/LIME top-8 overlap | Same top feature |
|---|---|---|---|
| Temperature (Random Forest) | 0.83 | 1.00 | yes |
| Humidity (Random Forest) | 0.77 | 0.46 | yes |
| Humidity upper quantile (HistGBM, q = 0.85) | 0.76 | 0.33 | yes |
| UV index (Random Forest) | 0.69 | 0.60 | yes |
| AQI (HistGBM) | 0.53 | 0.33 | no |
| Wind speed (Ridge); wind u, v (Ridge, behind the LSTM champions) | 0.58–0.79 | 1.00 | 2 of 3 |
| Rain (Logistic) | 0.03 | 0.60 | yes |

* For the linear models the two methods select the same features, as expected.
* For the tree models they share a third to all of their top features. Both point to the current value, its
  24 h lag and the season, but rank them differently. SHAP (exact for these models) is the reference; LIME is
  a cross-check that is only meaningful where its R² is high.
* Precipitation's champion is the LSTM, which takes sequences rather than feature rows; it is explained through
  the best tabular model, whose LIME fit is poor (R² 0.04).

**Upper-quantile humidity model.** The mean models smooth short humid spells away, so the "very humid" alert
(≥ 90%) caught only 14% of humid days (§7.1). A second humidity model, gradient boosting with pinball (quantile)
loss, forecasts a high percentile of humidity 24 h ahead, and the Alert Agent tests the threshold against it. The
quantile is chosen by alert F1 on the **validation** period (0.75: 0.60, 0.80: 0.65, **0.85: 0.66**, 0.90: 0.66),
then scored once on test: alert F1 0.59 against 0.23 for the mean model (precision 0.63, recall 0.57), and 78% of
observed hours fall at or below the q85 forecast (pinball loss 1.55). The first project chose q = 0.90 (test alert
F1 0.64 against 0.26, coverage 84%); §7.1 reports that version. The
forecast is never allowed below the mean forecast. A new quantile model replaces the current one only if its test
alert F1 is at least as high.

## 5. Pipelines and infrastructure

| Job | Schedule | What it does |
|---|---|---|
| `hourly.yml` | :05 every hour, started by cron-job.org through the `workflow_dispatch` API (see §8) | ingest the last 9 days, fuse, impute, build features, queue the inserts into Hopsworks; then run the agent graph |
| `training_pipeline.yml` | 02:30 UTC daily + `repository_dispatch: drift-detected` | train all families, SHAP, promotion, drift reference |
| `ci.yml` | every push | ruff + 46 pytest tests (no network) |

Hopsworks feature groups:
* `weather_aq_raw`, `weather_aq_features` (data)
* `forecast_ledger`, `agent_call_log`, `drift_log`, `agent_runs` (agent logs)

The hourly job only queues rows. Materialization runs on staggered Hopsworks schedules, because the free tier
allows 6 CPUs and two materialization jobs at once exceed it (see §8). Since 14 Dec the project runs in a new Hopsworks account (§8), and the logs are materialized every
12 h and the raw and feature data once a day at 01:49/01:55 UTC, before training (10 Spark jobs a day instead of
about 104; every 6 h cost about $0.55 a day, more than the free budget), and feature-group statistics are off.
The newest run's record and forecasts are also saved hourly as a
JSON snapshot in the project's file storage (no Spark job), from which the next run loads its state and the
dashboard shows the latest forecast.

## 6. Agent layer

One LangGraph `StateGraph` and one shared `AgentState`:
`health → forecast → alert → weather_report (daily) → drift → log`. The previous run's state is read back from
`agent_runs`, so an alert that is still active is not announced again.

| Node | Role | LLM use | Fallback |
|---|---|---|---|
| Health | checks secrets, data freshness, the age of the saved run state and the Hopsworks materialization jobs; if any fails: run marked "degraded", a GitHub alert (label `health`, at most one a day; a comment on the open issue if there is one) | none | never stops the run |
| Forecast | champion models → next 24 h for all metrics, plus the upper-quantile humidity forecast; writes the forecast ledger | none | a metric with a broken model is skipped and logged; the others continue |
| Alert | hazard rules on the forecast (the humid rule on the upper-quantile forecast, worded "may reach"); messages for the public, sensitive groups and outdoor workers | Groq, JSON schema-validated | rule-based templates |
| Weather Report | daily news-style report at the first run after 06:00 local | Groq | template report |
| Drift | data drift (PSI) and model drift (ledger RMSE / seasonal baseline, §7.2); on drift: `repository_dispatch` retrain + GitHub alert (24 h cooldown; a comment on the open `drift` issue if there is one) | none | – |

Every check in the health node comes from a failure this project actually had (§8): each was visible only in the
logs, days after it started. The first run with the health node (12 Dec 13:06 UTC) passed all checks. Over the next 36 hours it flagged 18 runs,
each for a failed Hopsworks materialization job, and raised one GitHub issue (#9) with the next day's failure as a
comment; from 14 Dec it reported the frozen compute quota (§8) within the hour.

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
therefore also measured by **backtest over the 215-day test period** (8 May – 10 Dec 2026), using the same code the agents run
(`python -m pipelines.evaluate_agents`). All results in this section come from the first Hopsworks project and its
models (5–14 Dec); the project moved to a new account on 14 Dec (§8), where the logs start again.

### 7.1 Alert quality

Backtest setup: each day at 06:00 local the champions forecast the next 24 h. The Alert Agent's rules run on the
forecast and on the observed values for the same 24 h. A *hit* is a day both flag for that metric.

| Hazard | Observed hazard days | Alerts | Precision | Recall | F1 | Same level |
|---|---|---|---|---|---|---|
| AQI (≥ 101) | 48 | 71 | 0.62 | 0.92 | 0.74 | 0.91 |
| Heat index (≥ 32 °C feels-like) | 185 | 186 | 0.98 | 0.99 | 0.99 | 0.90 |
| UV (≥ 6) | 152 | 152 | 0.91 | 0.91 | 0.91 | 1.00 |
| Humidity (≥ 90%), mean forecast (before) | 99 | 15 | 0.93 | 0.14 | 0.25 | 0.93 |
| **Humidity (≥ 90%), upper-quantile forecast (now)** | 99 | 111 | 0.60 | **0.68** | **0.64** | 0.99 |
| Heat ≥ 40 °C, wind ≥ 39 km/h, rain ≥ 7.6 mm/h | 0 | 0 | – | – | – | – |

* **Heat index and UV** alerts are reliable. When the forecast and the observation both raise an alert, they
  agree on its severity level 90–100% of the time.
* **AQI** alerts catch 92% of bad-air days. Almost two in five AQI alerts are false alarms, most of them at the
  "unhealthy for sensitive groups" boundary (AQI ≈ 100). For a health warning, high recall at the cost of
  precision is the right trade-off.
* **Humidity ≥ 90%** was missed on most days by the mean forecast (recall 14%): regression models predict the
  conditional mean, so short humid peaks are smoothed away. Testing the threshold against the upper-quantile
  forecast (§4) catches **68%** of humid days and raises F1 from 0.25 to 0.64. The price is more false alarms
  (precision 0.93 → 0.60), acceptable for this lowest-severity hazard; the alert says humidity *may* reach the level.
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
| AQI | 6.86 | 0% | 2% | 16% |
| Temperature | 2.69 | 0% | 32% | 82% |
| Humidity | 3.10 | 0% | 1% | 55% |
| UV index | 0.50 | 0% | 100% | 100% |
| Wind speed | 4.04 | 4% | 0% | 0% |
| Precipitation (×1.5 / ×2) | 0.75 | 2% | 2% | 16% |

Notes:
* False alarms dropped to at most 4%.
* The trade-off is sensitivity. Shifts are caught reliably for temperature, UV and, at 1 SD, humidity, but poorly
  for AQI, wind and precipitation.
* The wind row is distorted by the regime change: the test period is already below the reference, so an upward
  shift moves it back toward the reference.

**Model drift.** Model drift fires when the 7-day ledger RMSE is at least 1.5× a baseline, with at least 48
forecasts. The first version used the champion's test RMSE as the baseline. But 24 h-ahead error depends strongly
on the season: naive (persistence) temperature RMSE in Karachi is 0.6 °C in August and 1.6 °C in February. The
test period (May–Dec) is mostly summer, so every winter week looked like drift (see *Live* below).

Fix: a **seasonal baseline**, the test RMSE × the month's seasonal factor. The factor is the naive RMSE of that
month over all years divided by the naive RMSE of the test period's month mix. It uses no fitted model, so it is
not biased by training fit, and it is never below 1, so easy months are not checked more strictly than before.
Temperature factors run from 1.0 (Jun–Sep) to 1.62 (Mar), with 1.20 in December; humidity reaches 1.88 (Feb);
UV stays at 1.0 in winter.

| Flagged | AQI | Temp. | Precip. | Humidity | UV | Wind |
|---|---|---|---|---|---|---|
| No drift, whole test period: plain → **seasonal** | 8% → **4%** | 9% → **3%** | 13% → **11%** | 18% → **3%** | 18% → **7%** | 0% → 0% |
| No drift, winter weeks of the test period (34 windows, Nov–Dec): plain → **seasonal** | 24% → **0%** | 35% → **12%** | 21% → 21% | 65% → **0%** | 0% → 0% | 0% → 0% |
| Observations biased by 1.5× RMSE: plain → seasonal | 70% → 51% | 66% → 63% | 46% → 32% | 87% → 72% | 83% → 60% | 68% → 63% |

Model drift now raises far fewer false alarms, above all in winter. The cost is lower sensitivity in hard months:
the same absolute error is less alarming in February than in August, which is the intended behaviour. Model drift
still catches shifts data drift misses, for example a sensor offset or a regime the model has not seen. A retrain
promotes a new model only if it is better, the 24 h cooldown limits alerts to one a day, and while a `drift` issue is
open new events are added to it as comments.

**Live (8–12 Dec 2026, 7 checks).** All 7 checks requested a retrain. Each request reached GitHub (HTTP 204),
started the training workflow and opened a GitHub issue:
* **Temperature model drift** fired on 6 of the 7 checks, with a score of 1.74–1.96 against the 1.5 threshold. This is
  a real effect, not noise: over the last 7 days the live RMSE is 1.59 °C, about twice the 0.81 °C test RMSE (§7.4).
  December's day-to-day swings are larger than in the summer-heavy test period.
* **Humidity model drift** fired twice on 9 Dec (scores 1.51–1.52, just over the threshold).
* **Humidity data drift** crossed its retrain threshold on 11 and 12 Dec (PSI 4.84 and 5.41 against 3.10): recent
  humidity is far outside the December reference distribution.
* **Temperature data drift** stayed at warning level (PSI 1.88–2.50 against 2.69).

The 24 h retrain cooldown did not work live, because of the stuck `agent_runs` job described in §8, so retrains were
requested on almost every check. Retraining worked as designed: new temperature models were promoted on 9 Dec (by a
drift-triggered run) and 10 Dec (by the daily run). Temperature drift kept firing after both, so the cause is the
season, not a stale model: the test RMSE behind the threshold comes from a mostly summer period. This led to the
seasonal baseline above (live from 12 Dec). With December's factor of 1.20 the six temperature scores become
1.44–1.63: four of six would still have fired, because this December's error (1.59 °C) is high even for the season.
Both humidity model-drift flags (1.51–1.52) would not have fired (factor 1.44).

**Live (12 Dec 13:00 – 14 Dec 01:00, 36 hourly checks, seasonal baseline and working cooldown).**
* **Temperature model drift** stayed at retrain level on every check (1.56–1.66 against 1.5, after the seasonal
  factor): this December really is harder to forecast than the season's history. The cooldown limited it to
  **one** retrain (13 Dec 12:06 UTC, GitHub issue #10); the other 35 checks were logged as `retrain_cooldown`.
  The score fell from 1.66 to 1.56 over the period as warmer, steadier days entered the 7-day window.
* **Humidity data drift** reached retrain level on 20 checks and warning level on 16, covered by the same
  cooldown. **Temperature data drift** was at warning level on 10 checks.
* AQI, precipitation, UV and wind stayed below every threshold.
* Result: one retrain and one issue in 36 hours, against seven retrains and seven issues in the four days before.

### 7.3 LLM reliability

Live (6–14 Dec 2026):

| Agent | LLM attempts | OK | Failures | Answered by the fallback model | Template fallbacks | Latency (p50) |
|---|---|---|---|---|---|---|
| Alert | 5 | 2 | 3 | 0 | 3 | 0.8 s |
| Weather report | 12 | 4 | 8 | 0 | 8 | 1.0 s |

Since the key was added (12 Dec), every call has succeeded on the primary model (5 of 5, including the daily report
on 13 Dec); all 11 failures are from 8–12 Dec. No new hazard was forecast after 12 Dec, so no new alert was written.

Before 12 Dec, the only successful call was from the first run on 6 Dec, which ran locally with the key in `.env`. **All 11 calls from
GitHub Actions (8–12 Dec) failed with `GROQ_API_KEY not set`**, because the secret had never been added to the
repository (§8). The fallback chain worked as designed: no run crashed, and every alert and report was published
from the rule-based templates, with each failure in the failure log and on the dashboard. The failure log is how the
problem was found. The secret was added on 12 Dec 2026, and the next run's calls both
succeeded on the primary model (alert 0.73 s, weather report 0.95 s).

Each fallback step is also covered by a unit test:
* no API key
* the primary model failing, so the fallback model answers
* the LLM being unavailable, so the agents use their rule-based templates

### 7.4 Live forecast skill

Matured 24 h-ahead forecasts from the ledger over the 7 days to 14 Dec 2026 (168 target hours per metric), scored
against observations. (12 Dec version, 138 hours to 12 Dec: temperature RMSE 1.59, humidity bias −7.5.)

| Metric | Live RMSE | Live MAE | Bias (forecast − observed) | Test RMSE (champion) |
|---|---|---|---|---|
| AQI | 12.69 | 10.28 | +2.64 | 9.58 |
| Temperature (°C) | 1.43 | 1.12 | +0.21 | 0.83 |
| Humidity (%) | 10.96 | 9.50 | −2.10 | 8.53 |
| UV index | 0.22 | 0.06 | +0.05 | 0.43 |
| Wind speed (km/h) | 2.91 | 2.26 | +0.36 | 2.76 |
| Precipitation (mm/h) | 0.03 | 0.01 | 0.00 | 0.053 |

* **Wind, UV and precipitation** are about as good as in testing. UV and rain look better than the test scores only
  because December has low UV and no rain.
* **Temperature** error is 1.7× the test error (down from 2× on 12 Dec) and almost unbiased: the models follow the
  average but miss the larger winter day-to-day swings. This is the model drift in §7.2.
* **Humidity** error is 1.3× the test error. Its bias shrank from −7.5 to −2.1 points as the unusual dry spell left
  the window.
* **AQI** error grew to 1.3× the test error: winter AQI is higher and more variable (seasonal factor 1.6 in
  December). It is biased high by 2.6 points, so AQI alerts lean toward false alarms rather than misses.

The dashboard's *forecast skill* panel shows these numbers live.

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
| The "hourly" job ran only about twice a day (8 scheduled runs in 8–12 Dec, ~12 h apart); daily training started 9–16 h late | GitHub cron is best effort and heavily throttled on small repositories | an external scheduler (cron-job.org) calls GitHub's `workflow_dispatch` API at :05 every hour with a token limited to this repository's Actions; the GitHub `schedule:` trigger was removed from `hourly.yml`. Every run still ingests the last 9 days, so any missed hour is back-filled |
| Every LLM call from GitHub Actions failed (11 of 11, 8–12 Dec) and alerts and reports came from templates | the `GROQ_API_KEY` repository secret had never been added; locally the key came from `.env` | found through the failure log (§7.3); secret added on 12 Dec, and the next run's LLM calls succeeded |
| 24 h retrain cooldown ignored; reports and alerts treated as new on every run | the Hopsworks materialization job for `agent_runs` hung in `INITIALIZING` from 7 Dec 13:25 UTC, and a hung execution blocks the scheduled ones, so no run state was saved and every run loaded the 6 Dec state | hung execution stopped on 12 Dec; run state is saved again from then on. The 8–12 Dec run records were not recovered, so the dashboard's alert history has a gap there; their LLM calls, drift checks and forecasts are in the other logs. Next step: check the materialization jobs' last status as part of monitoring |
| 8 drift issues opened in 5 days, all for the same winter temperature drift | the broken cooldown (row above) and one new issue per alert | while an issue with the same label (`drift`, `health`) is open, new events are added to it as comments |
| All Hopsworks materialization jobs fail from 14 Dec 01:37 UTC; dashboard and evaluation see data only up to then | the free tier's $10 monthly budget was spent ($10.05): every materialization and statistics run is a billed Spark job, and four groups were materialized hourly (~104 jobs a day). Hopsworks then froze compute (`exceeded quota: frozen`); the hourly runs still succeed and their rows stay queued | logs materialized every 12 h, raw/feature data daily, statistics off (10 jobs a day); run state and the latest forecast saved as a JSON snapshot that needs no Spark job. The project moved to a new Hopsworks account the same day: history backfilled (34,608 hours), all models retrained (§4), hourly runs back on schedule from 12:05 UTC. The first project's logs (5–14 Dec), which §7 is based on, remain in the old account |
| Health check marked 18 of 37 runs degraded | it flagged any failed materialization run, including single failures the next hourly run recovers from | a job is now flagged only after two failed runs in a row, or when a run is stuck for over 2 h |
| Node 20 deprecation warnings in Actions | old action versions | upgraded to `actions/checkout@v7`, `setup-python@v7` |

## 9. Limitations and next steps

Done since the first version of this report (12 Dec 2026): upper-quantile humidity alerts (§4, §7.1), a seasonal
model-drift baseline (§7.2), LIME next to SHAP (§4) and a pipeline health check (§6).

* **Live history is short.** Alert and drift quality are measured by backtest. The ledger, call log and drift log
  will give live numbers as they grow, and `pipelines.evaluate_agents` regenerates the report.
* **Rain timing** is still poorly forecast by mean regressors (negative R²). The quantile approach used for humidity
  could be applied to rain amount, or a probabilistic model trained for the monsoon months.
* **Drift sensitivity:** PSI on one week cannot reliably detect a 1 SD shift in slowly varying metrics such as AQI.
  A longer window, or a change-point test on the forecast residuals, would detect earlier. The seasonal baseline
  trades some model-drift sensitivity in hard months for far fewer false alarms (§7.2).
* **Upstream changes:** the 2024 → 2025 wind change shows that the provider's model updates are a drift source of
  their own. Training only on data after the change, or adding a regime indicator, would remove the bias.
* **Explanations of tree models disagree in detail:** SHAP and LIME share only a third to a half of their top
  features for the tree models (§4). SHAP is exact for these models and is the reference; LIME is a cross-check.
* **The health check reports but does not repair.** A stuck materialization job still needs to be stopped by hand
  in Hopsworks; the check makes sure that happens within a day instead of after five.
