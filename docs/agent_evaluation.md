# Agent evaluation

Test period (held out from training): **2026-05-08 → 2026-12-10**, Karachi. Live logs: last 30 days.

## Alert quality (backtest)

Each day at 06:00 local the champions forecast the next 24 h. A hazard day is counted when the Alert Agent's rules fire on the forecast (alert) or on the observed values (event).

| metric | days | observed hazard days | alerts | TP | FP | FN | precision | recall | F1 | same level |
|---|---|---|---|---|---|---|---|---|---|---|
| aqi | 215 | 48 | 71 | 44 | 27 | 4 | 0.620 | 0.917 | 0.739 | 0.909 |
| temperature | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| heat_index | 215 | 185 | 186 | 183 | 3 | 2 | 0.984 | 0.989 | 0.987 | 0.896 |
| uv_index | 215 | 152 | 152 | 138 | 14 | 14 | 0.908 | 0.908 | 0.908 | 1.000 |
| wind_speed | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| precipitation | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| humidity | 215 | 99 | 15 | 14 | 1 | 85 | 0.933 | 0.141 | 0.246 | 0.929 |

## Data drift: PSI on rolling 7-day windows

Thresholds are calibrated per metric on the training data (95th / 99th percentile of the PSI of its 7-day windows, at least 0.25 / 0.5). No injected drift (false-alarm rate):

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 2.480 | 5.054 | 6.863 | 0.072 | 0.000 |
| temperature | 209 | 0.858 | 1.886 | 2.687 | 0.048 | 0.000 |
| precipitation | 209 | 0.008 | 0.299 | 0.745 | 0.115 | 0.024 |
| humidity | 209 | 0.450 | 2.102 | 3.095 | 0.048 | 0.000 |
| uv_index | 209 | 0.016 | 0.250 | 0.500 | 0.000 | 0.000 |
| wind_speed | 209 | 2.559 | 3.258 | 4.040 | 0.201 | 0.038 |


Injected shift of 0.5 SD (precipitation ×1.5): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 3.452 | 5.054 | 6.863 | 0.201 | 0.024 |
| temperature | 209 | 2.121 | 1.886 | 2.687 | 0.555 | 0.321 |
| precipitation | 209 | 0.008 | 0.299 | 0.745 | 0.115 | 0.024 |
| humidity | 209 | 1.149 | 2.102 | 3.095 | 0.206 | 0.010 |
| uv_index | 209 | 5.955 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 209 | 1.943 | 3.258 | 4.040 | 0.110 | 0.000 |


Injected shift of 1.0 SD (precipitation ×2.0): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 5.579 | 5.054 | 6.863 | 0.636 | 0.158 |
| temperature | 209 | 4.129 | 1.886 | 2.687 | 0.885 | 0.818 |
| precipitation | 209 | 0.009 | 0.299 | 0.745 | 0.230 | 0.163 |
| humidity | 209 | 3.247 | 2.102 | 3.095 | 0.732 | 0.545 |
| uv_index | 209 | 5.827 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 209 | 1.888 | 3.258 | 4.040 | 0.081 | 0.000 |


## Model drift: live RMSE / test RMSE ≥ 1.5 on rolling 7-day windows

No injected drift:

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 0.806 | 0.081 |
| temperature | 209 | 0.832 | 0.086 |
| precipitation | 209 | 0.724 | 0.129 |
| humidity | 209 | 0.504 | 0.177 |
| uv_index | 209 | 0.886 | 0.177 |
| wind_speed | 209 | 0.944 | 0.000 |


Observations biased by 1.0× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 1.177 | 0.230 |
| temperature | 209 | 1.228 | 0.325 |
| precipitation | 209 | 1.125 | 0.167 |
| humidity | 209 | 1.202 | 0.282 |
| uv_index | 209 | 1.380 | 0.421 |
| wind_speed | 209 | 1.267 | 0.230 |


Observations biased by 1.5× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 1.610 | 0.703 |
| temperature | 209 | 1.643 | 0.660 |
| precipitation | 209 | 1.469 | 0.464 |
| humidity | 209 | 1.669 | 0.866 |
| uv_index | 209 | 1.785 | 0.828 |
| wind_speed | 209 | 1.652 | 0.684 |


## LLM calls (live agent call log)

| agent | LLM attempts | ok | errors | error rate | answered by fallback model | template fallbacks | latency p50 ms | latency p95 ms |
|---|---|---|---|---|---|---|---|---|
| alert | 3 | 0 | 3 | 1.0 | 0 | 3 | – | – |
| weather_report | 9 | 1 | 8 | 0.9 | 0 | 8 | 2748.2 | 2748.2 |


Total calls: 23, failed calls: 11.


### Failed calls

| called_at | agent | model | error |
|---|---|---|---|
| 2026-12-12 05:46:30.535740+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-12 05:46:30.533492+00:00 | alert | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-11 12:01:26.129943+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-10 22:28:29.843681+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-10 05:40:59.775626+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-10 05:40:59.773633+00:00 | alert | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-09 14:43:26.847936+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-09 14:43:26.845185+00:00 | alert | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-09 01:49:59.146522+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-08 15:25:59.426970+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |
| 2026-12-08 03:30:36.683259+00:00 | weather_report | openai/gpt-oss-120b | GROQ_API_KEY not set |


## Drift events (live drift log, level warn or retrain)

| checked_at | metric | drift_type | score | threshold | level | action |
|---|---|---|---|---|---|---|
| 2026-12-09 01:49:19.538833+00:00 | temperature | model | 1.939 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-09 01:49:19.538833+00:00 | humidity | model | 1.517 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-09 14:42:41.818078+00:00 | humidity | model | 1.514 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-09 14:42:41.818078+00:00 | temperature | model | 1.784 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-10 05:40:23.862068+00:00 | temperature | data | 1.878 | 2.688 | warn | warn_logged |
| 2026-12-10 05:40:23.862068+00:00 | temperature | model | 1.893 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-10 22:27:45.223758+00:00 | humidity | data | 2.936 | 3.095 | warn | warn_logged |
| 2026-12-10 22:27:45.223758+00:00 | temperature | data | 1.922 | 2.688 | warn | warn_logged |
| 2026-12-10 22:27:45.223758+00:00 | temperature | model | 1.735 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-11 12:00:45.612621+00:00 | humidity | data | 4.837 | 3.095 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-11 12:00:45.612621+00:00 | temperature | data | 2.495 | 2.688 | warn | warn_logged |
| 2026-12-11 12:00:45.612621+00:00 | temperature | model | 1.913 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-12 05:45:52.674907+00:00 | humidity | data | 5.412 | 3.095 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-12 05:45:52.674907+00:00 | temperature | model | 1.961 | 1.500 | retrain | retrain_triggered (HTTP 204); team: github_issue:ok |
| 2026-12-12 05:45:52.674907+00:00 | temperature | data | 2.351 | 2.687 | warn | warn_logged |
