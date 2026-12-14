# Agent evaluation

Test period (held out from training): **2026-05-10 → 2026-12-12**, Karachi. Live logs: last 30 days.

## Alert quality (backtest)

Each day at 06:00 local the champions forecast the next 24 h. A hazard day is counted when the Alert Agent's rules fire on the forecast (alert) or on the observed values (event).

| metric | days | observed hazard days | alerts | TP | FP | FN | precision | recall | F1 | same level |
|---|---|---|---|---|---|---|---|---|---|---|
| aqi | 215 | 49 | 72 | 45 | 27 | 4 | 0.625 | 0.918 | 0.744 | 0.911 |
| temperature | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| heat_index | 215 | 183 | 184 | 181 | 3 | 2 | 0.984 | 0.989 | 0.986 | 0.895 |
| uv_index | 215 | 150 | 150 | 136 | 14 | 14 | 0.907 | 0.907 | 0.907 | 1.000 |
| wind_speed | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| precipitation | 215 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| humidity | 215 | 97 | 110 | 65 | 45 | 32 | 0.591 | 0.670 | 0.628 | 0.985 |


Humidity ≥ 90 %: the Alert Agent tests the upper-quantile forecast. The same rules on the mean forecast only, for comparison:

| metric | days | observed hazard days | alerts | TP | FP | FN | precision | recall | F1 | same level |
|---|---|---|---|---|---|---|---|---|---|---|
| humidity (mean model) | 215 | 97 | 13 | 12 | 1 | 85 | 0.923 | 0.124 | 0.218 | 0.917 |
| humidity (upper quantile) | 215 | 97 | 110 | 65 | 45 | 32 | 0.591 | 0.670 | 0.628 | 0.985 |

## Data drift: PSI on rolling 7-day windows

Thresholds are calibrated per metric on the training data (95th / 99th percentile of the PSI of its 7-day windows, at least 0.25 / 0.5). No injected drift (false-alarm rate):

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 210 | 2.493 | 5.060 | 6.855 | 0.071 | 0.000 |
| temperature | 210 | 0.863 | 1.885 | 2.686 | 0.057 | 0.000 |
| precipitation | 210 | 0.008 | 0.299 | 0.745 | 0.105 | 0.024 |
| humidity | 210 | 0.487 | 2.102 | 3.094 | 0.057 | 0.010 |
| uv_index | 210 | 0.016 | 0.250 | 0.500 | 0.000 | 0.000 |
| wind_speed | 210 | 2.544 | 3.256 | 4.039 | 0.205 | 0.038 |


Injected shift of 0.5 SD (precipitation ×1.5): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 210 | 3.449 | 5.060 | 6.855 | 0.200 | 0.024 |
| temperature | 210 | 2.323 | 1.885 | 2.686 | 0.633 | 0.376 |
| precipitation | 210 | 0.008 | 0.299 | 0.745 | 0.105 | 0.024 |
| humidity | 210 | 1.168 | 2.102 | 3.094 | 0.210 | 0.024 |
| uv_index | 210 | 5.957 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 210 | 1.942 | 3.256 | 4.039 | 0.114 | 0.000 |


Injected shift of 1.0 SD (precipitation ×2.0): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 210 | 5.565 | 5.060 | 6.855 | 0.629 | 0.176 |
| temperature | 210 | 4.347 | 1.885 | 2.686 | 0.886 | 0.819 |
| precipitation | 210 | 0.008 | 0.299 | 0.745 | 0.219 | 0.162 |
| humidity | 210 | 3.265 | 2.102 | 3.094 | 0.748 | 0.557 |
| uv_index | 210 | 5.841 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 210 | 1.889 | 3.256 | 4.039 | 0.095 | 0.000 |


## Model drift: live RMSE / seasonal baseline ≥ 1.5 on rolling 7-day windows

Baseline = test RMSE × the month's seasonal factor (naive-forecast difficulty of the month, at least 1).

No injected drift, seasonal baseline (as the Drift Agent checks):

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 210 | 0.770 | 0.043 |
| temperature | 210 | 0.793 | 0.043 |
| precipitation | 210 | 0.534 | 0.110 |
| humidity | 210 | 0.486 | 0.038 |
| uv_index | 210 | 0.708 | 0.071 |
| wind_speed | 210 | 0.922 | 0.000 |


No injected drift, plain test RMSE (before the seasonal baseline):

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 210 | 0.809 | 0.081 |
| temperature | 210 | 0.836 | 0.105 |
| precipitation | 210 | 0.715 | 0.129 |
| humidity | 210 | 0.503 | 0.181 |
| uv_index | 210 | 0.882 | 0.176 |
| wind_speed | 210 | 0.945 | 0.000 |


Winter windows of the test period (Nov–Dec, unseen by the models; every flag is a false alarm), plain vs seasonal baseline:

| metric | windows | flagged (plain) | flagged (seasonal) |
|---|---|---|---|
| aqi | 37 | 0.216 | 0.000 |
| temperature | 37 | 0.405 | 0.189 |
| precipitation | 37 | 0.189 | 0.189 |
| humidity | 37 | 0.622 | 0.000 |
| uv_index | 37 | 0.000 | 0.000 |
| wind_speed | 37 | 0.000 | 0.000 |


Observations biased by 1.0× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 210 | 1.090 | 0.186 |
| temperature | 210 | 1.160 | 0.148 |
| precipitation | 210 | 0.940 | 0.105 |
| humidity | 210 | 1.156 | 0.076 |
| uv_index | 210 | 1.127 | 0.129 |
| wind_speed | 210 | 1.220 | 0.186 |


Observations biased by 1.5× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 210 | 1.504 | 0.500 |
| temperature | 210 | 1.559 | 0.629 |
| precipitation | 210 | 1.410 | 0.324 |
| humidity | 210 | 1.596 | 0.729 |
| uv_index | 210 | 1.525 | 0.586 |
| wind_speed | 210 | 1.595 | 0.633 |


## LLM calls (live agent call log)

| agent | LLM attempts | ok | errors | error rate | answered by fallback model | template fallbacks | latency p50 ms | latency p95 ms |
|---|---|---|---|---|---|---|---|---|
| alert | 5 | 2 | 3 | 0.6 | 0 | 3 | 807.1 | 879.1 |
| weather_report | 12 | 4 | 8 | 0.7 | 0 | 8 | 987.9 | 2489.9 |


Total calls: 28, failed calls: 11.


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
| 2026-12-13 15:06:37.897214+00:00 | temperature | model | 1.625 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 15:06:37.897214+00:00 | humidity | data | 2.314 | 3.094 | warn | warn_logged |
| 2026-12-13 16:06:51.882305+00:00 | temperature | model | 1.623 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 16:06:51.882305+00:00 | humidity | data | 2.276 | 3.094 | warn | warn_logged |
| 2026-12-13 17:06:31.352834+00:00 | temperature | model | 1.623 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 17:06:31.352834+00:00 | humidity | data | 2.244 | 3.094 | warn | warn_logged |
| 2026-12-13 18:06:45.130584+00:00 | humidity | data | 2.182 | 3.094 | warn | warn_logged |
| 2026-12-13 18:06:45.130584+00:00 | temperature | model | 1.623 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 19:06:59.421926+00:00 | temperature | model | 1.617 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 19:06:59.421926+00:00 | humidity | data | 2.209 | 3.094 | warn | warn_logged |
| 2026-12-13 20:06:30.569337+00:00 | humidity | data | 2.176 | 3.094 | warn | warn_logged |
| 2026-12-13 20:06:30.569337+00:00 | temperature | model | 1.608 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 21:06:45.461750+00:00 | temperature | model | 1.594 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 21:06:45.461750+00:00 | humidity | data | 2.164 | 3.094 | warn | warn_logged |
| 2026-12-13 22:06:47.199949+00:00 | humidity | data | 2.158 | 3.094 | warn | warn_logged |
| 2026-12-13 22:06:47.199949+00:00 | temperature | model | 1.576 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 23:06:23.385647+00:00 | temperature | model | 1.565 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
| 2026-12-13 23:06:23.385647+00:00 | humidity | data | 2.153 | 3.094 | warn | warn_logged |
| 2026-12-14 00:06:50.093664+00:00 | humidity | data | 2.147 | 3.094 | warn | warn_logged |
| 2026-12-14 00:06:50.093664+00:00 | temperature | model | 1.560 | 1.500 | retrain | retrain_cooldown (last trigger 2026-12-13 12:06:27.676695+00:00) |
