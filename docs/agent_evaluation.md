# Agent evaluation

Test period (held out from training): **2026-05-05 → 2026-12-06**, Karachi. Live logs: last 30 days.

## Alert quality (backtest)

Each day at 06:00 local the champions forecast the next 24 h. A hazard day is counted when the Alert Agent's rules fire on the forecast (alert) or on the observed values (event).

| metric | days | observed hazard days | alerts | TP | FP | FN | precision | recall | F1 | same level |
|---|---|---|---|---|---|---|---|---|---|---|
| aqi | 214 | 48 | 69 | 45 | 24 | 3 | 0.652 | 0.938 | 0.769 | 0.911 |
| temperature | 214 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| heat_index | 214 | 188 | 187 | 185 | 2 | 3 | 0.989 | 0.984 | 0.987 | 0.892 |
| uv_index | 214 | 155 | 155 | 141 | 14 | 14 | 0.910 | 0.910 | 0.910 | 1.000 |
| wind_speed | 214 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| precipitation | 214 | 0 | 0 | 0 | 0 | 0 | – | – | – | – |
| humidity | 214 | 98 | 16 | 16 | 0 | 82 | 1.000 | 0.163 | 0.281 | 1.000 |

## Data drift: PSI on rolling 7-day windows

Thresholds are calibrated per metric on the training data (95th / 99th percentile of the PSI of its 7-day windows, at least 0.25 / 0.5). No injected drift (false-alarm rate):

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 2.551 | 5.061 | 6.874 | 0.067 | 0.000 |
| temperature | 209 | 0.834 | 1.851 | 2.689 | 0.057 | 0.000 |
| precipitation | 209 | 0.010 | 0.299 | 0.746 | 0.110 | 0.029 |
| humidity | 209 | 0.449 | 2.115 | 3.095 | 0.043 | 0.000 |
| uv_index | 209 | 0.015 | 0.250 | 0.500 | 0.000 | 0.000 |
| wind_speed | 209 | 2.534 | 3.271 | 4.051 | 0.191 | 0.053 |


Injected shift of 0.5 SD (precipitation ×1.5): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 3.547 | 5.061 | 6.874 | 0.211 | 0.024 |
| temperature | 209 | 2.033 | 1.851 | 2.689 | 0.555 | 0.321 |
| precipitation | 209 | 0.010 | 0.299 | 0.746 | 0.110 | 0.029 |
| humidity | 209 | 1.087 | 2.115 | 3.095 | 0.182 | 0.010 |
| uv_index | 209 | 5.946 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 209 | 1.946 | 3.271 | 4.051 | 0.100 | 0.005 |


Injected shift of 1.0 SD (precipitation ×2.0): detection rate

| metric | windows | median PSI | warn at | retrain at | ≥ warn | ≥ retrain |
|---|---|---|---|---|---|---|
| aqi | 209 | 5.604 | 5.061 | 6.874 | 0.656 | 0.182 |
| temperature | 209 | 4.101 | 1.851 | 2.689 | 0.885 | 0.813 |
| precipitation | 209 | 0.010 | 0.299 | 0.746 | 0.225 | 0.167 |
| humidity | 209 | 3.207 | 2.115 | 3.095 | 0.713 | 0.541 |
| uv_index | 209 | 5.810 | 0.250 | 0.500 | 1.000 | 1.000 |
| wind_speed | 209 | 1.919 | 3.271 | 4.051 | 0.091 | 0.005 |


## Model drift: live RMSE / test RMSE ≥ 1.5 on rolling 7-day windows

No injected drift:

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 0.848 | 0.100 |
| temperature | 209 | 0.804 | 0.072 |
| precipitation | 209 | 0.722 | 0.134 |
| humidity | 209 | 0.501 | 0.172 |
| uv_index | 209 | 0.900 | 0.177 |
| wind_speed | 209 | 0.948 | 0.000 |


Observations biased by 1.0× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 1.149 | 0.215 |
| temperature | 209 | 1.214 | 0.321 |
| precipitation | 209 | 1.121 | 0.167 |
| humidity | 209 | 1.199 | 0.268 |
| uv_index | 209 | 1.378 | 0.416 |
| wind_speed | 209 | 1.264 | 0.239 |


Observations biased by 1.5× test RMSE: detection rate

| metric | windows | median ratio | flagged |
|---|---|---|---|
| aqi | 209 | 1.578 | 0.703 |
| temperature | 209 | 1.633 | 0.660 |
| precipitation | 209 | 1.460 | 0.464 |
| humidity | 209 | 1.668 | 0.871 |
| uv_index | 209 | 1.783 | 0.842 |
| wind_speed | 209 | 1.673 | 0.675 |


## LLM calls (live agent call log)

| agent | LLM attempts | ok | errors | error rate | answered by fallback model | template fallbacks | latency p50 ms | latency p95 ms |
|---|---|---|---|---|---|---|---|---|
| weather_report | 1 | 1 | 0 | 0.0 | 0 | 0 | 2748.2 | 2748.2 |


Total calls: 1, failed calls: 0.


### Failed calls

_no data_


## Drift events (live drift log, level warn or retrain)

_no data_
