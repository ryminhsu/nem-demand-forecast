# Day-ahead electricity demand forecasting for the NEM

Hourly demand forecasts for the next day in the five regions of Australia's National Electricity Market (NSW, QLD, VIC, SA, TAS), built from public AEMO and weather data.

![Error by region](figures/map_wape.png)

## The task

At midnight, forecast each of the next 24 hourly demand values. The model may use demand up to the end of the previous day and the weather for the target day. Models are trained with reanalysis weather; the test period is also scored with the weather forecasts that existed the day before.

| Period | Dates | Used for |
|---|---|---|
| Train | Jan 2020 to Jun 2024 | fitting |
| Validation | Jul 2024 to Jun 2025 | early stopping, choosing settings |
| Test | Jul 2025 to Oct 2026 | final scores, used once |

## Results (test period)

<!--RESULTS-->
WAPE in %, test period, lower is better. Bold marks the best model in each row. Seed SD is the standard deviation of single-run scores over 5 seeds; the GRU and Transformer columns are the mean of those runs.

| Region | Last week | XGBoost | GRU | Transformer | Average | GRU seed SD | Transformer seed SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| New South Wales | 9.43 | 3.65 | 3.03 | **2.82** | 2.85 | ± 0.06 | ± 0.04 |
| Queensland | 6.78 | 2.87 | 2.30 | 2.23 | **2.21** | ± 0.02 | ± 0.02 |
| Victoria | 11.29 | 5.43 | 4.61 | 4.53 | **4.51** | ± 0.17 | ± 0.16 |
| South Australia | 17.54 | 6.96 | 5.96 | **5.65** | 5.79 | ± 0.15 | ± 0.11 |
| Tasmania | 7.49 | 5.23 | 5.11 | 4.96 | **4.92** | ± 0.22 | ± 0.18 |
| All regions | 9.52 | 4.14 | 3.48 | **3.34** | 3.35 |  |  |

Transformer had the lowest error on the validation year and is the headline model. On the test period it cuts the error of the same-hour-last-week reference by 65% and misses the daily peak by 1.9% on average.

**With real weather forecasts.** The models are trained on reanalysis weather. A live system only has the forecast, so the test period was scored again with the hourly forecasts Open-Meteo archived one day before each target hour (24 to 48 hours ahead, slightly older than a midnight run would use). All regions, WAPE %:

| Model | Reanalysis weather | Day-before forecast weather | Change |
|---|---:|---:|---:|
| XGBoost | 4.14 | 4.36 | +0.22 |
| GRU | 3.48 | 3.74 | +0.26 |
| Transformer | 3.34 | 3.63 | +0.29 |
| Average of the three | 3.35 | 3.62 | +0.27 |

**Prediction intervals.** The Transformer forecast gets an interval from its own errors on the validation year (quantiles per region and hour of day, split conformal). Share of test hours that fall inside:

| Interval | Target coverage | Test coverage, reanalysis weather | Test coverage, forecast weather |
|---|---:|---:|---:|
| 80% | 80% | 73.8% | 70.2% |
| 90% | 90% | 85.1% | 81.9% |

The intervals are too narrow on the test period. The validation year was easier than the test period in Victoria (WAPE 3.5% on validation, 4.5% on test) and Tasmania (WAPE 3.6% on validation, 5.0% on test), so residuals taken from it understate the test errors. Calibrating on a rolling window of recent errors would track this kind of shift; it is not done here.
<!--/RESULTS-->

![Test-period error by region](figures/wape_by_region.png)

![NSW, hottest week](figures/nsw_week.png)

## Live forecast

The Transformer also runs live. A GitHub Actions job (`.github/workflows/daily-forecast.yml`) starts at 01:40 AEST each night, after AEMO publishes the previous day's demand. It downloads the last week of demand and the Open-Meteo weather forecast, forecasts the 24 hours of the new day for all five regions, fills in yesterday's actuals, and commits `docs/live.json`, `docs/live_history.csv` and the rebuilt page. The top panel of the results page (`docs/index.html`) shows today's forecast with its 80% interval and the live track record.

- The live model is refit on all data from Jan 2020 to Oct 2026 (`python src/live.py train`). With no validation split left, it trains for a fixed 60 epochs with a cosine learning-rate schedule. Fitted on the training years only, that schedule scored 3.03% WAPE on the validation year, against 3.01% for the early-stopped backtest model. Three runs are averaged.
- The 80% interval uses the backtest errors with forecast weather on the test period, per region and hour, since the validation-year band was too narrow.

### API

`api/app.py` serves the same forecast over HTTP (FastAPI):

```bash
uvicorn api.app:app --port 8000          # from the repository root
curl "localhost:8000/forecast?region=NSW1"
curl localhost:8000/health
```

Response, shortened to the first three hours:

```json
{"day": "2026-11-23", "region": "NSW1", "unit": "MW",
 "hours": ["00:00", "01:00", "02:00"],
 "forecast": [7194, 6868, 6731],
 "lo": [7005, 6763, 6723],
 "hi": [7351, 7046, 6988]}
```

The `Dockerfile` packages the API with the CPU build of PyTorch, and `.github/workflows/docker.yml` builds the image and queries it on every change to the serving code. `render.yaml` is a blueprint for running the image on Render's free tier.

## Forecast assistant

`assistant/` answers plain-language questions about the forecasts with Claude and tool use, e.g. "When does NSW peak today and how sure is that?", "Has the live system been worse than the backtest in Victoria?" or "Why WAPE and not MAPE?".

The model does not see the data directly. It calls four tools that read the files this repository already produces:

| Tool | Source | Returns |
|---|---|---|
| `get_today_forecast` | `docs/live.json` | peak, minimum and daily energy per region, change against yesterday's peak; hourly values with the 80% interval for one region |
| `get_live_track_record` | `docs/live_history.csv` | live WAPE and bias per region, worst region-days, backtest WAPE for comparison |
| `get_backtest_metrics` | `results/metrics.json` | test-period scores of every model with reanalysis or forecast weather, interval coverage |
| `search_project_docs` | `README.md` | BM25 search over the write-up for how and why questions |

The loop (`assistant/agent.py`) sends tool results back until the model gives a final answer, returns failed tool calls as errors so the model can correct them (an unknown region such as Western Australia, for example), and keeps the whole assistant turn in the history so follow-up questions work. After each answer, every number in it is checked against the tool results, allowing differences and percentage changes of two returned values. Numbers that cannot be traced come back as `unverified_numbers`.

```bash
export ANTHROPIC_API_KEY=...
python -m assistant "Which region peaks highest today?"
python -m assistant                       # interactive, with follow-ups
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Is the live forecast for Victoria doing worse than the backtest?"}'
```

In the API, `/ask` uses the forecast computed for today when it is available and the last committed `docs/live.json` otherwise. Without an API key it answers 503.

**Testing.** `tests/test_assistant.py` checks the tools against the committed files and runs the loop with a scripted client, so it needs no key and runs in CI (`.github/workflows/tests.yml`). `eval/run_eval.py` sends 13 fixed questions to the real model: today's peaks and intervals, live against backtest errors, the method, two questions outside the system's scope (prices, Perth) and one in Chinese. Expected values are read from the data at run time. A case passes when the right tool was called, the expected values are in the answer and no number in it is untraced.

## Models

- **Same hour last week.** The reference. Any useful model has to beat it clearly.
- **XGBoost.** One model per region. Features: hour, weekday, season, state public holidays, demand at the same hour one, two and seven days earlier, the previous day's mean, peak and minimum, and hourly weather (temperature, apparent temperature, humidity, solar radiation, cloud, wind, rain) plus daily temperature summaries. Three tree settings were compared on the validation year.
- **GRU.** One encoder-decoder network shared by all regions, with a learned region embedding. The encoder reads the past 168 hours of demand and weather; the decoder reads the next day's weather and calendar and outputs 24 values. Trained with L1 loss, early stopping on the validation year, and repeated over five random seeds. The forecast is the mean of the five runs.
- **Transformer.** One encoder shared by all regions. The past week is cut into seven daily patches (24 hours of demand and weather each) and the target day into 24 hourly tokens (weather and calendar), with a region embedding added to every token. Three encoder layers mix the 31 tokens, and the 24 target-hour tokens are read out as the forecast. Same loss, early stopping and five seeds as the GRU.
- **Average** of XGBoost, GRU and Transformer.
- **Prediction intervals.** Split conformal: the headline model's residuals on the validation year give the 10th/90th (80% interval) and 5th/95th (90% interval) percentiles per region and hour of day, which are added to the test forecasts.

Scores use WAPE (total absolute error divided by total demand) rather than MAPE, because South Australia's operational demand drops close to zero and below it on sunny days when rooftop solar covers most of the load.

## Limitations

- Models are trained on ERA5 reanalysis weather and only scored with forecasts, because the forecast archive starts in 2024. Training on archived forecasts would let the models learn how much to trust them.
- One weather point per region, at the capital city.
- Operational demand only. Rooftop solar output is not modelled separately, so it enters through solar radiation and cloud cover.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/fetch_data.py      # about 10 minutes, ~200 MB
.venv/bin/python src/prepare.py
.venv/bin/python src/train.py xgb
.venv/bin/python src/train.py gru 5     # 5 GRU seeds
.venv/bin/python src/train.py tf 5      # 5 Transformer seeds
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py # writes docs/index.html
.venv/bin/python src/live.py train      # refit for live use, writes models/
.venv/bin/python src/live.py forecast   # today's forecast, writes docs/live.json
.venv/bin/python -m pytest -q tests      # assistant tests, no API key needed
.venv/bin/python eval/run_eval.py       # assistant eval, needs ANTHROPIC_API_KEY
```

## Data

- Demand: [AEMO aggregated price and demand data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data)
- Weather: [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5) and [previous-runs API](https://open-meteo.com/en/docs/previous-runs-api) (archived forecasts), CC BY 4.0
- State boundaries: [Natural Earth](https://www.naturalearthdata.com/), public domain

Raw data is not stored in this repository; `fetch_data.py` downloads it.
