# Day-ahead electricity demand forecasting for the NEM

Hourly demand forecasts for the next day in the five NEM regions (NSW, QLD, VIC, SA, TAS), from public AEMO demand and Open-Meteo weather. The best model runs every night and publishes the next day's forecast.

Results page: https://ryminhsu.github.io/nem-demand-forecast/

![Error by region](figures/map_wape.png)

## Setup

At midnight, forecast the next 24 hours. Inputs are demand up to the end of the previous day and the weather for the target day.

| Period | Dates | Used for |
|---|---|---|
| Train | Jan 2020 to Jun 2024 | fitting |
| Validation | Jul 2024 to Jun 2025 | early stopping, model choice |
| Test | Jul 2025 to Oct 2026 | final scores |

## Results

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

![NSW, hottest week](figures/nsw_week.png)

## Models

- **Same hour last week**: the reference.
- **XGBoost**: one model per region, with calendar, lagged demand and hourly weather features.
- **GRU**: encoder-decoder shared by all regions. Reads the past 168 hours, outputs the next 24.
- **Transformer**: the past week as seven daily patches plus 24 hourly tokens for the target day, shared by all regions.
- **Average** of the three.
- **Intervals**: split conformal on the validation-year residuals, per region and hour.

GRU and Transformer are averaged over 5 seeds. I report WAPE rather than MAPE because South Australia's operational demand gets close to zero (and below) on sunny days when rooftop solar covers most of the load.

## Live forecast

A GitHub Actions job runs at 01:40 AEST each night. It downloads the last week of demand and the weather forecast, predicts the new day for all five regions, fills in yesterday's actuals and commits `docs/live.json` and `docs/live_history.csv`.

The live model is refit on all data up to Oct 2026. With no validation set left, it trains for a fixed 60 epochs with a cosine learning-rate schedule (on the training years alone this gave 3.03% validation WAPE, against 3.01% with early stopping).

`api/app.py` serves the forecast with FastAPI, and the `Dockerfile` packages it:

```bash
uvicorn api.app:app --port 8000
curl "localhost:8000/forecast?region=NSW1"
```

`assistant/` answers questions about the forecasts ("When does NSW peak today?") by calling tools that read the forecast and metric files. It needs an `ANTHROPIC_API_KEY`; the tests in `tests/` run without one.

## Limitations

- Trained on reanalysis weather; the archive of real forecasts only starts in 2024.
- One weather point per region, at the capital city.
- Rooftop solar is not modelled separately.

## Run it

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/fetch_data.py      # about 10 minutes, ~200 MB
.venv/bin/python src/prepare.py
.venv/bin/python src/train.py xgb
.venv/bin/python src/train.py gru 5
.venv/bin/python src/train.py tf 5
.venv/bin/python src/train.py merge
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_dashboard.py
```

## Data

- Demand: [AEMO aggregated price and demand data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data)
- Weather: [Open-Meteo](https://open-meteo.com/) historical (ERA5) and previous-runs APIs, CC BY 4.0
- Boundaries: [Natural Earth](https://www.naturalearthdata.com/)

Raw data is not stored here; `fetch_data.py` downloads it.
