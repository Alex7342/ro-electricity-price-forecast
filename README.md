# Tomorrow's electricity price for Romania

Every morning, this project publishes a forecast of the next day's hourly day-ahead electricity price
for Romania, before the market publishes the real prices. It is made for a company that runs a
battery: the forecast tells it when to charge (cheap hours) and when to discharge (expensive hours).

- **Live page:** https://alex7342.github.io/ro-electricity-price-forecast/ shows tomorrow's forecast
  and battery plan, and the score of each of the last 7 days. It is updated every morning.
- **Best model:** Chronos-2, a pretrained deep-learning model, with the load and weather forecasts
  as extra inputs (`chronos2_cov`). This is the model that runs live.
- **Result:** over the 92 test days (11 Sep to 12 Dec 2026), following its forecast earns 80.8% of
  the best possible profit (19,124 of 23,670 EUR). LightGBM earns 73.8%, and repeating the previous
  day's prices 64.3%.
- **Decisions:** logged in [DECISIONS.md](DECISIONS.md).

## Live forecast

**https://alex7342.github.io/ro-electricity-price-forecast/**

Every morning at 09:20 UTC, a GitHub Actions job ([live.yml](.github/workflows/live.yml)):

1. downloads the last 400 days of prices, and the load and weather forecasts up to tomorrow;
2. forecasts the next market day with `chronos2_cov`;
3. picks the battery's charge and discharge hours from the forecast;
4. scores each of the last 7 days whose real prices are out: the share of the best possible profit
   that the day's battery plan earned;
5. publishes the forecasts, the battery plans and the scores on GitHub Pages.

The page lets you pick tomorrow or one of the last 7 days. Past days keep the forecast they were
published with: each run reads back the file published the day before. A day that never had a live
forecast (before the page existed, or after a failed run) is forecast afterwards, the backtest way,
with only the data known that morning, and is marked "afterwards". The downloaded data is never
published.

A backup run at 10:20 UTC covers a run that GitHub skipped or started very late: it does nothing if
tomorrow's forecast is already published. Both are before the auction closes at 12:00 CET (11:00 UTC).
If the load forecast for 1 or 2 hours of the day is not out yet (the day's last hour comes out with
the next day's load forecast), the hour before is used.

## The client

A company that operates a grid-scale battery in Romania. Every morning, before the day-ahead auction
closes, it decides in which hours of tomorrow to charge the battery (buy power) and in which to
discharge it (sell power). It earns the price difference between those hours.

Working assumptions:

- A 1 MW / 2 MWh battery doing one full cycle per day: it charges for 2 hours in a row, then
  discharges for 2 hours in a row later in the same market day.
- 85% round-trip efficiency: 2 MWh bought give 1.7 MWh sold. The daily profit is
  `0.85 × (sum of the 2 discharge-hour prices) − (sum of the 2 charge-hour prices)`, in EUR.
- If the forecast price difference does not cover the efficiency loss, the battery stays idle that day.

What matters to the client is not the error on every hour, but whether the forecast picks the right
hours to charge and discharge. The main metric is therefore the **profit captured by following the
forecast, as a share of the profit with perfect knowledge of tomorrow's prices**, summed over the test
period. The usual error metrics (such as the mean absolute error per hour) are reported as well.

## What exactly is forecast

- **Target:** the hourly prices of the next day-ahead auction. The market runs on CET days, so the
  delivery day D+1 covers **01:00 on D+1 to 01:00 on D+2, Romanian time** (24 hours, 23 or 25 on
  daylight-saving days). The 00:00–01:00 hour of the Romanian calendar day is already known in the
  morning, from the previous auction, so it is not forecast.
- **When:** every morning at 09:00 UTC (11:00 Romanian time in winter), before the auction closes
  at 12:00 CET.
- **Test set:** the last 3 months of data, because they are the closest to live conditions. Each day
  is forecast using only the data that would have been available that morning.

## Data

| Source | What | Resolution | Notes |
|--------|------|------------|-------|
| [Energy-Charts](https://api.energy-charts.info) `/price?bzn=RO` | Day-ahead price, EUR/MWh | 1 h until 30 Sep 2025, 15 min since 1 Oct 2025 | Aggregated to hourly means. |
| Energy-Charts `/public_power_forecast?country=ro` | Day-ahead forecasts of load, solar, onshore wind | 15 min | Aggregated to hourly means. |
| [Open-Meteo historical forecast API](https://open-meteo.com/en/docs/historical-forecast-api) | Archived weather *forecasts* for a few Romanian locations | 1 h | Used for training, so the model sees forecasts, not observed weather. They are slightly more accurate than a real day-ahead forecast, so results with weather are a bit optimistic. |
| [Open-Meteo forecast API](https://open-meteo.com/en/docs) | Live weather forecast | 1 h | Used for the daily forecast. |

### What is known when (checked on 12 Dec 2026, around 11:30 UTC)

- Tomorrow's prices are **not** published yet at that time. The day-ahead auction closes at 12:00 CET
  and results come out shortly after, so the forecast has to be out earlier.
- Tomorrow's **load** forecast **is** already published.
- Tomorrow's **solar and wind** forecasts are **not** published yet (by EU rules they are due by 18:00 CET).
  A morning forecast cannot use them, so weather forecasts stand in for them.
- Energy-Charts interprets `start`/`end` dates as Romanian local days. All data is stored in UTC.

### Data quality (history from 1 Jan 2023)

- No missing hours in any series, except one whole market day of prices (21 Nov 2026) that is
  missing at the source.
- Prices range from about −106 to 1022 EUR/MWh. About 2.4% of hours are at or below zero.
- Average price: about 104 EUR/MWh in 2023 and 2024, 108 in 2025, and **156 in 2026**. The model
  has to cope with this jump in level.

### Other data that could help

Besides prices, the load forecast and weather forecasts, these could improve the forecast:

- **Prices in Hungary and Bulgaria**, and the cross-border capacity: the markets are linked, so
  prices often move together.
- **Gas and CO₂ prices**: they set the cost of gas plants, which often set the price in the
  expensive hours.
- **Hydropower**: river flows and reservoir levels, because Romania gets a large part of its power
  from hydropower plants.
- **Plant outages**: when a large plant, such as a Cernavodă nuclear unit, is off, prices rise.

## Models

- **Baselines** (`naive_day`, `naive_week`): repeat the prices of the same hours one day or one
  week earlier.
- **LightGBM** (`lightgbm`): a gradient-boosted tree model. One model for all hours, retrained
  every morning on all the days before. Its inputs, all known at 09:00 UTC the day before:
  - calendar: hour, weekday, weekend, Romanian public holiday;
  - recent prices: the same hour one day and one week earlier; mean, min and max of the day before;
  - load forecast: the hour, and the day's mean and max;
  - weather forecast: mean temperature, wind at Dobrogea, sun at Craiova, mean cloud cover.

  It predicts the change from the same hour the day before, then adds that price back. This copes
  better with the 2026 price jump. On the 3 months before the test period it did slightly better
  than predicting the price itself.
- **Chronos-2** (`chronos2`, `chronos2_cov`): Amazon's pretrained deep-learning model for time series
  ([amazon/chronos-2](https://huggingface.co/amazon/chronos-2), October 2025), a transformer with
  120 million parameters trained on many other time series. It is used as it is ("zero-shot"):
  it is never trained on our data. Each morning it reads the last 8,192 hourly prices (about
  11 months) and continues the series for the next market day. Its median is the forecast.
  - `chronos2`: prices only.
  - `chronos2_cov`: also reads the load forecast and the same weather forecasts as LightGBM:
    their past values next to the prices, and their values for the next day.

  On the 3 months before the test period, the version with load and weather did better (93.6% of
  the best profit, against 92.6%), so it is the main one. Chronos-2 needs PyTorch, which has no
  version for this project's Intel Mac, so it runs on GitHub Actions. Its forecasts are scored here
  with the same backtest.

## Results

Test period: 11 Sep to 12 Dec 2026, 92 market days (21 Nov is skipped: no prices). Each day is
forecast with only the data known at 09:00 UTC the day before. With perfect foresight the battery
would earn 23,670 EUR.

| Model | Profit share | Profit (EUR) | MAE | RMSE |
|-------|-------------:|-------------:|----:|-----:|
| Same hour, previous day (`naive_day`) | 64.3% | 15,220 | 50.0 | 80.2 |
| Same hour, one week earlier (`naive_week`) | 64.2% | 15,193 | 62.3 | 90.1 |
| LightGBM, all inputs (`lightgbm`) | 73.8% | 17,460 | 42.8 | 65.9 |
| LightGBM without weather (`lightgbm_no_weather`) | 72.9% | 17,255 | 44.9 | 67.7 |
| LightGBM without load forecast (`lightgbm_no_load`) | 71.8% | 16,993 | 44.5 | 66.9 |
| Chronos-2 with load and weather (`chronos2_cov`) | **80.8%** | **19,124** | **35.0** | **55.9** |
| Chronos-2, prices only (`chronos2`) | 80.0% | 18,945 | 36.3 | 58.6 |

MAE and RMSE are in EUR/MWh, per hour. The week-old prices have a larger error but earn almost
the same, because the daily shape (cheap at midday, expensive in the evening) repeats. Both
baselines capture over 80% of the best profit in September, but only about a third in November.

Profit share by month:

| Model | Sep | Oct | Nov | Dec |
|-------|----:|----:|----:|----:|
| `naive_day` | 83% | 71% | 38% | 50% |
| `naive_week` | 91% | 68% | 27% | 51% |
| `lightgbm` | 93% | 74% | 61% | 53% |
| `chronos2` | 94% | 83% | 62% | 70% |
| `chronos2_cov` | 94% | 81% | 65% | 73% |

LightGBM earns 2,240 EUR more than the best baseline, mostly in November (61% of the best profit,
against 38%). Without the load forecast it loses 2 points, and without the weather about 1. Over
92 days the load gain is probably real, but the weather gain could be luck. December is hard for
every model: prices averaged 357 EUR/MWh, far above anything in the history.

Chronos-2 with load and weather earns about 1,660 EUR more than LightGBM, without any training on
our data. The gain is mostly in October and December (in December, 73% of the best profit against
53%). A possible reason: it rescales its input to the recent price level, so the December
jump hurts it less. Load and weather add only 0.8 points to Chronos-2, which could be luck.
Chronos-2 came out in October 2025, before the test period, so it cannot have seen these prices.

`chronos2_cov` runs live because it earns the most, both on the test period and on the 3 months
before it.

## Production risks

What could go wrong:

- **The daily job does not start.** GitHub can start scheduled jobs late or skip them. This happened:
  the first scheduled runs, on 13 Dec at 09:15 and 10:15 UTC, never started. There is a backup run
  at 10:20 UTC, and the job can be started by hand.
- **Data is missing or late.** The job depends on two free services, Energy-Charts and Open-Meteo.
  If up to 2 hours of the load forecast are missing, the hour before is used. If more is missing,
  the job stops and the page keeps the last forecast.
- **Prices jump to a new level.** In December 2026 prices averaged 357 EUR/MWh, far above the
  history, and every model did worse.

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ro_price_forecast.fetch     # download history into data/raw/
.venv/bin/python -m pytest                      # run the tests
.venv/bin/python -m ro_price_forecast.backtest  # backtest the models, results in data/backtest/
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`. The full backtest takes about
8 minutes, because LightGBM is retrained for every test day. To run one model only, add
`--models lightgbm`.

Chronos-2 needs PyTorch, so it runs on GitHub Actions ([chronos2.yml](.github/workflows/chronos2.yml),
on CPU, about 20 minutes). The job downloads the data itself, forecasts the test period and the
3 months before it, and uploads only the forecasts. Then, locally:

```bash
gh workflow run chronos2.yml -f end=2026-12-12               # start the job on GitHub
gh run list --workflow chronos2.yml --limit 1                # its run id, once it has finished
gh run download <run id> -n chronos2-forecasts -D data/chronos
.venv/bin/python -m ro_price_forecast.backtest --end 2026-09-10 --models naive_day \
  --forecasts chronos2=data/chronos/chronos2.parquet chronos2_cov=data/chronos/chronos2_cov.parquet
.venv/bin/python -m ro_price_forecast.backtest --end 2026-12-12 --models naive_day naive_week lightgbm \
  --forecasts chronos2=data/chronos/chronos2.parquet chronos2_cov=data/chronos/chronos2_cov.parquet
```

The first backtest scores the 3 months before the test period (used to choose the version), the
second the test period. On a machine with PyTorch, the forecasts can also be made directly:
`pip install -r requirements-chronos.txt`, then `python -m ro_price_forecast.chronos_forecasts --end 2026-12-12`.

The live forecast runs by itself on GitHub Actions ([live.yml](.github/workflows/live.yml)), and can
also be started by hand. Locally, without PyTorch, the same pipeline runs with another model:

```bash
gh workflow run live.yml                                     # run the live job now (Chronos-2)
.venv/bin/python -m ro_price_forecast.live --model lightgbm  # tomorrow and the last 7 days, in data/live/forecast.json
```

Add `--previous <URL or file>` to keep the days of an earlier `forecast.json`, as the live job does.
The page ([site/index.html](site/index.html)) reads `forecast.json` from its own folder.

## Repository layout

```
ro_price_forecast/        Python package
  config.py               constants: URLs, locations, paths, forecast time
  fetch.py                downloads raw data into data/raw/ (git-ignored)
  dataset.py              market days, and the data known when a forecast is made
  features.py             model inputs for each hour, as known the morning before
  battery.py              best charge/discharge plan for a day, and its profit
  metrics.py              scores: profit share, profit, MAE, RMSE
  backtest.py             forecasts and scores each test day
  chronos_forecasts.py    Chronos-2 forecasts for the backtest days (needs PyTorch)
  live.py                 the daily live forecast, battery plans and daily scores, written as JSON
  models/                 forecasting models
    baselines.py          naive baselines: same hour on an earlier day
    gbm.py                LightGBM model
    chronos.py            Chronos-2 model
site/index.html           the live forecast page (GitHub Pages)
tests/                    tests (pytest)
.github/workflows/
  chronos2.yml            runs Chronos-2 on GitHub Actions, started by hand
  live.yml                the daily live forecast, published on GitHub Pages
requirements.txt          libraries for everything except Chronos-2
requirements-chronos.txt  extra libraries for Chronos-2
DECISIONS.md              log of the human decisions taken along the way
```

## Author

| GitHub handle | Name |
|---------------|------|
| Alex7342      | Borgovan Alexandru |
