"""Forecasting models.

A model has a `predict(info)` method. `info` is a dataset.InfoSet: the data known when the
forecast is made. `predict` returns the hourly price forecast for info.target_day, as a pd.Series
indexed by info.target_hours (UTC). A model may train itself on info.data inside `predict`:
it holds nothing from after the forecast time.

Chronos-2 (chronos.py) is not listed in MODELS: it needs PyTorch, so it runs on GitHub Actions
(chronos_forecasts.py) and its saved forecasts are scored with backtest.py --forecasts.
"""
from .baselines import SameHour
from .gbm import LightGBM

MODELS = {
    "naive_day": SameHour(lag_days=1),   # same hour, previous day
    "naive_week": SameHour(lag_days=7),  # same hour, one week earlier
    "lightgbm": LightGBM(),  # calendar, recent prices, load forecast and weather
    "lightgbm_no_weather": LightGBM(drop=("weather",)),
    "lightgbm_no_load": LightGBM(drop=("load",)),
}
