"""Backtest: forecast each test day with only the data known that morning, then score it.

Usage:
    python -m ro_price_forecast.backtest                     # all models in models.MODELS
    python -m ro_price_forecast.backtest --models naive_day  # only some of them
    python -m ro_price_forecast.backtest --forecasts chronos2=path/to/forecasts.parquet
    python -m ro_price_forecast.backtest --end 2026-12-12    # fix the last test day

--forecasts scores forecasts made elsewhere (e.g. Chronos-2 on Colab): a parquet file with a UTC
time index and a 'forecast' column, like the <model>_forecasts.parquet files written here.

Results go to data/backtest/ (git-ignored):
    <model>_days.csv            one row per test day: battery plan and profit
    <model>_forecasts.parquet   hourly forecast and actual price
    summary.csv                 one row per model
"""
import argparse

import pandas as pd

from . import config
from .dataset import Dataset
from .metrics import score_day, summarise
from .models import MODELS

TEST_DAYS = 92  # about 3 months


class FileModel:
    """Forecasts made elsewhere. They must only use data known when each forecast was made."""

    def __init__(self, path):
        self.forecasts = pd.read_parquet(path)["forecast"]

    def predict(self, info):
        return self.forecasts.reindex(info.target_hours)


def backtest_days(dataset: Dataset, n: int = TEST_DAYS, end=None) -> pd.DatetimeIndex:
    """The last `n` market days with complete actual prices, up to `end`."""
    days = dataset.complete_days()
    if end is not None:
        days = days[days <= pd.Timestamp(end)]
    return days[-n:]


def run(model, dataset: Dataset, days) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast and score each day. Returns one row per day, and the hourly forecasts."""
    rows, hourly = [], []
    for day in days:
        info = dataset.info_set(day)
        forecast = model.predict(info).reindex(info.target_hours)
        if forecast.isna().any():
            raise ValueError(f"No forecast for some hours of {day.date()}")
        actual = dataset.actual(day)
        rows.append({"day": day.date(), **score_day(forecast, actual)})
        hourly.append(pd.DataFrame({"forecast": forecast, "actual": actual}))
    return pd.DataFrame(rows), pd.concat(hourly).rename_axis("time")


def table(summary: pd.DataFrame) -> str:
    """Results as a Markdown table, ready for the README."""
    lines = ["| Model | Profit share | Profit (EUR) | MAE | RMSE |", "|---|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.model} | {r.profit_share:.1%} | {r.profit_eur:,.0f} | {r.mae:.1f} | {r.rmse:.1f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--forecasts", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--end", help="last test day, YYYY-MM-DD (default: the last day with all prices)")
    args = ap.parse_args()

    models = {name: MODELS[name] for name in args.models}
    for item in args.forecasts:
        name, path = item.split("=", 1)
        models[name] = FileModel(path)

    dataset = Dataset.load()
    days = backtest_days(dataset, end=args.end)
    print(f"Test period: {days[0].date()} to {days[-1].date()} ({len(days)} days)")

    out = config.DATA_BACKTEST
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, model in models.items():
        per_day, hourly = run(model, dataset, days)
        per_day.to_csv(out / f"{name}_days.csv", index=False)
        hourly.to_parquet(out / f"{name}_forecasts.parquet")
        summary.append({"model": name, **summarise(per_day, hourly)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.csv", index=False)
    print(table(summary))


if __name__ == "__main__":
    main()
