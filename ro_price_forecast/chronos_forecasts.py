"""Chronos-2 forecasts for the backtest days, saved so that backtest.py can score them.

Chronos-2 needs PyTorch, which this project's Mac cannot install, so this runs on GitHub Actions
(.github/workflows/chronos2.yml). It forecasts the 92 test days and the 92 days before them (used
to choose between the two versions). One file per version, in data/chronos/:
    chronos2.parquet       prices only
    chronos2_cov.parquet   prices, load forecast and weather
Each file holds only the hourly forecasts (UTC time index, 'forecast' column), never the raw data.

Usage:
    python -m ro_price_forecast.chronos_forecasts --end 2026-12-12
"""
import argparse
import time

import pandas as pd

from . import config
from .backtest import TEST_DAYS, backtest_days
from .dataset import Dataset
from .models.chronos import Chronos2

VERSIONS = {"chronos2": Chronos2(covariates=False), "chronos2_cov": Chronos2(covariates=True)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", help="last test day, YYYY-MM-DD (default: the last day with all prices)")
    args = ap.parse_args()

    dataset = Dataset.load()
    days = backtest_days(dataset, n=2 * TEST_DAYS, end=args.end)  # 3 months before the test period, then the test period
    print(f"Forecasting {days[0].date()} to {days[-1].date()} ({len(days)} days)", flush=True)

    config.DATA_CHRONOS.mkdir(parents=True, exist_ok=True)
    for name, model in VERSIONS.items():
        start = time.time()
        forecasts = []
        for i, day in enumerate(days, 1):
            forecasts.append(model.predict(dataset.info_set(day)))
            if i % 20 == 0 or i == len(days):
                print(f"  {name}: {i}/{len(days)} days, {time.time() - start:.0f} s", flush=True)
        path = config.DATA_CHRONOS / f"{name}.parquet"
        pd.concat(forecasts).rename_axis("time").to_frame("forecast").to_parquet(path)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
