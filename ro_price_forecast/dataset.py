"""Hourly dataset, market days, and what is known when a forecast is made.

A market day is a CET/CEST calendar day: 01:00 to 01:00 Romanian time. It has 24 hours,
or 23 / 25 on daylight-saving days.

The forecast for market day T is made the day before, at 09:00 UTC (config.ISSUE_HOUR_UTC).
Everything before day T is known then. For day T itself:
    load_fc, weather      known (the load forecast is out by 10:00 CET)
    price                 not known (the auction results come out around 12:45 CET)
    solar_fc, wind_fc     not known (they come out by 18:00 CET)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SERIES = ["price", "load_fc", "solar_fc", "wind_fc", "weather_fc"]
NOT_KNOWN_FOR_TARGET_DAY = ["price", "solar_fc", "wind_fc"]


def market_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The market day of each UTC hour, as a naive midnight timestamp."""
    return index.tz_convert(config.MARKET_TZ).tz_localize(None).normalize()


def clock_hour(hours: pd.DatetimeIndex) -> pd.Index:
    """Clock hour (0-23) of each UTC hour, in market time."""
    return hours.tz_convert(config.MARKET_TZ).hour


def day_hours(day) -> pd.DatetimeIndex:
    """UTC start of each hour of a market day (23, 24 or 25 hours)."""
    start = pd.Timestamp(day).tz_localize(config.MARKET_TZ)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(config.MARKET_TZ)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


@dataclass
class InfoSet:
    """Everything known when the forecast for `target_day` is made."""

    target_day: pd.Timestamp        # market day to forecast (naive midnight)
    target_hours: pd.DatetimeIndex  # UTC start of each hour to forecast
    data: pd.DataFrame              # hourly rows up to the end of target_day; NaN where not known
    day: pd.DatetimeIndex           # market day of each row of `data`


class Dataset:
    """All raw series on one hourly UTC index."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.sort_index()
        self.day = market_day(self.frame.index)

    @classmethod
    def load(cls, raw_dir: Path = config.DATA_RAW) -> Dataset:
        return cls(pd.concat([pd.read_parquet(raw_dir / f"{name}.parquet") for name in SERIES], axis=1))

    def actual(self, day) -> pd.Series:
        """Actual prices of a market day, indexed by UTC hour (NaN where missing)."""
        return self.frame["price"].reindex(day_hours(day))

    def complete_days(self) -> pd.DatetimeIndex:
        """Market days with an actual price for every hour."""
        known = self.frame["price"].notna().groupby(self.day).sum()
        return pd.DatetimeIndex([d for d, n in known.items() if n == len(day_hours(d))])

    def info_set(self, target_day) -> InfoSet:
        """The data as it was when the forecast for `target_day` was made."""
        target_day = pd.Timestamp(target_day)
        rows = self.day <= target_day
        data = self.frame[rows].copy()
        day = self.day[rows]
        data.loc[day == target_day, NOT_KNOWN_FOR_TARGET_DAY] = np.nan
        return InfoSet(target_day, day_hours(target_day), data, day)
