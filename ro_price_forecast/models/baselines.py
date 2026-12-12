"""Naive baselines: repeat the prices of an earlier market day."""
import pandas as pd

from .. import config
from ..dataset import InfoSet


def clock_hour(hours: pd.DatetimeIndex) -> pd.Index:
    """Clock hour (0-23) of each UTC hour, in market time."""
    return hours.tz_convert(config.MARKET_TZ).hour


class SameHour:
    """Repeat the prices at the same clock hours `lag_days` market days earlier.

    On daylight-saving days, a repeated hour is averaged and a skipped hour is filled
    with the mean of the hours around it.
    """

    def __init__(self, lag_days: int):
        self.lag = pd.Timedelta(days=lag_days)

    def predict(self, info: InfoSet) -> pd.Series:
        price = info.data["price"]
        source = price[info.day == info.target_day - self.lag].dropna()
        if source.empty:  # the day is missing at the source (21 Nov 2026): go back once more
            source = price[info.day == info.target_day - 2 * self.lag].dropna()

        by_clock = source.groupby(clock_hour(source.index)).mean()
        by_clock = by_clock.reindex(range(24)).interpolate(limit_direction="both")
        return pd.Series(by_clock.loc[clock_hour(info.target_hours)].to_numpy(), index=info.target_hours)
