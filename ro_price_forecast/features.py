"""Model inputs: one row per hour, as known at 09:00 UTC on the day before its market day.

For an hour of market day T, the row holds:
    calendar   clock hour, weekday, weekend, Romanian public holiday
    prices     price at the same hour on T-1 and on T-7; mean, min and max price of T-1
    load       load forecast for the hour; mean and max load forecast of day T
    weather    forecasts for the hour: mean temperature, wind at Dobrogea,
               solar radiation at Craiova, mean cloud cover

Prices of day T and the solar and wind forecasts for day T come out after 09:00 UTC, so they are
never used. If a day has no prices (21 Nov 2026), the last day before it with prices stands in.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from .dataset import clock_hour, market_day

GROUPS = {
    "calendar": ["hour", "weekday", "weekend", "holiday"],
    "prices": ["price_d1", "price_d7", "price_d1_mean", "price_d1_min", "price_d1_max"],
    "load": ["load", "load_day_mean", "load_day_max"],
    "weather": ["temperature", "wind_dobrogea", "solar_craiova", "cloud_cover"],
}


def build(data: pd.DataFrame, day: pd.DatetimeIndex) -> pd.DataFrame:
    """Inputs for every hour of `data` (hourly, UTC). `day` is the market day of each row."""
    hour = clock_hour(data.index)
    days = pd.date_range(day.min(), day.max(), freq="D")  # every market day, none skipped
    row_day = days.get_indexer(day)  # position of each row's market day in `days`

    # Calendar
    ro_holidays = holidays.country_holidays("RO", years=range(days[0].year, days[-1].year + 1))
    is_holiday = np.array([d in ro_holidays for d in days])

    # Prices as a (market day x clock hour) table. Daylight-saving days: a repeated hour is
    # averaged, a skipped one filled from its neighbours. A day without prices takes the day before.
    table = data["price"].groupby([day, hour]).mean().unstack().reindex(index=days, columns=range(24))
    table = table.interpolate(axis=1, limit_direction="both").ffill()
    d1 = table.shift(1)  # row T: prices of day T-1
    d7 = table.shift(7)  # row T: prices of day T-7
    at_hour = hour.to_numpy()

    # Solar radiation is stamped at the end of the hour it covers, so take the next stamp.
    # The last hour of a market day is at night: no sun.
    radiation = data["shortwave_radiation__craiova"]
    next_stamp = data.index + pd.Timedelta(hours=1)
    solar = radiation.reindex(next_stamp).to_numpy(copy=True)
    solar[market_day(next_stamp) != day] = 0.0

    load = data["load_fc"].groupby(day)
    return pd.DataFrame(
        {
            "hour": at_hour,
            "weekday": day.day_of_week,
            "weekend": day.day_of_week >= 5,
            "holiday": is_holiday[row_day],
            "price_d1": d1.to_numpy()[row_day, at_hour],
            "price_d7": d7.to_numpy()[row_day, at_hour],
            "price_d1_mean": d1.mean(axis=1).to_numpy()[row_day],
            "price_d1_min": d1.min(axis=1).to_numpy()[row_day],
            "price_d1_max": d1.max(axis=1).to_numpy()[row_day],
            "load": data["load_fc"],
            "load_day_mean": load.transform("mean"),
            "load_day_max": load.transform("max"),
            "temperature": data.filter(like="temperature_2m__").mean(axis=1),
            "wind_dobrogea": data["wind_speed_100m__dobrogea"],
            "solar_craiova": solar,
            "cloud_cover": data.filter(like="cloud_cover__").mean(axis=1),
        },
        index=data.index,
    ).astype(float)
