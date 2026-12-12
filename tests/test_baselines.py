import pandas as pd
import pytest

from ro_price_forecast.models import MODELS
from ro_price_forecast.models.baselines import clock_hour


def by_clock(prices: pd.Series) -> pd.Series:
    """Prices keyed by clock hour (a repeated hour appears twice)."""
    return pd.Series(prices.to_numpy(), index=clock_hour(prices.index))


def test_dst_days(toy):
    def naive_day(target):
        return by_clock(MODELS["naive_day"].predict(toy.info_set(target)))

    assert len(naive_day("2026-03-29")) == 23
    assert len(naive_day("2026-10-25")) == 25
    # Day after a 23-hour day: the skipped hour is the mean of the hours around it.
    before = by_clock(toy.actual("2026-03-29"))
    assert naive_day("2026-03-30")[2] == pytest.approx((before[1] + before[3]) / 2)
    # Day after a 25-hour day: the repeated hour is averaged.
    assert naive_day("2026-10-26")[2] == pytest.approx(by_clock(toy.actual("2026-10-25"))[2].mean())
