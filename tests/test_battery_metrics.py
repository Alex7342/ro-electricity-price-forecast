import pandas as pd
import pytest

from ro_price_forecast.battery import Plan, best_plan
from ro_price_forecast.dataset import day_hours
from ro_price_forecast.metrics import score_day


def test_charge_comes_before_discharge():
    # Selling at 200 first and buying at 20 later would pay more, but is not allowed.
    prices = [200, 200, 10, 10, 30, 30]
    plan = best_plan(prices)
    assert plan == Plan(charge=2, discharge=4)
    assert plan.profit(prices) == pytest.approx(0.85 * 60 - 20)


@pytest.mark.parametrize(
    "prices",
    [
        [60, 50, 40, 30, 20, 10],  # prices only fall
        [100, 100, 115, 115],  # spread too small for the 15% loss: 0.85 * 230 < 200
        [0, 100] * 6,  # cheap and expensive hours alternate, so every 2-hour block costs the same
    ],
)
def test_idle_when_no_profit(prices):
    assert best_plan(prices).idle


def test_plan_paid_at_actual_prices():
    forecast = pd.Series([10, 10, 50, 50], index=day_hours("2026-07-10")[:4])
    actual = pd.Series([50, 50, 10, 10], index=forecast.index)
    s = score_day(forecast, actual)
    assert s["profit"] == pytest.approx(0.85 * 20 - 100)  # a loss
    assert s["perfect_profit"] == 0  # perfect foresight stays idle
