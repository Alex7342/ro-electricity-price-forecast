"""Scores: the battery result of each day, and totals over the test period.

The battery plan is chosen on the forecast and paid at the actual prices. The perfect-foresight
profit applies the same rule to the actual prices. The main metric is

    profit share = total realised profit / total perfect-foresight profit
"""
import numpy as np
import pandas as pd

from . import config
from .battery import best_plan


def score_day(forecast: pd.Series, actual: pd.Series) -> dict:
    """Battery result for one market day. Both series are indexed by the day's UTC hours."""
    plan = best_plan(forecast.to_numpy())
    prices = actual.to_numpy()
    clock = actual.index.tz_convert(config.TZ).strftime("%H:%M")  # Romanian time
    return {
        "charge": "" if plan.idle else clock[plan.charge],
        "discharge": "" if plan.idle else clock[plan.discharge],
        "profit": plan.profit(prices),
        "perfect_profit": best_plan(prices).profit(prices),
    }


def summarise(days: pd.DataFrame, hourly: pd.DataFrame) -> dict:
    """Totals over the test period, from the score_day rows and the hourly forecasts."""
    error = hourly["forecast"] - hourly["actual"]
    return {
        "days": len(days),
        "profit_share": days["profit"].sum() / days["perfect_profit"].sum(),
        "profit_eur": days["profit"].sum(),
        "perfect_profit_eur": days["perfect_profit"].sum(),
        "mae": error.abs().mean(),
        "rmse": np.sqrt((error**2).mean()),
    }
