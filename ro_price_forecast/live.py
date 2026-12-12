"""The daily live forecast: tomorrow's hourly prices and the battery plan, written as a small JSON file.

It runs every morning on GitHub Actions. It downloads the last 400 days of data, forecasts the next
market day with only what is known that morning (the same rules as the backtest), and picks the
battery's charge and discharge hours. The weather for the last days comes from the live forecast.

Only the forecast is written, never the downloaded data: that is not ours to publish.

Usage:
    python -m ro_price_forecast.live                    # Chronos-2 with load and weather (needs PyTorch)
    python -m ro_price_forecast.live --model lightgbm   # another model, e.g. to test on a Mac
    python -m ro_price_forecast.live --day 2026-12-13   # another market day (default: tomorrow)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import battery, config, fetch
from .dataset import Dataset, InfoSet
from .models import MODELS
from .models.chronos import Chronos2

LIVE_MODELS = MODELS | {"chronos2": Chronos2(), "chronos2_cov": Chronos2(covariates=True)}
HISTORY_DAYS = 400  # Chronos-2 reads the last 8,192 hours (about 341 days)
MAX_FILLED_LOAD_HOURS = 2


def download(day: pd.Timestamp) -> pd.DataFrame:
    """All series from HISTORY_DAYS before market day `day` to its end, in memory only."""
    start = (day - pd.Timedelta(days=HISTORY_DAYS)).date()
    end = (day + pd.Timedelta(days=1)).date()  # Romanian days: the market day's last hour is on the next one
    series = [fetch.fetch_price(start, end)]
    series += [fetch.fetch_ec_forecast(kind, name, start, end) for name, kind in config.EC_FORECASTS.items()]
    weather = fetch.fetch_weather_live().combine_first(fetch.fetch_weather_history(start, end))  # live forecast wins
    return pd.concat([*series, weather], axis=1, sort=True)


def check_inputs(info: InfoSet) -> list[str]:
    """Stop if tomorrow's weather or load forecast is missing. Up to 2 missing load hours take
    the hour before (the market day's last hour is published with the next calendar day).
    Returns notes for the page."""
    hours = info.target_hours
    if info.data.filter(like="__").reindex(hours).isna().any().any():
        raise RuntimeError(f"The weather forecast for {info.target_day.date()} is incomplete")
    load = info.data["load_fc"].reindex(hours)
    missing = hours[load.isna()]
    if len(missing) > MAX_FILLED_LOAD_HOURS:
        raise RuntimeError(f"The load forecast for {info.target_day.date()} is not out yet ({len(missing)} hours missing)")
    if len(missing) == 0:
        return []
    info.data.loc[missing, "load_fc"] = info.data["load_fc"].ffill().loc[missing]
    clock = ", ".join(f"{t:%H:%M}–{t + pd.Timedelta(hours=1):%H:%M}" for t in missing.tz_convert(config.TZ))
    return [f"No load forecast yet for {clock}, so the hour before was used."]


def result(info: InfoSet, forecast: pd.Series, model: str, made_at: pd.Timestamp, notes: list[str]) -> dict:
    """What the page shows: each hour (Romanian time) with its forecast price and battery action."""
    plan = battery.best_plan(forecast.to_numpy())
    action = [None] * len(forecast)
    if not plan.idle:
        for i in range(battery.BLOCK_HOURS):
            action[plan.charge + i] = "charge"
            action[plan.discharge + i] = "discharge"
    return {
        "market_day": info.target_day.date().isoformat(),
        "made_at": made_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "forecast_profit_eur": round(plan.profit(forecast.to_numpy()), 1),  # if the forecast were exact
        "notes": notes,
        "hours": [
            {"start": t.isoformat(), "price": round(float(p), 1), "action": a}
            for t, p, a in zip(forecast.index.tz_convert(config.TZ), forecast, action, strict=True)
        ],
    }


def main() -> None:
    made_at = pd.Timestamp.now(tz="UTC")
    tomorrow = made_at.tz_localize(None).normalize() + pd.Timedelta(days=1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(LIVE_MODELS), default="chronos2_cov")
    ap.add_argument("--day", type=pd.Timestamp, default=tomorrow, help="market day, YYYY-MM-DD (default: tomorrow)")
    ap.add_argument("--out", type=Path, default=config.DATA_LIVE / "forecast.json")
    args = ap.parse_args()

    print(f"Market day {args.day.date()}, model {args.model}. Downloading data ...", flush=True)
    info = Dataset(download(args.day)).info_set(args.day)
    notes = check_inputs(info)
    forecast = LIVE_MODELS[args.model].predict(info).reindex(info.target_hours)
    if forecast.isna().any():
        raise RuntimeError("The model gave no forecast for some hours")

    out = result(info, forecast, args.model, made_at, notes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    plan = {a: h["start"][11:16] for h in reversed(out["hours"]) if (a := h["action"])}  # first hour of each block
    print(f"Plan: {plan or 'idle'}, profit if the forecast were exact {out['forecast_profit_eur']} EUR", *notes, sep="\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
