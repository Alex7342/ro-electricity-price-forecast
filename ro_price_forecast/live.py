"""The daily live forecast: tomorrow's hourly prices and the battery plan, plus the last 7 days.

It runs every morning on GitHub Actions. It downloads the last 400 days of data, forecasts the next
market day with only what is known that morning (the same rules as the backtest), and picks the
battery's charge and discharge hours. The weather for the last days comes from the live forecast.

The page also shows the last 7 market days. A day that was already published keeps the forecast it
was published with (read back with --previous). A day that never had one is forecast afterwards
("backfilled"), the backtest way: with only the data known that morning. Once a day's real prices
are out, it gets a score: the share of the best possible profit that its battery plan earned.

Only forecasts and scores are written, never the downloaded data: that is not ours to publish.

Usage:
    python -m ro_price_forecast.live                    # Chronos-2 with load and weather (needs PyTorch)
    python -m ro_price_forecast.live --model lightgbm   # another model, e.g. to test on a Mac
    python -m ro_price_forecast.live --day 2026-12-13   # another market day (default: tomorrow)
    python -m ro_price_forecast.live --previous https://alex7342.github.io/ro-electricity-price-forecast/forecast.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import battery, config, fetch
from .dataset import Dataset, InfoSet
from .models import MODELS
from .models.chronos import Chronos2

LIVE_MODELS = MODELS | {"chronos2": Chronos2(), "chronos2_cov": Chronos2(covariates=True)}
HISTORY_DAYS = 400  # Chronos-2 reads the last 8,192 hours (about 341 days)
MAX_FILLED_LOAD_HOURS = 2
PAST_DAYS = 7  # market days shown before tomorrow


def download(day: pd.Timestamp) -> pd.DataFrame:
    """All series from HISTORY_DAYS before market day `day` to its end, in memory only."""
    start = (day - pd.Timedelta(days=HISTORY_DAYS)).date()
    end = (day + pd.Timedelta(days=1)).date()  # Romanian days: the market day's last hour is on the next one
    series = [fetch.fetch_price(start, end)]
    series += [fetch.fetch_ec_forecast(kind, name, start, end) for name, kind in config.EC_FORECASTS.items()]
    weather = fetch.fetch_weather_live().combine_first(fetch.fetch_weather_history(start, end))  # live forecast wins
    return pd.concat([*series, weather], axis=1, sort=True)


def previous_days(source: str | None) -> dict[str, dict]:
    """The days already published, by market day. No file yet means a first run. Any other error
    stops the job, so that published forecasts are never replaced by backfilled ones."""
    if not source:
        return {}
    if source.startswith("http"):
        r = fetch.SESSION.get(source, params={"t": int(time.time())}, timeout=60)  # t: skip cached copies
        if r.status_code == 404:
            return {}
        r.raise_for_status()
        data = r.json()
    else:
        path = Path(source)
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
    return {d["market_day"]: d for d in data.get("days", [data])}  # the first version held one day


def check_inputs(info: InfoSet) -> list[str]:
    """Stop if the day's weather or load forecast is missing. Up to 2 missing load hours take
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


def result(info: InfoSet, forecast: pd.Series, model: str, made_at: pd.Timestamp, notes: list[str],
           backfilled: bool) -> dict:
    """What the page shows for a day: each hour (Romanian time) with its forecast price and battery action."""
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
        "backfilled": backfilled,  # forecast afterwards, with only the data known that morning
        "forecast_profit_eur": round(plan.profit(forecast.to_numpy()), 1),  # if the forecast were exact
        "notes": notes,
        "hours": [
            {"start": t.isoformat(), "price": round(float(p), 1), "action": a}
            for t, p, a in zip(forecast.index.tz_convert(config.TZ), forecast, action, strict=True)
        ],
    }


def forecast_day(dataset: Dataset, day: pd.Timestamp, model: str, made_at: pd.Timestamp, backfilled: bool) -> dict:
    info = dataset.info_set(day)
    notes = check_inputs(info)
    forecast = LIVE_MODELS[model].predict(info).reindex(info.target_hours)
    if forecast.isna().any():
        raise RuntimeError(f"The model gave no forecast for some hours of {day.date()}")
    return result(info, forecast, model, made_at, notes, backfilled)


def score(day: dict, dataset: Dataset) -> float | None:
    """Share of the best possible profit that the day's published plan earned at the real prices.
    None until all of the day's prices are out. Only this one number is published, never the prices."""
    actual = dataset.actual(pd.Timestamp(day["market_day"])).to_numpy()
    if len(actual) != len(day["hours"]) or np.isnan(actual).any():
        return None
    actions = [h["action"] for h in day["hours"]]
    plan = battery.Plan(actions.index("charge"), actions.index("discharge")) if "charge" in actions else battery.Plan()
    best = battery.best_plan(actual).profit(actual)
    return round(plan.profit(actual) / best, 3) if best > 0 else None


def main() -> None:
    made_at = pd.Timestamp.now(tz="UTC")
    tomorrow = made_at.tz_localize(None).normalize() + pd.Timedelta(days=1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(LIVE_MODELS), default="chronos2_cov")
    ap.add_argument("--day", type=pd.Timestamp, default=tomorrow, help="market day, YYYY-MM-DD (default: tomorrow)")
    ap.add_argument("--previous", help="the forecast.json published before (URL or path), to keep its days")
    ap.add_argument("--out", type=Path, default=config.DATA_LIVE / "forecast.json")
    args = ap.parse_args()

    print(f"Market day {args.day.date()}, model {args.model}. Downloading data ...", flush=True)
    published = previous_days(args.previous)
    dataset = Dataset(download(args.day))
    days = []
    for back in range(PAST_DAYS + 1):  # tomorrow first, then the 7 days before it
        day = args.day - pd.Timedelta(days=back)
        entry, how = published.get(day.date().isoformat()), "kept as published"
        if entry is None:
            entry = forecast_day(dataset, day, args.model, made_at, backfilled=back > 0)
            how = "backfilled" if back else "new"
        entry.setdefault("backfilled", False)
        entry["score"] = score(entry, dataset)
        days.append(entry)
        plan = {h["action"]: h["start"][11:16] for h in reversed(entry["hours"]) if h["action"]}
        print(f"  {entry['market_day']}: {how}, {entry['model']}, plan {plan or 'idle'}, score {entry['score']}", *entry["notes"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"days": days}, indent=1))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
