"""Download raw data into data/raw/ as hourly, UTC-indexed parquet files.

Files written (each one is merged with what is already on disk, new values win):
    price.parquet       day-ahead price for Romania, EUR/MWh
    load_fc.parquet     day-ahead load forecast, MW
    solar_fc.parquet    day-ahead solar generation forecast, MW
    wind_fc.parquet     day-ahead onshore wind generation forecast, MW
    weather_fc.parquet  archived weather forecasts, one column per variable and location

Usage:
    python -m ro_price_forecast.fetch                     # full history up to tomorrow
    python -m ro_price_forecast.fetch --start 2026-12-01  # refresh recent days only
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from collections.abc import Iterator

import pandas as pd
import requests

from . import config

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "ro-price-forecast (student course project)"


def _get(url: str, params: dict, tries: int = 4) -> dict | list:
    """GET a JSON endpoint, retrying on network errors, 429 and 5xx."""
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == tries - 1:
                raise
        else:
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == tries - 1:
                    r.raise_for_status()
            else:
                r.raise_for_status()
                return r.json()
        time.sleep(5 * 2**attempt)
    raise RuntimeError("unreachable")


def _chunks(start: dt.date, end: dt.date, days: int = 365) -> Iterator[tuple[dt.date, dt.date]]:
    """Split [start, end] (inclusive) into consecutive ranges of at most `days` days."""
    cur = start
    while cur <= end:
        stop = min(cur + dt.timedelta(days=days - 1), end)
        yield cur, stop
        cur = stop + dt.timedelta(days=1)


def _to_hourly(unix_seconds: list[int], values: list, name: str) -> pd.Series:
    """Turn an Energy-Charts (timestamps, values) pair into an hourly mean series in UTC."""
    idx = pd.to_datetime(unix_seconds, unit="s", utc=True)
    s = pd.Series(values, index=idx, name=name, dtype="float64")
    s = s[~s.index.duplicated(keep="last")]
    return s.resample("1h").mean()


def fetch_price(start: dt.date, end: dt.date) -> pd.Series:
    parts = []
    for a, b in _chunks(start, end):
        j = _get(f"{config.ENERGY_CHARTS}/price", {"bzn": "RO", "start": a.isoformat(), "end": b.isoformat()})
        parts.append(_to_hourly(j["unix_seconds"], j["price"], "price"))
    return pd.concat(parts).groupby(level=0).mean()


def fetch_ec_forecast(production_type: str, name: str, start: dt.date, end: dt.date) -> pd.Series:
    parts = []
    for a, b in _chunks(start, end):
        j = _get(
            f"{config.ENERGY_CHARTS}/public_power_forecast",
            {
                "country": "ro",
                "production_type": production_type,
                "forecast_type": "day-ahead",
                "start": a.isoformat(),
                "end": b.isoformat(),
            },
        )
        parts.append(_to_hourly(j["unix_seconds"], j["forecast_values"], name))
    return pd.concat(parts).groupby(level=0).mean()


def _weather_frame(payload: dict | list) -> pd.DataFrame:
    """Open-Meteo multi-location response -> wide frame with columns '<var>__<location>'."""
    payload = payload if isinstance(payload, list) else [payload]
    frames = []
    for loc_name, loc in zip(config.LOCATIONS, payload, strict=True):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"]).tz_localize("UTC")
        frames.append(pd.DataFrame({f"{v}__{loc_name}": h[v] for v in config.WEATHER_VARS}, index=idx))
    return pd.concat(frames, axis=1).astype("float64")


def _weather_params() -> dict:
    lats = ",".join(str(lat) for lat, _ in config.LOCATIONS.values())
    lons = ",".join(str(lon) for _, lon in config.LOCATIONS.values())
    return {"latitude": lats, "longitude": lons, "hourly": ",".join(config.WEATHER_VARS), "timezone": "UTC"}


def fetch_weather_history(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Archived forecasts. Dates are UTC days, so pad by one day to cover Romanian local days."""
    parts = []
    for a, b in _chunks(start - dt.timedelta(days=1), end + dt.timedelta(days=1)):
        params = _weather_params() | {"start_date": a.isoformat(), "end_date": b.isoformat()}
        parts.append(_weather_frame(_get(config.OPEN_METEO_HISTORY, params)))
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="last")]


def fetch_weather_live(past_days: int = 2, forecast_days: int = 3) -> pd.DataFrame:
    """The current weather forecast, as used by the daily forecasting job."""
    params = _weather_params() | {"past_days": past_days, "forecast_days": forecast_days}
    return _weather_frame(_get(config.OPEN_METEO_LIVE, params))


def save(data: pd.Series | pd.DataFrame, name: str) -> pd.DataFrame:
    """Write data/raw/<name>.parquet, merging with any existing file (new values win)."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = config.DATA_RAW / f"{name}.parquet"
    new = data.to_frame() if isinstance(data, pd.Series) else data
    if path.exists():
        new = new.combine_first(pd.read_parquet(path))
    new = new.sort_index()
    new.to_parquet(path)
    return new


def main() -> None:
    today = pd.Timestamp.now(tz=config.TZ).date()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date.fromisoformat(config.HISTORY_START))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=today + dt.timedelta(days=1))
    args = ap.parse_args()

    print(f"Fetching {args.start} -> {args.end} (Romanian local days)")
    print("  price ...", flush=True)
    save(fetch_price(args.start, args.end), "price")
    for name, production_type in config.EC_FORECASTS.items():
        print(f"  {name} ...", flush=True)
        save(fetch_ec_forecast(production_type, name, args.start, args.end), name)
    print("  weather_fc ...", flush=True)
    save(fetch_weather_history(args.start, args.end), "weather_fc")
    print(f"Done. Files in {config.DATA_RAW}")


if __name__ == "__main__":
    main()
