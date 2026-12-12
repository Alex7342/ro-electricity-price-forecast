"""Project-wide constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_BACKTEST = ROOT / "data" / "backtest"
DATA_CHRONOS = ROOT / "data" / "chronos"  # Chronos-2 forecasts made on GitHub Actions
DATA_LIVE = ROOT / "data" / "live"  # the daily live forecast (live.py)

# Market and client time zone. All stored data is indexed in UTC.
TZ = "Europe/Bucharest"

# The day-ahead market runs on CET/CEST days: 01:00 to 01:00 Romanian time.
MARKET_TZ = "Europe/Berlin"

# The forecast for market day D+1 is made on day D at this hour (UTC): 11:00 Romanian time in winter, 12:00 in summer.
ISSUE_HOUR_UTC = 9

# First day of history to download.
HISTORY_START = "2023-01-01"

ENERGY_CHARTS = "https://api.energy-charts.info"
OPEN_METEO_HISTORY = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_LIVE = "https://api.open-meteo.com/v1/forecast"

# Energy-Charts day-ahead forecasts: file name -> production_type
EC_FORECASTS = {
    "load_fc": "load",
    "solar_fc": "solar",
    "wind_fc": "wind_onshore",
}

# Weather points: big demand centres plus the main wind and solar areas.
LOCATIONS = {
    "bucharest": (44.43, 26.10),   # largest demand centre
    "cluj": (46.77, 23.60),
    "iasi": (47.16, 27.59),
    "timisoara": (45.75, 21.23),
    "craiova": (44.32, 23.80),     # south: most of the solar capacity
    "dobrogea": (44.56, 28.56),    # Fantanele-Cogealac: most of the wind capacity
}

WEATHER_VARS = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "cloud_cover"]
