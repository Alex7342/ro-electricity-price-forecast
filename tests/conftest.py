import numpy as np
import pandas as pd
import pytest

from ro_price_forecast.dataset import Dataset


def toy_frame() -> pd.DataFrame:
    """Hourly UTC data from March to November 2026, covering both daylight-saving switches."""
    index = pd.date_range("2026-03-01", "2026-11-10 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    n = len(index)
    hour = index.tz_convert("Europe/Bucharest").hour.to_numpy()
    daily = 100 + 40 * np.sin(2 * np.pi * (hour - 8) / 24)
    return pd.DataFrame(
        {
            "price": daily + rng.normal(0, 10, n),
            "load_fc": 6000 + rng.normal(0, 100, n),
            "solar_fc": rng.uniform(0, 1000, n),
            "wind_fc": rng.uniform(0, 2000, n),
            "temperature_2m__bucharest": rng.normal(15, 5, n),
            "wind_speed_100m__dobrogea": rng.uniform(0, 20, n),
            "shortwave_radiation__craiova": rng.uniform(0, 800, n),
            "cloud_cover__bucharest": rng.uniform(0, 100, n),
        },
        index=index,
    )


@pytest.fixture
def toy() -> Dataset:
    return Dataset(toy_frame())
