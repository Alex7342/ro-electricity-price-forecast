import numpy as np
import pandas as pd

from ro_price_forecast.dataset import Dataset, day_hours

from .conftest import toy_frame


def test_dst_days_have_23_and_25_hours(toy):
    hours_per_day = pd.Series(1, index=toy.frame.index).groupby(toy.day).sum()
    assert hours_per_day["2026-03-29"] == 23
    assert hours_per_day["2026-10-25"] == 25
    assert hours_per_day["2026-06-15"] == 24


def test_nothing_from_after_issue_time_leaks(toy):
    target = pd.Timestamp("2026-10-25")
    # Overwrite everything not yet published at 09:00 UTC on the day before.
    late = {
        "price": toy.day >= target,
        "solar_fc": toy.day >= target,
        "wind_fc": toy.day >= target,
        "load_fc": toy.day > target,
        "temperature_2m__bucharest": toy.day > target,
    }
    changed = toy.frame.copy()
    rng = np.random.default_rng(1)
    for column, mask in late.items():
        changed.loc[toy.frame.index[mask], column] = rng.normal(0, 1000, mask.sum())

    info = toy.info_set(target)
    pd.testing.assert_frame_equal(info.data, Dataset(changed).info_set(target).data)
    # What is published is there: prices up to the hour before the target day, tomorrow's load forecast.
    assert info.data["price"].last_valid_index() == info.target_hours[0] - pd.Timedelta(hours=1)
    assert info.data.loc[info.target_hours, "load_fc"].notna().all()


def test_missing_day_is_skipped():
    frame = toy_frame()
    frame.loc[day_hours("2026-09-10"), "price"] = np.nan
    days = Dataset(frame).complete_days()
    assert pd.Timestamp("2026-09-10") not in days
    assert pd.Timestamp("2026-09-11") in days
