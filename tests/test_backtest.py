import pandas as pd

from ro_price_forecast.backtest import FileModel, backtest_days, run
from ro_price_forecast.models import MODELS


def test_forecasts_from_file_score_the_same(toy, tmp_path):
    # Chronos-2 forecasts will come from a file, so a file must score like the model itself.
    days = backtest_days(toy, n=20, end="2026-10-30")
    per_day, hourly = run(MODELS["naive_week"], toy, days)
    path = tmp_path / "forecasts.parquet"
    hourly.to_parquet(path)
    from_file, _ = run(FileModel(path), toy, days)
    pd.testing.assert_frame_equal(from_file, per_day)
