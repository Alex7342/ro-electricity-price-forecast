import pandas as pd

from ro_price_forecast.models.chronos import Chronos2


def test_chronos_input_lines_up_with_the_target_day(toy):
    info = toy.info_set(pd.Timestamp("2026-10-25"))  # 25-hour day
    task = Chronos2(covariates=True).inputs(info)

    # The history ends with the last hour before the target day: no gap, no hour of the target day.
    last_hour = info.target_hours[0] - pd.Timedelta(hours=1)
    assert task["target"][-1] == toy.frame.loc[last_hour, "price"]
    assert task["past_covariates"]["load"][-1] == toy.frame.loc[last_hour, "load_fc"]

    # Tomorrow's load forecast covers exactly the target day's hours.
    assert task["future_covariates"]["load"].tolist() == toy.frame.loc[info.target_hours, "load_fc"].tolist()
