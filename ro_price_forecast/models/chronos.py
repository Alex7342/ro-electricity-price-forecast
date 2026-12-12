"""Chronos-2: Amazon's pretrained time-series model (amazon/chronos-2), used as it is ("zero-shot").

It is never trained on our data. Each morning it reads the recent hourly prices and continues the
series for the target day. With covariates, it also reads the load forecast and the weather: their
past values next to the prices, and their values for the target day.

It needs PyTorch and chronos-forecasting (requirements-chronos.txt), which this project's Mac
cannot install. They are imported only when a forecast is made, so the rest works without them.
"""
from functools import cache

import pandas as pd

from .. import features
from ..dataset import InfoSet

MODEL_ID = "amazon/chronos-2"
CONTEXT_HOURS = 8192  # the longest history the model reads: about 11 months
COVARIATES = ["load", "temperature", "wind_dobrogea", "solar_craiova", "cloud_cover"]  # as in features.py


@cache
def _pipeline():
    from chronos import Chronos2Pipeline  # needs PyTorch

    return Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cpu")


class Chronos2:
    """covariates=False: prices only. covariates=True: prices, load forecast and weather."""

    def __init__(self, covariates: bool = False):
        self.covariates = covariates

    def inputs(self, info: InfoSet) -> dict:
        """The model's input for one day, built only from what is known that morning."""
        past = info.data.index[info.day < info.target_day][-CONTEXT_HOURS:]  # every hour before the target day
        task = {"target": info.data.loc[past, "price"].to_numpy()}
        if self.covariates:
            X = features.build(info.data, info.day)[COVARIATES]
            task["past_covariates"] = {c: X.loc[past, c].to_numpy() for c in COVARIATES}
            task["future_covariates"] = {c: X.loc[info.target_hours, c].to_numpy() for c in COVARIATES}
        return task

    def predict(self, info: InfoSet) -> pd.Series:
        # The model gives a range (quantiles) for each hour. Its median (0.5) is the forecast.
        _, median = _pipeline().predict_quantiles(
            [self.inputs(info)], prediction_length=len(info.target_hours), quantile_levels=[0.5]
        )
        return pd.Series(median[0][0].tolist(), index=info.target_hours)
