"""LightGBM: one model for all hours, retrained every forecast morning on all days before it."""
import lightgbm as lgb
import pandas as pd

from .. import features
from ..dataset import InfoSet

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}
ROUNDS = 500


class LightGBM:
    """Forecast each hour from the inputs in features.py.

    target="change"  learn the change from the same hour on the day before, then add that price back
                     (chosen: slightly better than "price" on the 3 months before the test period)
    target="price"   learn the price itself
    drop             input groups to leave out (keys of features.GROUPS), e.g. ("weather",)
    """

    def __init__(self, target: str = "change", drop: tuple[str, ...] = ()):
        if target not in ("price", "change"):
            raise ValueError(f"unknown target {target!r}")
        self.target = target
        self.columns = [c for group, cols in features.GROUPS.items() if group not in drop for c in cols]

    def predict(self, info: InfoSet) -> pd.Series:
        X = features.build(info.data, info.day)
        y = info.data["price"]
        base = X["price_d1"] if self.target == "change" else 0.0
        y = y - base

        train = (info.day < info.target_day) & y.notna().to_numpy()
        booster = lgb.train(PARAMS, lgb.Dataset(X.loc[train, self.columns], y[train]), num_boost_round=ROUNDS)

        today = X.loc[info.target_hours]
        base = today["price_d1"] if self.target == "change" else 0.0
        return pd.Series(booster.predict(today[self.columns]), index=info.target_hours) + base
