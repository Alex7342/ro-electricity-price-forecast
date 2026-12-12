import numpy as np
import pandas as pd

from ro_price_forecast import features
from ro_price_forecast.dataset import NOT_KNOWN_FOR_TARGET_DAY


def test_features_use_nothing_from_after_issue_time(toy):
    target = pd.Timestamp("2026-10-25")  # 25-hour day
    # Overwrite everything not yet published at 09:00 UTC on the day before.
    changed = toy.frame.copy()
    rng = np.random.default_rng(1)
    for column in changed.columns:
        late = toy.day >= target if column in NOT_KNOWN_FOR_TARGET_DAY else toy.day > target
        changed.loc[late, column] = rng.normal(0, 1000, late.sum())

    known = toy.day <= target
    before = features.build(toy.frame, toy.day)[known]
    after = features.build(changed, toy.day)[known]
    pd.testing.assert_frame_equal(before, after)

    # Built from what the model sees that morning, every input of the target day is filled in.
    info = toy.info_set(target)
    assert features.build(info.data, info.day).loc[info.target_hours].notna().all().all()
