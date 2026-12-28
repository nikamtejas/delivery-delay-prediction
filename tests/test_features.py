import numpy as np
import pandas as pd

from delay_model.features import FEATURE_SETS, LEAKY_COLUMNS, build_features
from delay_model.history import rolling_late_rate


def test_no_leaky_columns_in_any_feature_set():
    for cats, nums in FEATURE_SETS.values():
        assert not set(cats + nums) & set(LEAKY_COLUMNS)


def test_rolling_rate_only_uses_deliveries_before_cutoff():
    df = pd.DataFrame(
        {
            "vendor": ["a", "a", "a", "a"],
            "scheduled_delivery_date": pd.to_datetime(["2014-01-01", "2014-02-01", "2014-03-01", "2014-03-20"]),
            "delivered_to_client_date": pd.to_datetime(["2014-01-05", "2014-02-10", "2014-03-01", "2014-03-25"]),
            "is_late": [1, 1, 0, 1],
        }
    )
    rate, count = rolling_late_rate(df, ("vendor",), window_days=365, horizon_days=30)
    # row 3: cutoff 2014-01-30 -> only row 0 delivered before
    assert count[2] == 1 and rate[2] == 1.0
    # row 4: cutoff 2014-02-18 -> rows 0 and 1
    assert count[3] == 2 and rate[3] == 1.0
    assert np.isnan(rate[0])


def test_history_features_do_not_see_the_future(dataset):
    """Changing outcomes of the last year must not change features of earlier rows."""
    before = build_features(dataset)
    changed = dataset.copy()
    last_year = changed["scheduled_delivery_date"] >= "2015-01-01"
    changed.loc[last_year, "is_late"] = 1 - changed.loc[last_year, "is_late"]
    after = build_features(changed)
    early = dataset["scheduled_delivery_date"] < "2014-12-01"
    pd.testing.assert_frame_equal(before[early], after[early])
