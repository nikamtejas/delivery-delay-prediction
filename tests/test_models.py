import numpy as np
import pandas as pd

from delay_model.baselines import HistoricalRateBaseline, MajorityBaseline
from delay_model.features import FEATURE_SETS, build_features
from delay_model.models import RareCategoryGrouper, gradient_boosting, logistic_regression


def test_rare_and_unseen_categories_become_other():
    train = pd.DataFrame({"vendor": ["a"] * 30 + ["b"] * 5})
    g = RareCategoryGrouper(min_count=20).fit(train)
    out = g.transform(pd.DataFrame({"vendor": ["a", "b", "new"]}))
    assert out["vendor"].tolist() == ["a", "other", "other"]


def test_historical_baseline_falls_back_to_global_rate():
    X = pd.DataFrame({"vendor": ["a"] * 40 + ["b"] * 40, "shipment_mode": ["Air"] * 80})
    y = np.array([1] * 20 + [0] * 20 + [0] * 40)
    m = HistoricalRateBaseline().fit(X, y)
    p = m.predict_proba(pd.DataFrame({"vendor": ["a", "unknown"], "shipment_mode": ["Air", "Air"]}))[:, 1]
    assert p[0] == 0.5
    assert p[1] == y.mean()
    assert MajorityBaseline().fit(X, y).predict(X).sum() == 0


def test_models_learn_vendor_signal_and_handle_unseen_vendor(dataset):
    X = build_features(dataset)
    y = dataset["is_late"].to_numpy(dtype=int)
    cats, nums = FEATURE_SETS["core+history"]
    for model in (gradient_boosting(cats, nums), logistic_regression(cats, nums)):
        model.fit(X[cats + nums], y)
        # same order, only the vendor differs
        probe = X[cats + nums].iloc[[0, 0]].reset_index(drop=True)
        probe["vendor"] = ["Slow Pharma", "Reliable Ltd"]
        p = model.predict_proba(probe)[:, 1]
        assert p[0] > p[1]
        unseen = probe.iloc[[0]].assign(vendor="Brand New Vendor")
        assert np.isfinite(model.predict_proba(unseen)[:, 1]).all()
