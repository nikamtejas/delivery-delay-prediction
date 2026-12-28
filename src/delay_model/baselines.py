"""Simple reference models the ML model has to beat."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class MajorityBaseline(ClassifierMixin, BaseEstimator):
    """Predicts the training late rate for every shipment (i.e. 'always on time')."""

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class HistoricalRateBaseline(ClassifierMixin, BaseEstimator):
    """Late rate seen in training for the same vendor and shipment mode.

    Falls back to the vendor rate and then to the overall rate when a group has fewer
    than `min_count` shipments. This is what a planner would do with a pivot table.
    """

    def __init__(self, keys: tuple[tuple[str, ...], ...] = (("vendor", "shipment_mode"), ("vendor",)), min_count: int = 20):
        self.keys = keys
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.classes_ = np.array([0, 1])
        data = X.assign(_y=np.asarray(y))
        self.global_rate_ = float(data["_y"].mean())
        self.tables_ = []
        for key in self.keys:
            stats = data.groupby(list(key), observed=True)["_y"].agg(["mean", "count"])
            self.tables_.append((list(key), stats.loc[stats["count"] >= self.min_count, "mean"]))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = pd.Series(np.nan, index=X.index)
        for key, rates in self.tables_:
            idx = pd.MultiIndex.from_frame(X[key]) if len(key) > 1 else pd.Index(X[key[0]])
            lookup = pd.Series(rates.reindex(idx).to_numpy(), index=X.index)
            p = p.fillna(lookup)
        p = p.fillna(self.global_rate_).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
