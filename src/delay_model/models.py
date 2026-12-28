"""scikit-learn pipelines for the late delivery classifier."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Map categories seen fewer than `min_count` times in training, and unseen ones, to 'other'.

    New vendors show up every year. Without this they would be encoded as missing and the
    tree would send them down an arbitrary branch instead of treating them like small vendors.
    """

    def __init__(self, min_count: int = 20, other: str = "other"):
        self.min_count = min_count
        self.other = other

    def fit(self, X: pd.DataFrame, y=None):
        self.keep_ = {
            col: set(counts[counts >= self.min_count].index)
            for col, counts in ((c, X[c].value_counts()) for c in X.columns)
        }
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, keep in self.keep_.items():
            X[col] = X[col].where(X[col].isin(keep), self.other)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def logistic_regression(categorical: list[str], numeric: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(RareCategoryGrouper(), OneHotEncoder(handle_unknown="ignore")),
                categorical,
            ),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                numeric,
            ),
        ]
    )
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    return Pipeline([("pre", pre), ("clf", clf)])


def gradient_boosting(
    categorical: list[str],
    numeric: list[str],
    learning_rate: float = 0.03,
    max_leaf_nodes: int = 15,
    min_samples_leaf: int = 50,
    l2_regularization: float = 1.0,
    max_iter: int = 250,
    random_state: int = 42,
) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(
                    RareCategoryGrouper(),
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                ),
                categorical,
            ),
            ("num", "passthrough", numeric),
        ],
        verbose_feature_names_out=False,
    )
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        max_iter=max_iter,
        categorical_features=list(range(len(categorical))),
        class_weight="balanced",
        early_stopping=False,
        random_state=random_state,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


GBM_GRID = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": leaf, "max_iter": it}
    for lr in (0.03, 0.06)
    for leaves in (7, 15)
    for leaf in (50, 100)
    for it in (150, 300)
]
